#pragma once
#include "ninfer/types.h"
#include <array>
#include <cstdint>

namespace ninfer::targets::qwen4_35b_a3b {
// Probe rounds commit normally. Each request measures both histories' maintenance
// along with the proposal and target verification.
class DraftSelection {
public:
    DraftSelection(DraftSelectionPolicy policy, std::uint32_t interval, bool single=false)
        : policy_(policy), interval_(interval), measure_blocks_(single && policy == DraftSelectionPolicy::Throughput && interval >= 256) {}

    void reset(bool reasoning=false) {
        *this = DraftSelection(policy_, interval_, measure_blocks_);
        reasoning_ = reasoning && (measure_blocks_ || phased());
    }

    bool phased() const {
        return policy_==DraftSelectionPolicy::Phase || policy_==DraftSelectionPolicy::PhaseProbe;
    }
    bool answer_only() const { return phased() && !reasoning_; }

    void end_reasoning() {
        if(!reasoning_)return;
        reasoning_=false;
        // Start the answer with the longer proposer. Normal yield hysteresis
        // can still restore MTP for prose or low-acceptance answers.
        selected_=1;
        probes_=2*block_rounds;
        recent_tokens_=3.;
    }

    struct Decision { int proposer; bool probe; };

    Decision next() {
        if (policy_ == DraftSelectionPolicy::Fixed) return {1, false};
        if(answer_only())return {1,false};
        if(policy_==DraftSelectionPolicy::PhaseProbe)return {selected_,trial_left_>0};
        if(reasoning_)return {0,false};
        if(measure_blocks_){
            if(tokens_since_probe_>=interval_){
                tokens_since_probe_=0;
                // Keep a high-yield DF2 run while the recent block lengths
                // remain high. Probe again after the yield drops.
                if(selected_!=1 || recent_tokens_<3.2){probes_=0;block_={};recheck_=false;}
            }
            if(probes_<2*block_rounds)return {int(probes_>=block_rounds),true};
            return {selected_,false};
        }
        if (probes_ == probe_count && tokens_since_probe_ >= interval_) {
            tokens_since_probe_ = 0;
            probes_ = 0;
            packed_warmup_ = 0;
        }
        if (packed_warmup_) return {1,true};
        if (probes_ < probe_count) return {probes_ % 2, true};
        return {selected_, false};
    }

    // Requests join at different frontiers. A standalone DF2 estimate
    // cannot predict the cost of sharing a verifier with seven peers.
    bool needs_packed_sample() const {
        return policy_ == DraftSelectionPolicy::Throughput && !measure_blocks_ && !packed_seen_ && !packed_warmup_;
    }

    // The last probe can still change the winner when its wall time arrives.
    // Acceptance can change after every DF2 round.
    bool continues_df2(int committed, bool packed=false) const {
        if(answer_only())return true;
        if(policy_==DraftSelectionPolicy::PhaseProbe)
            return selected_==1 && trial_left_!=1 && !recheck_;
        if (reasoning_ || policy_ != DraftSelectionPolicy::Throughput || tokens_since_probe_ + committed >= interval_)
            return false;
        if(measure_blocks_){
            if(probes_<2*block_rounds)return probes_>=block_rounds && probes_+1<2*block_rounds;
            return selected_==1 && !recheck_;
        }
        // Admission schedules four DF2 measurements after the first packed
        // probe. Only the last measurement can select MTP. If a batch breaks,
        // the first standalone round still runs DF2 and must restore the seed.
        if (packed_warmup_) return packed && packed_warmup_ > 1;
        if (packed && !packed_seen_ && probes_ + 1 >= probe_count) return true;
        return probes_ == probe_count && selected_ == 1;
    }

    void observe(int proposer, int committed, int accepted, int drafted, double seconds, bool packed=false) {
        if(phased()){
            if(reasoning_ && policy_==DraftSelectionPolicy::PhaseProbe && drafted)
                observe_reasoning(proposer,committed,seconds);
            return;
        }
        if (reasoning_ || policy_ == DraftSelectionPolicy::Fixed) return;
        tokens_since_probe_ += committed;
        if(measure_blocks_){
            if(probes_<2*block_rounds){
                // Admit at least one round of each proposer before timing
                // steady blocks. Public wall time includes the entire trial.
                if(probes_%block_rounds!=0){
                    block_[proposer].seconds+=seconds;
                    block_[proposer].tokens+=committed;
                }
                if(++probes_==2*block_rounds){
                    selected_=block_[1].cost()<block_[0].cost()?1:0;
                    recent_tokens_=block_[selected_].tokens/(block_rounds-1);
                    recheck_=false;
                }
            }else{
                recent_tokens_+=(committed-recent_tokens_)/16.;
                if(recheck_){
                    selected_=0;recheck_=false;tokens_since_probe_=0;
                }else if(selected_==0 && recent_tokens_>2.65){
                    selected_=1;
                    recent_tokens_=3.;
                }else if(selected_==1 && recent_tokens_<1.85){
                    // One final external round restores the MTP seed.
                    recheck_=true;
                }
            }
            return;
        }
        const bool completed = probes_ < probe_count && ++probes_ == probe_count;
        if (policy_ == DraftSelectionPolicy::Acceptance) {
            if (proposer == 1) {
                const double rate = drafted ? double(accepted) / drafted : 0.;
                acceptance_ = acceptance_ < 0 ? rate : 0.75 * acceptance_ + 0.25 * rate;
                selected_ = acceptance_ >= 0.60;
            }
            return;
        }

        // Admission can capture several graphs. A partial warmup must not
        // replace the standalone estimate or disable a later admission.
        const bool interrupted = packed_warmup_ && !packed;
        if (packed && !packed_seen_ && probes_ == probe_count) {
            if (!packed_warmup_) {
                packed_warmup_ = 4;
                warm_ = {};
                return;
            }
            warm_.seconds += seconds;
            warm_.tokens += committed;
            ++warm_.rounds;
            if (--packed_warmup_) return;
            packed_seen_ = true;
            samples_[1] = warm_;
            choose_winner();
            return;
        }
        if (interrupted) packed_warmup_ = 0;
        // Decay totals together so a one-token rejection carries less weight
        // than a full block in the estimate of cost per committed token.
        auto& sample = samples_[proposer];
        // Only the first pair can include one-time graph creation. Compare
        // round times before dividing by accepted length. A short rejection
        // alone cannot trigger this filter. Public timers keep both rounds.
        if (sample.rounds == 1 && sample.seconds > 4.0 * seconds && seconds > 0.) {
            sample.seconds = 0.;
            sample.tokens = 0.;
        }
        ++sample.rounds;
        sample.seconds = 0.9375 * sample.seconds + seconds;
        sample.tokens = 0.9375 * sample.tokens + committed;
        if (!completed && !interrupted) {
            // A losing MTP probe can strand a whole interval on short blocks.
            // Re-measure both paths once enough real work contradicts it.
            if (probes_ == probe_count && selected_ == 0 && tokens_since_probe_ >= 96 &&
                samples_[0].cost() > 1.08 * samples_[1].cost())
                tokens_since_probe_ = interval_;
            return;
        }

        choose_winner();
    }

private:
    void choose_winner() {
        const double mtp = samples_[0].cost();
        const double df2 = samples_[1].cost();
        if (mtp < 0.97 * df2) selected_ = 0;
        else if (df2 < 0.97 * mtp) selected_ = 1;
    }

    struct Sample {
        double seconds = 0, tokens = 0;
        std::uint32_t rounds = 0;
        double cost() const { return seconds / tokens; }
    };
    static constexpr int probe_count = 4;
    // High MTP yield can signal code inside reasoning. Compare a short DF2
    // sample against recent MTP cost, ignoring the first graph launch.
    void observe_reasoning(int proposer,int committed,double seconds){
        if(proposer==0){
            tokens_since_probe_+=committed;
            auto& m=block_[0];
            m.tokens+=committed;m.seconds+=seconds;
            if(++m.rounds<32)return;
            if(tokens_since_probe_>=interval_ && m.tokens>=32*2.9){
                selected_=1;trial_left_=12;block_[1]={};
                mtp_cost_=m.cost();
            }
            m={};
        }else if(trial_left_){
            auto& d=block_[1];
            if(trial_left_!=12){d.tokens+=committed;d.seconds+=seconds;}
            if(--trial_left_==0){
                if(d.cost()<mtp_cost_*0.97)recent_cost_=d.cost();
                else {selected_=0;tokens_since_probe_=0;}
            }
        }else if(recheck_){
            selected_=0;tokens_since_probe_=0;recheck_=false;
        }else{
            recent_cost_+=(seconds-mtp_cost_*committed)/64.;
            if(recent_cost_>mtp_cost_*1.15)recheck_=true;
            if(recent_cost_<mtp_cost_*0.85)recent_cost_=mtp_cost_*0.85;
        }
    }
    int trial_left_=0;
    double mtp_cost_=0.,recent_cost_=0.;
    DraftSelectionPolicy policy_;
    std::uint32_t interval_;
    static constexpr int block_rounds=16;
    double recent_tokens_=0.;
    bool recheck_=false;
    bool measure_blocks_;
    bool reasoning_=false;
    std::array<Sample, 2> block_{};
    std::array<Sample, 2> samples_{};
    Sample warm_{};
    bool packed_seen_=false;
    int packed_warmup_=0;
    std::uint64_t tokens_since_probe_ = 0;
    double acceptance_ = -1;
    int selected_ = 0, probes_ = 0;
};
}
