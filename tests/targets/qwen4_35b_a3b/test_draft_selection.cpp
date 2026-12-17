#include "targets/qwen4_35b_a3b/impl/draft_selection.h"

#include <iostream>
#include <stdexcept>

namespace {
using ninfer::DraftSelectionPolicy;
using ninfer::targets::qwen4_35b_a3b::DraftSelection;
void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
void probe(DraftSelection& policy,double mtp_cost,double df2_cost,int df2_accepted){
    for(int round=0;round<4;++round){
        const auto choice=policy.next();
        require(choice.probe && choice.proposer==round%2,"probe must alternate committing proposers");
        const bool df2=choice.proposer==1;
        policy.observe(choice.proposer,4,df2?df2_accepted:2,df2?7:4,4*(df2?df2_cost:mtp_cost));
    }
}
}
int main(){
    try{
        DraftSelection fixed(DraftSelectionPolicy::Fixed,512);
        for(int i=0;i<10;++i){
            const auto choice=fixed.next();
            require(choice.proposer==1 && !choice.probe,"fixed DF2 must never probe MTP");
            fixed.observe(1,1,0,7,1.);
        }
        DraftSelection acceptance(DraftSelectionPolicy::Acceptance,512);
        probe(acceptance,0.001,0.010,5);
        require(acceptance.next().proposer==1,"acceptance threshold must admit 5/7");
        acceptance.reset();
        probe(acceptance,0.010,0.001,4);
        require(acceptance.next().proposer==0,"acceptance threshold must reject 4/7");

        DraftSelection throughput(DraftSelectionPolicy::Throughput,512);
        probe(throughput,0.001,0.002,7);
        require(throughput.next().proposer==0,"high acceptance cannot outweigh measured maintenance cost");
        for(int i=0;i<20;++i){
            require(!throughput.next().probe,"must observe 96 tokens before reprobing");
            throughput.observe(0,4,3,4,0.020);
        }
        probe(throughput,0.005,0.002,4);
        require(throughput.next().proposer==1,"reprobe must release a losing MTP interval");
        throughput.reset();
        probe(throughput,0.002,0.001,1);
        require(throughput.next().proposer==1,"throughput must compare time per committed token");
        require(throughput.continues_df2(495),"DF2 can skip unused seed inside its interval");
        require(!throughput.continues_df2(496),"MTP must be seeded at interval boundary");
        require(!acceptance.continues_df2(1),"acceptance policy can switch on every round");
        throughput.observe(1,500,0,0,0.5);
        probe(throughput,0.0001,0.010,1);
        require(throughput.next().proposer==0,"MTP advantage in the next interval must change proposer");
        throughput.reset();
        for(int i=0;i<4;++i){
            const auto choice=throughput.next();
            const int count=choice.proposer==0?4:(i==1?1:8);
            throughput.observe(choice.proposer,count,count-1,choice.proposer?7:4,0.004);
        }
        require(throughput.next().proposer==1,"estimate cost from totals across unequal blocks");
        throughput.reset();
        probe(throughput,0.001,0.00098,7);
        require(throughput.next().proposer==0,"three-percent hysteresis must avoid marginal switching");
        for(int cold=0;cold<2;++cold){
            throughput.reset();
            for(int i=0;i<4;++i){
                const int who=throughput.next().proposer;
                const double elapsed=i==cold?0.200:(who==cold?0.004:0.008);
                throughput.observe(who,4,3,who?7:4,elapsed);
            }
            require(throughput.next().proposer==cold,"first-use stall must not dominate the initial interval");
        }
        for(int scenario=0;scenario<3;++scenario){
            throughput.reset();
            for(int i=0;i<4;++i){
                auto choice=throughput.next();
                const bool df2=choice.proposer==1;
                if(df2)require(throughput.continues_df2(4,true)==(i==3),"seed the earlier MTP probe");
                throughput.observe(choice.proposer,4,3,df2?7:4,df2?0.100:0.008,df2);
            }
            const bool interrupted=scenario==2;
            for(int i=0;i<(interrupted?1:4);++i){
                auto choice=throughput.next();
                require(choice.probe && choice.proposer==1,"initial packed verification must sample DF2");
                require(!throughput.continues_df2(4),"interrupted warmup must restore the MTP seed");
                require(throughput.continues_df2(4,true)==(i<3),"only the last packed warmup can switch");
                throughput.observe(1,4,3,7,scenario==0?0.004:0.016,!interrupted);
            }
            auto winner=throughput.next();
            require(!winner.probe && winner.proposer==(scenario==0),"incorrect packed or interrupted selection");
        }
        throughput.reset();
        probe(throughput,0.001,0.002,3);
        for(int i=0;i<3;++i){
            require(throughput.next().proposer==0,"standalone MTP wins before batch admission");
            throughput.observe(0,4,3,4,0.004);
        }
        require(throughput.needs_packed_sample(),"late batch must not inherit standalone costs");
        require(throughput.continues_df2(4,true),"late admission schedules more DF2 probes");
        require(!throughput.continues_df2(484,true),"interval expiry requires a seed on admission");
        throughput.observe(1,4,3,7,0.100,true);
        for(int i=0;i<4;++i){
            const auto choice=throughput.next();
            require(choice.probe && choice.proposer==1,"late batch must sample packed DF2");
            throughput.observe(1,4,3,7,0.002,true);
        }
        require(!throughput.needs_packed_sample() && throughput.continues_df2(4),
                "late batch must use the measured packed winner");
        require(!fixed.needs_packed_sample() && !acceptance.needs_packed_sample(),
                "packed timing probes belong to throughput only");
        // A partial warmup interrupted by an interval boundary must be
        // retried. The graph creation time cannot replace steady measurements.
        DraftSelection late(DraftSelectionPolicy::Throughput,32);
        probe(late,0.002,0.001,2);
        late.observe(1,4,3,7,1.,true);
        for(int i=0;i<3;++i)late.observe(1,4,3,7,0.004,true);
        require(late.next().proposer==0 && late.needs_packed_sample(),"retry interrupted admission");
        DraftSelection blocks(DraftSelectionPolicy::Throughput,512,true);
        for(int i=0;i<32;++i){
            const auto decision=blocks.next();
            require(decision.probe && decision.proposer==int(i>=16),"time consecutive proposer blocks");
            blocks.observe(decision.proposer,2,1,decision.proposer?7:4,i<16?.006:.008);
        }
        require(blocks.next().proposer==0,"low yield phase should stay on MTP");
        for(int i=0;i<20 && blocks.next().proposer==0;++i)blocks.observe(0,5,4,4,.006);
        require(blocks.next().proposer==1,"high yield should try longer drafts");
        bool need_seed=false;
        for(int i=0;i<60 && blocks.next().proposer==1;++i){
            need_seed=!blocks.continues_df2(1);
            blocks.observe(1,1,0,7,.008);
        }
        require(need_seed && blocks.next().proposer==0,"seed before returning to MTP");
        blocks.reset();
        require(blocks.next().probe && !blocks.needs_packed_sample(),"reset block probe");
        blocks.reset(true);
        for(int i=0;i<600;++i){
            const auto choice=blocks.next();
            require(choice.proposer==0 && !choice.probe && !blocks.continues_df2(4),"reasoning stays on MTP");
            blocks.observe(0,4,3,4,.006);
        }
        blocks.end_reasoning();
        require(blocks.next().proposer==1 && blocks.continues_df2(5),"answer begins with DF2");
        for(int i=0;i<20;++i)blocks.observe(1,6,5,7,.008);
        require(blocks.next().proposer==1,"retain productive answer drafts");
        blocks.reset();
        blocks.end_reasoning();
        require(blocks.next().probe,"ordinary request ignores stray closing token");
        acceptance.reset(true);
        require(acceptance.next().probe,"acceptance policy unchanged");
        for(auto policy:{DraftSelectionPolicy::Phase,DraftSelectionPolicy::PhaseProbe}){
            DraftSelection phase(policy,512,true);
            phase.reset(true);
            for(int i=0;i<128;++i){
                require(phase.next().proposer==0,"MTP before probe interval");
                phase.observe(0,4,3,4,.006);
            }
            if(policy==DraftSelectionPolicy::PhaseProbe){
                for(int i=0;i<12;++i){
                    require(phase.next().probe && phase.next().proposer==1,"DF2 trial");
                    require(phase.continues_df2(1)==(i<11),"last probe restores seed");
                    phase.observe(1,1,0,7,.009);
                }
                require(phase.next().proposer==0,"slow DF2 returns to MTP");
            }
            phase.end_reasoning();
            for(int i=0;i<600;++i){
                require(phase.answer_only() && phase.next().proposer==1 && !phase.next().probe,"one way handoff");
                phase.observe(1,1,0,7,.009);
            }
            phase.reset(true);
            require(phase.next().proposer==0 && !phase.answer_only(),"new reasoning request");
            phase.reset(false);
            require(phase.answer_only() && phase.next().proposer==1,"direct answer");
        }
        std::cout<<"PASS fixed, acceptance, full-round throughput, interval probes, reset and hysteresis\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
