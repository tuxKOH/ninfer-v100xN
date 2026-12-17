#include "targets/qwen4_35b_a3b/impl/frontend.h"
#include "media/decode/vision_patches.h"
#include "core/digest.h"
#include "text/unicode.h"
#include "text/utf8_stream.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <limits>
#include <stdexcept>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
using media::decode::kVisionMerge;
using media::decode::kVisionPatch;
using media::decode::kVisionPatchFeatures;
using media::decode::kVisionTemporal;
using Clock=std::chrono::steady_clock;

// Processor limits from the registered checkpoint's image/video configurations.
constexpr std::uint64_t image_min_pixels=65536;
constexpr std::uint64_t image_max_pixels=16777216;
constexpr std::uint64_t video_min_pixels=4096;
constexpr std::uint64_t video_max_pixels=25165824;
constexpr double video_frames_per_second=2.0;
constexpr int video_min_frames=4;
constexpr int video_max_frames=768;

void check_media_preparation(const PreparationControl& control){
    if(control.cancellation.requested())
        throw RequestError(RequestErrorKind::Cancelled,"Qwen4 media preparation cancelled");
    if(control.deadline!=Clock::time_point{} && Clock::now()>=control.deadline)
        throw RequestError(RequestErrorKind::QueueTimeout,"Qwen4 media preparation expired");
}

VisionItem allocate_vision_item(MediaKind kind,int temporal,media::decode::ImageSize size,
                                std::size_t& remaining_tokens){
    VisionItem item;
    item.kind=kind;
    item.grid={temporal,size.h/kVisionPatch,size.w/kVisionPatch};
    const auto raw_patches=static_cast<std::size_t>(temporal)*item.grid[1]*item.grid[2];
    const auto merged_tokens=raw_patches/(kVisionMerge*kVisionMerge);
    if(merged_tokens>remaining_tokens)
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,"Qwen4 Vision tokens exceed the prompt budget");
    remaining_tokens-=merged_tokens;
    item.patches.resize(raw_patches*kVisionPatchFeatures);
    item.token_spans.reserve(temporal);
    return item;
}

VisionItem prepare_image(const OwnedMedia& media,const media::decode::Policy& policy,
                         std::size_t& remaining_tokens){
    auto image=media::decode::decode_image(media.bytes,policy);
    const auto size=media::decode::smart_resize_image(image.height,image.width,image_min_pixels,image_max_pixels);
    auto item=allocate_vision_item(media.kind,1,size,remaining_tokens);
    image=media::decode::resize_bicubic(image,size,policy.checkpoint);
    media::decode::write_vision_patch_pair(image,image,item.patches,policy.checkpoint);
    return item;
}

VisionItem prepare_video(const OwnedMedia& media,const media::decode::Policy& policy,
                         std::size_t& remaining_tokens,std::vector<double>& timestamps){
    auto video=media::decode::decode_video(media.bytes,policy,video_frames_per_second,
        video_min_frames,video_max_frames);
    const auto frames=video.frames.size();
    const auto temporal=static_cast<int>((frames+kVisionTemporal-1)/kVisionTemporal);
    const auto size=media::decode::smart_resize_video(static_cast<int>(frames),video.height,video.width,
        video_min_pixels,video_max_pixels);
    auto item=allocate_vision_item(media.kind,temporal,size,remaining_tokens);
    const auto pair_elements=item.patches.size()/temporal;
    timestamps.reserve(temporal);
    for(int group=0;group<temporal;++group){
        policy.checkpoint();
        const auto first=static_cast<std::size_t>(group)*kVisionTemporal;
        const auto second=std::min(first+1,frames-1);
        timestamps.push_back((video.indices[first]/video.fps+video.indices[second]/video.fps)/2.0);
        video.frames[first]=media::decode::resize_bicubic(video.frames[first],size,policy.checkpoint);
        if(second!=first)
            video.frames[second]=media::decode::resize_bicubic(video.frames[second],size,policy.checkpoint);
        media::decode::write_vision_patch_pair(video.frames[first],video.frames[second],
            std::span(item.patches).subspan(static_cast<std::size_t>(group)*pair_elements,pair_elements),
            policy.checkpoint);
        video.frames[first]={};
        video.frames[second]={};
    }
    return item;
}

void append_timestamp(std::vector<TokenId>& ids,double time,const text::TiktokenBpe& tokenizer,
                      const PreparationControl& control){
    std::array<char,32> rounded;
    const auto [end,error]=std::to_chars(rounded.data(),rounded.data()+rounded.size(),time,
        std::chars_format::fixed,1);
    if(error!=std::errc{})throw std::logic_error("Qwen4 video timestamp formatting failed");
    std::string marker="<";
    marker.append(rounded.data(),end);
    marker+=" seconds>";
    const auto tokens=tokenizer.encode(marker,false,control);
    ids.insert(ids.end(),tokens.begin(),tokens.end());
}

void prepare_vision(EncodedChat& encoded,PreparedPrompt& prompt,const text::TiktokenBpe& tokenizer,
                    std::size_t token_budget,const PreparationControl& control){
    if(token_budget==0)throw std::invalid_argument("Qwen4 Vision is disabled");
    if(encoded.media.size()>token_budget)
        throw RequestError(RequestErrorKind::MediaBudgetExceeded,"Qwen4 media count exceeds the Vision token budget");
    for(const auto& item:encoded.media){
        if(item.bytes.size()>kMaximumPromptMediaBytes-prompt.preparation.media_bytes)
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,"Qwen4 encoded media exceeds the prompt budget");
        prompt.preparation.media_bytes+=item.bytes.size();
    }
    const media::decode::Policy policy{.checkpoint=[&]{check_media_preparation(control);}};
    std::size_t next_media=0;
    std::size_t remaining_tokens=token_budget;
    prompt.vision_items.reserve(encoded.media.size());
    prompt.ids.reserve(encoded.ids.size());
    for(const auto id:encoded.ids){
        if(id!=kImagePadToken && id!=kVideoPadToken){
            prompt.ids.push_back(id);
            continue;
        }
        const auto kind=id==kImagePadToken?MediaKind::Image:MediaKind::Video;
        if(next_media>=encoded.media.size() || encoded.media[next_media].kind!=kind)
            throw std::logic_error("Qwen4 native Vision pad has no matching media");
        auto& media=encoded.media[next_media++];
        policy.checkpoint();
        std::vector<double> timestamps;
        auto item=kind==MediaKind::Image?prepare_image(media,policy,remaining_tokens)
            :prepare_video(media,policy,remaining_tokens,timestamps);
        item.content_digest=sha256(media.bytes,policy.checkpoint);
        prompt.preparation.raw_patches+=item.patches.size()/kVisionPatchFeatures;
        const std::size_t count=static_cast<std::size_t>(item.grid[1]/kVisionMerge)*(item.grid[2]/kVisionMerge);
        for(int group=0;group<item.grid[0];++group){
            // The original processor replaces only the single pad. The video's
            // enclosing encoder delimiters remain around the timestamped blocks.
            if(kind==MediaKind::Video){
                append_timestamp(prompt.ids,timestamps[group],tokenizer,control);
                prompt.ids.push_back(kVisionStartToken);
            }
            item.token_spans.push_back({prompt.ids.size(),count});
            prompt.ids.insert(prompt.ids.end(),count,id);
            if(kind==MediaKind::Video)prompt.ids.push_back(kVisionEndToken);
        }
        prompt.vision_items.push_back(std::move(item));
        media={};
    }
    if(next_media!=encoded.media.size())
        throw std::logic_error("Qwen4 media has no native Vision pad");
    prompt.preparation.media_items=next_media;
    prompt.preparation.vision_tokens=token_budget-remaining_tokens;
    prompt.preparation.patch_bytes=prompt.preparation.raw_patches*kVisionPatchFeatures*sizeof(std::uint16_t);
    prompt.preparation.built_patch_bytes=prompt.preparation.patch_bytes;
}

void assign_vision_positions(PreparedPrompt& prompt){
    const auto length=prompt.ids.size();
    if(length>std::numeric_limits<std::int32_t>::max())
        throw RequestError(RequestErrorKind::ContextLengthExceeded,"Qwen4 prompt exceeds its position domain");
    prompt.positions.resize(3*length);
    const auto temporal=std::span(prompt.positions).first(length);
    const auto height=std::span(prompt.positions).subspan(length,length);
    const auto width=std::span(prompt.positions).subspan(2*length,length);
    std::size_t cursor=0;
    std::int32_t position=0;
    const auto text=[&](std::size_t end){
        while(cursor<end){
            temporal[cursor]=height[cursor]=width[cursor]=position++;
            ++cursor;
        }
    };
    for(const auto& item:prompt.vision_items){
        const int rows=item.grid[1]/kVisionMerge,columns=item.grid[2]/kVisionMerge;
        for(const auto& span:item.token_spans){
            text(span.begin);
            for(int y=0;y<rows;++y)for(int x=0;x<columns;++x){
                temporal[cursor]=position;
                height[cursor]=position+y;
                width[cursor++]=position+x;
            }
            position+=std::max(rows,columns);
        }
    }
    text(length);
    prompt.rope_delta=position-static_cast<std::int32_t>(length);
}

void append(PublishedOutput& output,OutputChannel channel,std::string bytes){
    if(bytes.empty())return;
    if(!output.empty() && output.back().channel==channel)output.back().text+=bytes;
    else output.push_back({.channel=channel,.text=std::move(bytes)});
}
struct State {
    std::string utf8;
    std::array<std::string,2> pending;
    bool reasoning=false,terminal=false;
    std::uint32_t reasoning_tokens=0;
};
int channel_index(OutputChannel channel){return channel==OutputChannel::Reasoning?0:1;}
bool feed(State& state,OutputChannel channel,std::string_view bytes,const StopPolicy& stops,PublishedOutput& output,bool detect_stop=true){
    state.utf8+=bytes;std::string decoded;
    const auto consumed=text::decode_utf8_prefix(state.utf8,decoded);state.utf8.erase(0,consumed);
    auto& held=state.pending[channel_index(channel)];std::string combined=held+decoded;
    std::size_t cut=std::string::npos;const StopString* selected=nullptr;
    for(const auto& stop:stops.strings){
        if(!detect_stop)break;
        if(stop.channel!=channel)continue;
        const auto found=combined.find(stop.text);
        if(found<cut){cut=found;selected=&stop;}
    }
    if(selected){
        append(output,channel,combined.substr(0,cut));
        if(selected->include_in_output)append(output,channel,selected->text);
        held.clear();state.utf8.clear();state.terminal=true;return true;
    }
    std::size_t hold=0;
    for(const auto& stop:stops.strings){
        if(stop.channel!=channel)continue;
        for(auto count=std::min(combined.size(),stop.text.size()-1);count>hold;--count)
            if(combined.compare(combined.size()-count,count,stop.text,0,count)==0){hold=count;break;}
    }
    append(output,channel,combined.substr(0,combined.size()-hold));held=combined.substr(combined.size()-hold);
    return false;
}
bool flush_bytes(State& state,OutputChannel channel,const StopPolicy& stops,PublishedOutput& output,bool detect_stop=true){
    if(state.utf8.empty())return false;
    state.utf8.clear();return feed(state,channel,text::replacement_character,stops,output,detect_stop);
}
void terminalize(State& state,const StopPolicy& stops,PublishedOutput& output){
    const auto channel=state.reasoning?OutputChannel::Reasoning:OutputChannel::Content;
    flush_bytes(state,channel,stops,output,false);
    for(const auto value:{OutputChannel::Reasoning,OutputChannel::Content}){
        auto& held=state.pending[channel_index(value)];append(output,value,std::move(held));held.clear();
    }
    state.terminal=true;
}
}
class OutputSession::Impl {
public:
    std::shared_ptr<const text::TiktokenBpe> tokenizer;
    StopPolicy stops;
    State state,next;
    PublishedOutput emitted;
    std::optional<std::uint32_t> thinking_budget;
    TokenId thinking_close=-1;
    bool raw=false,preserve_special=false,preview_ready=false;
};
OutputSession::OutputSession(std::shared_ptr<const text::TiktokenBpe> tokenizer,StopPolicy stops,
    OutputOptions output,bool reasoning,std::optional<std::uint32_t> thinking_budget):impl_(std::make_unique<Impl>()){
    impl_->tokenizer=std::move(tokenizer);impl_->stops=std::move(stops);impl_->raw=output.raw;
    impl_->preserve_special=output.raw || output.preserve_special_tokens;
    impl_->state.reasoning=reasoning && !output.raw;
    impl_->thinking_budget=thinking_budget;impl_->thinking_close=impl_->tokenizer->encode("</think>",true).at(0);
}
OutputSession::~OutputSession()=default;
OutputSession::OutputSession(OutputSession&&)noexcept=default;
OutputSession& OutputSession::operator=(OutputSession&&)noexcept=default;
runtime::OutputDecision OutputSession::preview(std::span<const TokenId> ids,std::uint32_t remaining,FinishReason limit){
    auto& p=*impl_;
    if(p.preview_ready || p.state.terminal || ids.empty() || ids.size()>remaining ||
        (limit!=FinishReason::OutputLimit && limit!=FinishReason::ContextCapacity))
        throw std::logic_error("invalid Qwen4 output transaction");
    p.next=p.state;p.emitted.clear();
    auto complete=[&](std::size_t count,FinishReason reason){p.preview_ready=true;return runtime::OutputDecision{static_cast<std::uint32_t>(count),reason};};
    for(std::size_t i=0;i<ids.size();++i){
        const auto id=ids[i];const auto bytes=p.tokenizer->token_bytes(id);
        const bool stopped=std::find(p.stops.token_ids.begin(),p.stops.token_ids.end(),id)!=p.stops.token_ids.end();
        const auto channel=p.next.reasoning?OutputChannel::Reasoning:OutputChannel::Content;
        if(p.next.reasoning && id!=p.thinking_close)++p.next.reasoning_tokens;
        auto before=p.next;auto before_output=p.emitted;
        if(p.next.reasoning && id==p.thinking_close && !p.raw){
            if(flush_bytes(p.next,channel,p.stops,p.emitted))return complete(i+1,FinishReason::StopString);
            auto& held=p.next.pending[0];append(p.emitted,channel,std::move(held));held.clear();p.next.reasoning=false;
        }else if(feed(p.next,channel,stopped && p.tokenizer->is_special(id) && !p.preserve_special?
                    std::string_view{}:bytes,p.stops,p.emitted))return complete(i+1,FinishReason::StopString);
        if(stopped){
            if(!p.stops.publish_stop_token){p.next=std::move(before);p.emitted=std::move(before_output);}
            terminalize(p.next,p.stops,p.emitted);return complete(i+1,FinishReason::StopToken);
        }
    }
    if(ids.size()==remaining){terminalize(p.next,p.stops,p.emitted);return complete(ids.size(),limit);}
    return complete(ids.size(),FinishReason::None);
}
runtime::OutputDecision OutputSession::preview_terminal(FinishReason reason){
    auto& p=*impl_;
    if(p.preview_ready || p.state.terminal || reason==FinishReason::None ||
        reason==FinishReason::StopString || reason==FinishReason::StopToken)
        throw std::logic_error("invalid Qwen4 terminal output transaction");
    p.next=p.state;p.emitted.clear();terminalize(p.next,p.stops,p.emitted);p.preview_ready=true;
    return {0,reason};
}
PublishedOutput OutputSession::commit_preview()noexcept{
    auto& p=*impl_;if(!p.preview_ready)std::terminate();
    std::swap(p.state,p.next);p.preview_ready=false;return std::move(p.emitted);
}
std::uint32_t OutputSession::reasoning_tokens()const noexcept{return impl_->state.reasoning_tokens;}
runtime::RoundBudget OutputSession::round_budget(runtime::RoundBudget budget)const{
    const auto& p=*impl_;
    if(p.thinking_budget && p.state.reasoning){
        if(p.state.reasoning_tokens<*p.thinking_budget)
            budget.generated_tokens_remaining=std::min(budget.generated_tokens_remaining,*p.thinking_budget-p.state.reasoning_tokens);
        else if(budget.generated_tokens_remaining){budget.generated_tokens_remaining=1;budget.forced_token=p.thinking_close;}
    }
    return budget;
}
void OutputSession::validate_output_capacity(std::uint32_t tokens)const{
    if(impl_->thinking_budget && tokens>*impl_->thinking_budget && tokens-*impl_->thinking_budget<2)
        throw RequestError(RequestErrorKind::ContextLengthExceeded,"Qwen4 thinking budget must leave a closing token and an answer token");
}
Frontend::Frontend(std::string_view ranks,std::string_view config,std::string_view generation,
                   std::uint32_t vision_max_tokens,std::uint32_t vision_max_item_tokens)
    :tokenizer_(std::make_shared<const text::TiktokenBpe>(make_tokenizer(ranks,config))),
     vision_max_tokens_(vision_max_tokens),vision_max_item_tokens_(vision_max_item_tokens){
    if(vision_max_tokens_ && (!vision_max_item_tokens_ || vision_max_item_tokens_>kMaximumVisionTokenBudget))
        throw std::invalid_argument("Qwen4 Vision per-item token budget exceeds the supported bounds");
    if(vision_max_tokens_>kMaximumQwen4VisionTokenBudget)
        throw std::invalid_argument("Qwen4 Vision token budget exceeds the supported maximum");
    defaults_.token_ids=nlohmann::json::parse(generation).at("eos_token_id").get<std::vector<TokenId>>();
    for(auto id:defaults_.token_ids)(void)tokenizer_->token_bytes(id);
}
PreparedPrompt Frontend::prepare(PromptInput input,const PreparationControl& control)const{
    const auto start=Clock::now();
    auto encoded=encode_chat(*tokenizer_,std::move(input),control);PreparedPrompt prompt;
    prompt.starts_in_reasoning=encoded.starts_in_reasoning;
    prompt.preparation.tokenize_seconds=std::chrono::duration<double>(Clock::now()-start).count();
    if(encoded.media.empty())prompt.ids=std::move(encoded.ids);
    else{
        const auto media_start=Clock::now();
        try{prepare_vision(encoded,prompt,*tokenizer_,vision_max_tokens_,control);}
        catch(const media::decode::Error& error){
            throw RequestError(RequestErrorKind::MediaBudgetExceeded,error.what());
        }
        for(const auto& item:prompt.vision_items){
            const auto tokens=static_cast<std::size_t>(item.grid[0])*item.grid[1]*item.grid[2]/4;
            if(tokens>vision_max_item_tokens_)
                throw RequestError(RequestErrorKind::MediaBudgetExceeded,"Qwen4 image/video exceeds the per-item Vision token budget");
        }
        assign_vision_positions(prompt);
        prompt.preparation.media_preprocess_seconds=std::chrono::duration<double>(Clock::now()-media_start).count();
        prompt.preparation.media_preprocess_work_seconds=prompt.preparation.media_preprocess_seconds;
    }
    prompt.preparation.seconds=std::chrono::duration<double>(Clock::now()-start).count();
    return prompt;
}
PreparedPrompt Frontend::prepare_tokens(std::vector<TokenId> ids,bool allow_prefix_identity)const{
    if(ids.empty())throw std::invalid_argument("Qwen4 raw prompt must contain a token");
    for(auto id:ids)(void)tokenizer_->token_bytes(id);
    PreparedPrompt prompt;prompt.ids=std::move(ids);prompt.reusable_prefix=allow_prefix_identity;return prompt;
}
std::uint32_t Frontend::count_tokens(PromptInput input,const PreparationControl& control)const{
    return prepare(std::move(input),control).summary().prompt_tokens;
}
PromptCapabilities Frontend::prompt_capabilities()const noexcept{
    return {.enable_thinking=true,.reasoning_effort={.low=true,.xhigh=true}};
}
OutputSession Frontend::make_output_session(const PreparedPrompt& prompt,const StopPolicy& caller,
    const OutputOptions& output,std::optional<std::uint32_t> thinking_budget)const{
    auto stops=caller;
    if(caller.include_model_defaults)for(auto id:defaults_.token_ids)
        if(std::find(stops.token_ids.begin(),stops.token_ids.end(),id)==stops.token_ids.end())stops.token_ids.push_back(id);
    for(auto id:stops.token_ids)(void)tokenizer_->token_bytes(id);
    for(const auto& stop:stops.strings){
        if(stop.text.empty())throw std::invalid_argument("stop string must not be empty");
        (void)text::unicode_internal::utf8_codepoints(stop.text,"Qwen4 stop string");
    }
    return OutputSession(tokenizer_,std::move(stops),output,prompt.starts_in_reasoning,thinking_budget);
}
} // namespace ninfer::targets::qwen4_35b_a3b
