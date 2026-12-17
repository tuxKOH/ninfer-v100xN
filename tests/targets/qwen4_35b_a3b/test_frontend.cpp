#include "targets/qwen4_35b_a3b/impl/frontend.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
using namespace ninfer;
namespace qwen4=targets::qwen4_35b_a3b;
std::string read(const std::filesystem::path& path){
    std::ifstream input(path,std::ios::binary);if(!input)throw std::runtime_error("cannot read "+path.string());
    return std::string(std::istreambuf_iterator<char>(input),{});
}
void require(bool condition,const char* message){if(!condition)throw std::runtime_error(message);}
std::string collect(qwen4::PublishedOutput output,OutputChannel channel){
    std::string text;for(const auto& delta:output)if(delta.channel==channel)text+=delta.text;return text;
}

PromptInput image_input(){
    // No resizing is needed. Distinct X and Y bands identify patch order,
    // and blue=127 checks rounding near the center of the normalization.
    const std::string header="P6\n352 192\n255\n";
    OwnedMedia image{.kind=MediaKind::Image,.bytes={header.begin(),header.end()}};
    for(int y=0;y<192;++y)for(int x=0;x<352;++x){
        image.bytes.push_back(static_cast<std::uint8_t>(x/16*11));
        image.bytes.push_back(static_cast<std::uint8_t>(y/16*19));
        image.bytes.push_back(127);
    }
    PromptInput input;
    input.options.enable_thinking=false;
    input.messages.push_back({.parts={{.text="literal <|image_pad|> "},
        {.kind=MessagePartKind::Media,.media=std::move(image)},{.text=" after"}}});
    return input;
}

std::uint16_t normalized_pixel(int pixel){
    const auto bits=std::bit_cast<std::uint32_t>(static_cast<float>((pixel-127.5)/127.5));
    return static_cast<std::uint16_t>((bits+0x7fffU+((bits>>16)&1U))>>16);
}

void test_vision(const std::string& ranks,const std::string& config,const std::string& generation,
                 const ninfer::text::TiktokenBpe& tokenizer,const qwen4::Frontend& text_frontend){
    constexpr std::size_t channels=3,frames=2,patch=16,features=channels*frames*patch*patch;
    constexpr std::size_t image_tokens=66,video_tokens=1100;
    qwen4::Frontend vision(ranks,config,generation,image_tokens+video_tokens);
    auto input=image_input();
    const auto video=read(std::filesystem::path(NINFER_SOURCE_DIR)/"examples/cli/media/temporal_events.mp4");
    input.messages.front().parts.push_back({.kind=MessagePartKind::Media,
        .media={.kind=MediaKind::Video,.bytes={video.begin(),video.end()}}});
    const auto media=vision.prepare(std::move(input));
    require(media.has_media() && media.summary().has_media && media.reusable_prefix,
        "Qwen4 prepared media did not mark its request identity");
    require(media.vision_items.size()==2 && media.preparation.media_items==2 &&
        media.preparation.vision_tokens==image_tokens+video_tokens &&
        media.preparation.raw_patches==4*(image_tokens+video_tokens) &&
        media.preparation.patch_bytes==4*(image_tokens+video_tokens)*features*sizeof(std::uint16_t),
        "Qwen4 media accounting differs from merged logical extent");

    const auto& image=media.vision_items.front();
    const auto repeat=vision.prepare(image_input());
    require(image.content_digest==repeat.vision_items.front().content_digest,
        "Qwen4 identical image identity changed");
    auto changed_input=image_input();changed_input.messages.front().parts[1].media.bytes.back()^=1;
    const auto changed=vision.prepare(std::move(changed_input));
    require(image.content_digest!=changed.vision_items.front().content_digest &&
            image.grid==changed.vision_items.front().grid,
        "Qwen4 image content change did not invalidate equal-size identity");
    require(image.kind==MediaKind::Image && image.grid==std::array{1,12,22} &&
        image.patches.size()==264*features && image.token_spans.size()==1 &&
        image.token_spans[0].count==image_tokens,"Qwen4 image patch/grid geometry differs");
    for(std::size_t row=0;row<264;++row){
        const auto block=row/4, x=2*(block%11)+row%2, y=2*(block/11)+(row/2)%2;
        const std::array words{normalized_pixel(static_cast<int>(x)*11),
            normalized_pixel(static_cast<int>(y)*19),normalized_pixel(127)};
        for(std::size_t c=0;c<channels;++c){
            const auto channel=std::span(image.patches).subspan((row*channels+c)*frames*patch*patch,
                frames*patch*patch);
            require(std::ranges::all_of(channel,[&](auto word){return word==words[c];}),
                "Qwen4 image normalization, temporal duplication, or patch order differs");
        }
    }
    require(std::ranges::count(media.ids,qwen4::kImagePadToken)==image_tokens,
        "Qwen4 ordinary text spelling allocated an image placeholder");

    const auto& clip=media.vision_items.back();
    require(clip.kind==MediaKind::Video && clip.grid==std::array{5,22,40} &&
        clip.patches.size()==4400*features && clip.token_spans.size()==5,
        "Qwen4 video FPS sampling/resize geometry differs");
    // The 40-frame / 8 FPS source samples [0,4,9,13,17,22,26,30,35,39].
    const std::array<std::string_view,5> timestamps{
        "<0.2 seconds>","<1.4 seconds>","<2.4 seconds>","<3.5 seconds>","<4.6 seconds>"};
    std::size_t previous_end=0;
    for(std::size_t i=0;i<clip.token_spans.size();++i){
        const auto span=clip.token_spans[i];
        const auto timestamp=tokenizer.encode(timestamps[i],false);
        const auto begin=span.begin-timestamp.size()-1;
        if(i==0)require(media.ids[begin-1]==qwen4::kVisionStartToken,
            "Qwen4 removed the native outer video opener");
        else require(previous_end==begin,"Qwen4 video timestamp blocks are not adjacent");
        require(std::equal(timestamp.begin(),timestamp.end(),media.ids.begin()+begin) &&
                media.ids[span.begin-1]==qwen4::kVisionStartToken && span.count==220 &&
                media.ids[span.begin+span.count]==qwen4::kVisionEndToken,
            "Qwen4 video timestamp or frame span differs from native processor");
        previous_end=span.begin+span.count+1;
    }
    require(media.ids[previous_end]==qwen4::kVisionEndToken &&
        std::ranges::count(media.ids,qwen4::kVideoPadToken)==video_tokens,
        "Qwen4 outer video closer or pad count differs");

    const auto length=media.ids.size();
    require(media.positions.size()==3*length && media.rope_delta==-1055,
        "Qwen4 multimodal position domain or decode position delta differs");
    auto check_step=[&](const qwen4::VisionItem& item,int shift){
        const int h=item.grid[1]/2,w=item.grid[2]/2;
        for(const auto& span:item.token_spans){
            const auto base=static_cast<int>(span.begin)+shift;
            for(int y=0;y<h;++y)for(int x=0;x<w;++x){
                const auto at=span.begin+y*w+x;
                require(media.positions[at]==base && media.positions[length+at]==base+y &&
                        media.positions[2*length+at]==base+x,
                    "Qwen4 multimodal position axes do not follow merger rows");
            }
            shift-=h*w-std::max(h,w);
        }
    };
    check_step(image,0);
    check_step(clip,-55);
    for(std::size_t axis=0;axis<3;++axis)
        require(media.positions[axis*length+length-1]==static_cast<int>(length)-1+media.rope_delta,
            "Qwen4 text after media does not use the shared decode-position offset");

    bool disabled=false;
    try{(void)text_frontend.prepare(image_input());}
    catch(const std::invalid_argument&){disabled=true;}
    require(disabled,"Qwen4 text-only frontend accepted media");
    qwen4::Frontend no_vision(ranks,config,generation,0,0);
    require(no_vision.prepare_tokens({1}).summary().prompt_tokens==1,
        "Qwen4 disabled Vision budgets rejected a text-only frontend");
    qwen4::Frontend small(ranks,config,generation,image_tokens-1);
    bool budget=false;
    try{(void)small.prepare(image_input());}
    catch(const RequestError& error){budget=error.kind()==RequestErrorKind::MediaBudgetExceeded;}
    require(budget,"Qwen4 Vision accepted a prompt over its merged-token budget");
    qwen4::Frontend per_item(ranks,config,generation,kMaximumQwen4VisionTokenBudget,image_tokens-1);
    bool item_budget=false;
    try{(void)per_item.prepare(image_input());}
    catch(const RequestError& error){item_budget=error.kind()==RequestErrorKind::MediaBudgetExceeded;}
    require(item_budget,"Qwen4 Vision accepted an item beyond its tower workspace");
    qwen4::Frontend fifty(ranks,config,generation,kMaximumQwen4VisionTokenBudget,1024);
    auto fifty_input=image_input();const auto part=fifty_input.messages.front().parts[1];
    for(int i=1;i<50;++i)fifty_input.messages.front().parts.push_back(part);
    const auto batch=fifty.prepare(std::move(fifty_input));
    require(batch.vision_items.size()==50 && batch.preparation.vision_tokens==50*image_tokens,
            "Qwen4 aggregate Vision budget failed fifty ordered images");

    require(!text_frontend.prepare_tokens({1},false).reusable_prefix &&
        text_frontend.prepare_tokens({1},true).reusable_prefix,
        "Qwen4 raw prompt did not honor the prefix identity flag");
}
}
int main(){
    const char* source=std::getenv("NINFER_QWEN4_SOURCE");if(!source)return 77;
    try{
        const std::filesystem::path root(source);
        const auto ranks=read(root/"tiktoken.model"),config=read(root/"tokenizer_config.json");
        auto tokenizer=qwen4::make_tokenizer(ranks,config);
        const auto generation=read(root/"generation_config.json");
        qwen4::Frontend frontend(ranks,config,generation);
        PromptInput input;input.messages.push_back({.parts={{.text="question"}}});
        auto thinking=frontend.prepare(std::move(input));
        auto output=frontend.make_output_session(thinking,{}, {},2);
        const auto literal=tokenizer.encode("literal </think> text",false);
        auto decision=output.preview(literal,1000,FinishReason::OutputLimit);
        require(!decision.finished() && output.reasoning_tokens()==0,"Qwen4 preview changed committed output state");
        require(collect(output.commit_preview(),OutputChannel::Reasoning)=="literal </think> text",
                "ordinary think spelling changed Qwen4 reasoning channel");
        require(output.reasoning_tokens()==literal.size(),"Qwen4 reasoning count includes a protocol boundary");
        auto budget=output.round_budget({.generated_tokens_remaining=20});
        const auto close=tokenizer.encode("</think>",true).at(0);
        require(budget.generated_tokens_remaining==1 && budget.forced_token==close,"Qwen4 thinking budget did not force its close ID");
        std::vector<TokenId> answer{close};const auto content=tokenizer.encode(" answer",false);
        answer.insert(answer.end(),content.begin(),content.end());answer.push_back(248046);
        decision=output.preview(answer,1000,FinishReason::OutputLimit);
        require(decision.finish_reason==FinishReason::StopToken && decision.accepted_tokens==answer.size(),"Qwen4 terminal token frontier differs");
        const auto published=output.commit_preview();
        require(collect(published,OutputChannel::Content)==" answer" && collect(published,OutputChannel::Reasoning).empty(),
                "Qwen4 control close or hidden EOS leaked into output");
        auto plain=frontend.prepare_tokens({1});
        StopPolicy stops;stops.strings.push_back({.text="STOP"});
        auto stopped=frontend.make_output_session(plain,stops);
        const auto first=tokenizer.encode("abcST",false),second=tokenizer.encode("OPtail",false);
        decision=stopped.preview(first,1000,FinishReason::OutputLimit);
        require(!decision.finished() && collect(stopped.commit_preview(),OutputChannel::Content)=="abc","Qwen4 stop suffix was published early");
        decision=stopped.preview(second,1000,FinishReason::OutputLimit);
        require(decision.finish_reason==FinishReason::StopString && decision.accepted_tokens>0 && decision.accepted_tokens<=second.size(),"Qwen4 cross-round stop did not license a prefix");
        require(stopped.commit_preview().empty(),"Qwen4 excluded stop string or following text leaked");
        auto byte_id=[&](unsigned byte){for(int id=0;id<256;++id)if(tokenizer.token_bytes(id)==std::string(1,static_cast<char>(byte)))return id;throw std::runtime_error("byte rank absent");};
        auto utf8=frontend.make_output_session(plain,{});
        std::vector<TokenId> prefix{byte_id(0xe4)};
        decision=utf8.preview(prefix,3,FinishReason::OutputLimit);require(utf8.commit_preview().empty(),"Qwen4 incomplete UTF-8 prefix was emitted");
        std::vector<TokenId> suffix{byte_id(0xb8),byte_id(0xad)};
        decision=utf8.preview(suffix,2,FinishReason::OutputLimit);
        require(decision.finish_reason==FinishReason::OutputLimit && collect(utf8.commit_preview(),OutputChannel::Content)=="中","Qwen4 UTF-8 byte-token assembly differs");
        auto invalid=frontend.make_output_session(plain,{});const std::vector<TokenId> bad{byte_id(0x80)};
        decision=invalid.preview(bad,1,FinishReason::OutputLimit);
        require(collect(invalid.commit_preview(),OutputChannel::Content)=="\xef\xbf\xbd","Qwen4 invalid byte did not produce a replacement");
        auto cancelled=frontend.make_output_session(plain,{});
        (void)cancelled.preview(prefix,100,FinishReason::OutputLimit);(void)cancelled.commit_preview();
        decision=cancelled.preview_terminal(FinishReason::Cancelled);
        require(decision.accepted_tokens==0 && collect(cancelled.commit_preview(),OutputChannel::Content)=="\xef\xbf\xbd","Qwen4 cancellation lost a pending byte prefix");
        test_vision(ranks,config,generation,tokenizer,frontend);
        std::cout<<"PASS Qwen4 frontend controls, Vision patches and positions, output transactions, UTF-8 and thinking budget\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
