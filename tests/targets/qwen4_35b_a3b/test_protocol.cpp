#include "targets/qwen4_35b_a3b/impl/protocol.h"

#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
using Json = nlohmann::ordered_json;

std::string read(const std::filesystem::path& path){
    std::ifstream input(path,std::ios::binary);
    if(!input)throw std::runtime_error("cannot read "+path.string());
    return std::string(std::istreambuf_iterator<char>(input),{});
}
}
int main(){
    const auto* source=std::getenv("NINFER_QWEN4_SOURCE");if(!source)return 77;
    try{
        using namespace ninfer;
        const std::filesystem::path root(source);
        auto tokenizer=targets::qwen4_35b_a3b::make_tokenizer(read(root/"tiktoken.model"),read(root/"tokenizer_config.json"));
        const auto fixture=Json::parse(read(std::filesystem::path(NINFER_SOURCE_DIR)/"tests/targets/qwen4_35b_a3b/protocol.json"));
        std::size_t count=0;
        for(const auto& row:fixture.at("cases")){
            PromptInput prompt;
            prompt.options.enable_thinking=row.at("enable_thinking").get<bool>();
            prompt.options.add_generation_prompt=row.value("add_generation_prompt",true);
            prompt.options.preserve_thinking=row.value("preserve_thinking",true);
            if(row.contains("reasoning_effort"))prompt.options.reasoning_effort=
                row.at("reasoning_effort")=="low"?ReasoningEffort::Low:ReasoningEffort::XHigh;
            if(row.contains("tools"))
                for(const auto& tool:row.at("tools"))prompt.options.tool_jsons.push_back(tool.dump());
            for(const auto& message:row.at("messages")){
                ChatMessage out;const auto role=message.at("role").get<std::string>();
                if(role=="system")out.role=ChatRole::System;
                else if(role=="developer")out.role=ChatRole::Developer;
                else if(role=="user")out.role=ChatRole::User;
                else if(role=="assistant")out.role=ChatRole::Assistant;
                else if(role=="tool")out.role=ChatRole::Tool;
                else throw std::runtime_error("invalid fixture role");
                const auto& content=message.at("content");
                if(content.is_string())out.parts.push_back({.text=content.get<std::string>()});
                else if(content.is_array())
                    for(const auto& part:content){
                        const auto type=part.value("type","text");
                        if(type=="text")out.parts.push_back({.text=part.at("text").get<std::string>()});
                        else out.parts.push_back({.kind=MessagePartKind::Media,
                            .media={.kind=type=="image"?MediaKind::Image:MediaKind::Video}});
                    }
                out.reasoning_content=message.value("reasoning_content","");
                out.tool_call_id=message.value("tool_call_id","");
                if(message.contains("tool_calls"))
                    for(const auto& call:message.at("tool_calls")){
                        const auto& function=call.at("function");
                        out.tool_calls.push_back({
                            .id=call.at("id").get<std::string>(),
                            .name=function.at("name").get<std::string>(),
                            .arguments_json=function.at("arguments").get<std::string>(),
                        });
                    }
                prompt.messages.push_back(std::move(out));
            }
            const auto result=targets::qwen4_35b_a3b::encode_chat(tokenizer,std::move(prompt));
            if(result.ids!=row.at("ids").get<std::vector<TokenId>>())
                throw std::runtime_error("Qwen4 source protocol IDs differ at fixture "+
                                         row.value("label",std::to_string(count)));
            if(result.starts_in_reasoning!=(row.at("enable_thinking").get<bool>() && row.value("add_generation_prompt",true)))
                throw std::runtime_error("Qwen4 output channel start differs");
            std::vector<std::string> media;
            for(const auto& item:result.media)media.push_back(item.kind==MediaKind::Image?"image":"video");
            if(media!=row.value("media",std::vector<std::string>{}))
                throw std::runtime_error("Qwen4 media order differs from native prompt order");
            ++count;
        }
        std::cout<<"PASS "<<count<<" exact Qwen4 source protocol fixtures for controls, reasoning, tools and media\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
