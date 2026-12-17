#include "targets/qwen4_35b_a3b/impl/protocol.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::targets::qwen4_35b_a3b {
namespace {
using Json=nlohmann::ordered_json;

std::string trim(std::string_view text,bool left,bool right){
    const auto spans=text::unicode_internal::utf8_codepoints(text,"Qwen4 assistant history");
    std::size_t first=0,last=spans.size();
    if(left)while(first<last && text::unicode_internal::is_whitespace(spans[first].value))++first;
    if(right)while(last>first && text::unicode_internal::is_whitespace(spans[last-1].value))--last;
    const auto begin=first==spans.size()?text.size():spans[first].offset;
    const auto end=last==spans.size()?text.size():spans[last].offset;
    return std::string(text.substr(begin,end-begin));
}
std::string_view role_name(ChatRole role){
    switch(role){
    case ChatRole::System:case ChatRole::Developer:return "system";
    case ChatRole::User:return "user";
    case ChatRole::Assistant:return "assistant";
    case ChatRole::Tool:return "tool";
    }
    throw std::invalid_argument("invalid Qwen4 chat role");
}

// Qwen4's checkpoint encoder uses Python JSON separators and preserves the
// input key order. Spaces inside strings are part of the tool data.
std::string tool_json_text(const Json& value){
    const auto compact=value.dump();
    std::string result;
    result.reserve(compact.size());
    bool in_string=false,escaped=false;
    for(char ch:compact){
        result+=ch;
        if(in_string){
            if(escaped)escaped=false;
            else if(ch=='\\')escaped=true;
            else if(ch=='"')in_string=false;
        }else if(ch=='"')in_string=true;
        else if(ch==',' || ch==':')result+=' ';
    }
    return result;
}

Json parse_tool_json(std::string_view text,const char* description){
    auto value=Json::parse(text,nullptr,false);
    if(value.is_discarded())throw std::invalid_argument(description);
    return value;
}

Json tool_definition(std::string_view text){
    auto schema=parse_tool_json(text,"invalid Qwen4 tool definition JSON");
    if(!schema.is_object())throw std::invalid_argument("Qwen4 tool definitions must be objects");
    if(schema.contains("function")){
        if(schema.contains("type") && schema["type"]=="function")return schema;
        return {{"type","function"},{"function",std::move(schema["function"])}};
    }
    return {{"type","function"},{"function",std::move(schema)}};
}

std::string tool_call_body(const ToolCall& call){
    std::string body="<function="+call.name+">\n";
    const auto arguments=trim(call.arguments_json,true,true);
    const auto write_parameters=[&](const Json& object){
        if(!object.is_object())
            throw std::invalid_argument("Qwen4 tool arguments must be an object or a list of objects");
        for(const auto& [key,value]:object.items()){
            body+="<parameter="+key+">\n";
            body+=value.is_string()?value.get_ref<const std::string&>():tool_json_text(value);
            body+="\n</parameter>\n";
        }
    };
    if(!arguments.empty()){
        const auto value=parse_tool_json(arguments,"invalid Qwen4 tool arguments JSON");
        if(value.is_array()){
            for(const auto& object:value)write_parameters(object);
        }else if(!value.is_null())write_parameters(value);
    }
    body+="</function>\n";
    return body;
}

void order_tool_results(std::vector<ChatMessage>& messages){
    std::unordered_map<std::string_view,std::size_t> call_order;
    for(auto current=messages.begin();current!=messages.end();){
        if(current->role==ChatRole::Assistant){
            call_order.clear();
            for(std::size_t i=0;i<current->tool_calls.size();++i){
                const auto& id=current->tool_calls[i].id;
                if(!id.empty())call_order.emplace(id,i);
            }
        }
        if(current->role!=ChatRole::Tool){
            ++current;
            continue;
        }
        const auto end=std::find_if(current,messages.end(),[](const ChatMessage& message){
            return message.role!=ChatRole::Tool;
        });
        if(std::all_of(current,end,[&](const ChatMessage& message){
            return call_order.contains(message.tool_call_id);
        })){
            std::stable_sort(current,end,[&](const ChatMessage& a,const ChatMessage& b){
                return call_order.at(a.tool_call_id)<call_order.at(b.tool_call_id);
            });
        }
        current=end;
    }
}
}
text::TiktokenBpe make_tokenizer(std::string_view ranks,std::string_view configuration){
    const auto config=nlohmann::json::parse(configuration);
    const auto& known=config.at("added_tokens_decoder");
    std::unordered_map<std::string,int> specials;
    for(int id=248044;id<248320;++id){
        const auto key=std::to_string(id);
        specials.emplace(known.contains(key)?known.at(key).at("content").get<std::string>():
            "<|reserved_token_"+key+"|>",id);
    }
    text::TiktokenBpe tokenizer(ranks,std::move(specials));
    if(tokenizer.vocabulary_size()!=248320 || tokenizer.encode("<|im_start|>",true)!=std::vector<TokenId>{248045} ||
        tokenizer.encode("<|im_end|>",true)!=std::vector<TokenId>{248046} ||
        tokenizer.token_bytes(kThinkingOpenToken)!="<think>" ||
        tokenizer.token_bytes(kThinkingCloseToken)!="</think>" ||
        tokenizer.token_bytes(kVisionStartToken)!="<|vision_start|>" ||
        tokenizer.token_bytes(kVisionEndToken)!="<|vision_end|>" ||
        tokenizer.token_bytes(kImagePadToken)!="<|image_pad|>" ||
        tokenizer.token_bytes(kVideoPadToken)!="<|video_pad|>")
        throw std::invalid_argument("Qwen4 tokenizer does not match its registered token domain");
    return tokenizer;
}
EncodedChat encode_chat(const text::TiktokenBpe& tokenizer,PromptInput input,const PreparationControl& control){
    std::string effort=input.options.enable_thinking?"high":"off";
    if(input.options.reasoning_effort){
        if(!input.options.enable_thinking)throw std::invalid_argument("Qwen4 reasoning effort conflicts with thinking off");
        switch(*input.options.reasoning_effort){
        case ReasoningEffort::Low:effort="low";break;
        case ReasoningEffort::XHigh:effort="xhigh";break;
        case ReasoningEffort::Medium:throw std::invalid_argument("Qwen4 does not define medium reasoning effort");
        }
    }
    order_tool_results(input.messages);
    std::size_t last_user=input.messages.size();
    for(std::size_t i=0;i<input.messages.size();++i)if(input.messages[i].role==ChatRole::User)last_user=i;
    EncodedChat out;
    auto segment=[&](std::string_view value,bool special){
        auto ids=tokenizer.encode(value,special,control);out.ids.insert(out.ids.end(),ids.begin(),ids.end());
    };
    segment("<|im_start|>system\n",true);
    segment("Reasoning effort is set to "+effort+".",false);
    if(!input.options.tool_jsons.empty()){
        segment("\n\n",true);
        segment("# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n",true);
        for(const auto& definition:input.options.tool_jsons){
            segment(tool_json_text(tool_definition(definition)),false);
            segment("\n",true);
        }
        segment("</tools>\n\nIf you choose to call a function, use exactly this format:\n",true);
        segment("<tool_call>\n",true);
        segment("<function={function-name}>\n"
            "<parameter={parameter-name}>\n"
            "{parameter-value}\n"
            "</parameter>\n"
            "</function>\n",false);
        segment("</tool_call>",true);
    }
    segment("<|im_end|>\n",true);
    for(std::size_t i=0;i<input.messages.size();++i){
        auto& message=input.messages[i];
        if(message.role!=ChatRole::Assistant && !message.tool_calls.empty())
            throw std::invalid_argument("only assistant messages may contain Qwen4 tool calls");
        const bool assistant=message.role==ChatRole::Assistant;
        segment("<|im_start|>"+std::string(role_name(message.role))+"\n",true);
        if(assistant){
            segment("<think>",true);
            if(input.options.preserve_thinking || last_user==input.messages.size() || i>=last_user)
                segment(trim(message.reasoning_content,true,true),false);
            segment("</think>",true);
            for(auto& part:message.parts){
                if(part.kind!=MessagePartKind::Text)break;
                part.text=trim(part.text,true,false);
                if(!part.text.empty())break;
            }
            for(auto at=message.parts.rbegin();at!=message.parts.rend();++at){
                if(at->kind!=MessagePartKind::Text)break;
                at->text=trim(at->text,false,true);
                if(!at->text.empty())break;
            }
        }
        for(auto& part:message.parts){
            if(part.kind==MessagePartKind::Text)segment(part.text,false);
            else {
                const auto pad=part.media.kind==MediaKind::Image?kImagePadToken:kVideoPadToken;
                out.ids.insert(out.ids.end(),{kVisionStartToken,pad,kVisionEndToken});
                out.media.push_back(std::move(part.media));
            }
        }
        for(const auto& call:message.tool_calls){
            segment("<tool_call>\n",true);
            segment(tool_call_body(call),false);
            segment("</tool_call>",true);
        }
        if(message.role==ChatRole::Tool)segment("\n<|im_end|>\n",true);
        else if(assistant){segment("<|im_end|>",true);segment("\n",true);}
        else segment("<|im_end|>\n",true);
    }
    if(input.options.add_generation_prompt){
        segment("<|im_start|>assistant\n",true);segment("<think>",true);
        if(effort=="off")segment("</think>",true);
        else out.starts_in_reasoning=true;
    }
    return out;
}
} // namespace ninfer::targets::qwen4_35b_a3b
