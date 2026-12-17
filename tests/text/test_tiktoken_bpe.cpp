#include "text/tiktoken_bpe.h"

#include <nlohmann/json.hpp>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace {
std::string read(const std::filesystem::path& path){
    std::ifstream input(path,std::ios::binary);
    if(!input)throw std::runtime_error("cannot read "+path.string());
    return std::string(std::istreambuf_iterator<char>(input),{});
}
}
int main(){
    const auto* source=std::getenv("NINFER_QWEN4_SOURCE");if(!source)return 77;
    try{
        const std::filesystem::path root(source);
        const auto config=nlohmann::json::parse(read(root/"tokenizer_config.json"));
        std::unordered_map<std::string,int> specials;
        const auto& known=config.at("added_tokens_decoder");
        for(int id=248044;id<248320;++id){
            const auto key=std::to_string(id);
            specials.emplace(known.contains(key)?known.at(key).at("content").get<std::string>():
                "<|reserved_token_"+key+"|>",id);
        }
        ninfer::text::TiktokenBpe tokenizer(read(root/"tiktoken.model"),std::move(specials));
        const auto fixture=nlohmann::json::parse(read(std::filesystem::path(NINFER_SOURCE_DIR)/"tests/text/qwen4-bpe.json"));
        for(const auto& row:fixture.at("cases")){
            const auto text=row.at("text").get<std::string>();
            const auto actual=tokenizer.encode(text,row.at("allow_special").get<bool>());
            if(actual!=row.at("ids").get<std::vector<ninfer::TokenId>>())
                throw std::runtime_error("byte-BPE source IDs differ for "+row.at("text").dump());
            std::string restored;for(auto id:actual)restored+=tokenizer.token_bytes(id);
            if(restored!=text)throw std::runtime_error("byte-BPE decoded bytes differ");
        }
        if(tokenizer.vocabulary_size()!=248320)throw std::runtime_error("byte-BPE vocabulary differs");
        for(int id=0;id<248320;++id)
            if(tokenizer.token_bytes(id).empty() || tokenizer.is_special(id)!=(id>=248044))
                throw std::runtime_error("byte-BPE token domain differs");
        std::cout<<"PASS exact Qwen4 source byte-BPE IDs, ordinary/control segments, UTF-8 and byte decoding\n";
    }catch(const std::exception& error){std::cerr<<error.what()<<'\n';return 1;}
}
