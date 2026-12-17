#include "text/tiktoken_bpe.h"
#include "text/qwen_bpe.h"

#include <algorithm>
#include <charconv>
#include <limits>
#include <stdexcept>

namespace ninfer::text {
namespace {
std::string decode_word(std::string_view encoded){
    constexpr std::string_view alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    unsigned accumulator=0;int bits=0;std::string result;
    for(char c:encoded){
        if(c=='=')break;
        const auto index=alphabet.find(c);
        if(index==std::string_view::npos)throw std::invalid_argument("invalid base64 byte-BPE rank word");
        accumulator=(accumulator<<6)|static_cast<unsigned>(index);bits+=6;
        if(bits>=8){bits-=8;result.push_back(static_cast<char>((accumulator>>bits)&255));}
    }
    if(result.empty())throw std::invalid_argument("empty byte-BPE rank word");
    return result;
}
void ordinary(std::vector<TokenId>& ids,std::string_view text,
              const std::unordered_map<std::string,int>& ranks,EncodingControl& control){
    for(auto word:qwen_bpe_words(text,control)){
        if(const auto match=ranks.find(std::string(word));match!=ranks.end()){
            ids.push_back(match->second);continue;
        }
        std::vector<std::string> pieces;
        for(char byte:word)pieces.emplace_back(1,byte);
        while(pieces.size()>1){
            control.check();int best=std::numeric_limits<int>::max();std::size_t at=pieces.size();
            for(std::size_t i=0;i+1<pieces.size();++i){
                control.step();const auto match=ranks.find(pieces[i]+pieces[i+1]);
                if(match!=ranks.end() && match->second<best){best=match->second;at=i;}
            }
            if(at==pieces.size())break;
            pieces[at]+=pieces[at+1];pieces.erase(pieces.begin()+at+1);
        }
        for(const auto& piece:pieces)ids.push_back(ranks.at(piece));
    }
}
}
TiktokenBpe::TiktokenBpe(std::string_view data,std::unordered_map<std::string,int> specials){
    while(!data.empty()){
        const auto end=data.find('\n');auto line=data.substr(0,end);
        data=end==std::string_view::npos?std::string_view{}:data.substr(end+1);
        while(!line.empty() && (line.back()=='\r' || line.back()==' '))line.remove_suffix(1);
        if(line.empty())continue;
        const auto separator=line.find(' ');
        if(separator==std::string_view::npos)throw std::invalid_argument("byte-BPE rank line lacks an ID");
        int id=-1;const auto digits=line.substr(separator+1);
        const auto [last,error]=std::from_chars(digits.data(),digits.data()+digits.size(),id);
        if(error!=std::errc{} || last!=digits.data()+digits.size() || id!=int(words_.size()))
            throw std::invalid_argument("byte-BPE ranks must have consecutive ordered IDs");
        auto word=decode_word(line.substr(0,separator));
        if(!ranks_.emplace(word,id).second)throw std::invalid_argument("duplicate byte-BPE rank word");
        words_.push_back(std::move(word));
    }
    const auto base=words_.size();special_.resize(base+specials.size(),false);words_.resize(special_.size());
    for(auto& [word,id]:specials){
        if(word.empty() || id<int(base) || id>=int(words_.size()) || !words_[id].empty())
            throw std::invalid_argument("byte-BPE special IDs must cover a distinct consecutive suffix");
        words_[id]=word;special_[id]=true;
        controls_[static_cast<unsigned char>(word.front())].emplace_back(std::move(word),id);
    }
    for(auto& candidates:controls_)
        std::sort(candidates.begin(),candidates.end(),[](const auto& a,const auto& b){return a.first.size()>b.first.size();});
}
std::vector<TokenId> TiktokenBpe::encode(std::string_view text,bool allow_special,const PreparationControl& preparation)const{
    EncodingControl control(preparation);std::vector<TokenId> ids;
    if(!allow_special){ordinary(ids,text,ranks_,control);return ids;}
    std::size_t begin=0,position=0;
    while(position<text.size()){
        control.step();const auto& candidates=controls_[static_cast<unsigned char>(text[position])];
        bool found=false;
        for(const auto& [word,id]:candidates){
            if(text.substr(position,word.size())==word){
                ordinary(ids,text.substr(begin,position-begin),ranks_,control);
                ids.push_back(id);position+=word.size();begin=position;found=true;break;
            }
        }
        if(!found)++position;
    }
    ordinary(ids,text.substr(begin),ranks_,control);control.check();return ids;
}
std::string_view TiktokenBpe::token_bytes(TokenId token)const{
    if(token<0 || token>=int(words_.size()))throw std::out_of_range("token outside byte-BPE vocabulary");
    return words_[token];
}
bool TiktokenBpe::is_special(TokenId token)const noexcept{
    return token>=0 && token<int(special_.size()) && special_[token];
}
} // namespace ninfer::text
