#pragma once

#include "targets/qwen4_35b_a3b/impl/frontend.h"

#include <deque>
#include <mutex>

namespace ninfer::targets::qwen4_35b_a3b {

// One encoder per Program. Only the final BF16 rows are position independent.
class VisionCache {
    using Rows=std::vector<std::uint16_t>;
    struct Entry {
        MediaKind kind;
        std::array<int,3> grid;
        std::array<std::uint8_t,32> digest;
        std::shared_ptr<const Rows> rows;
    };
    static constexpr std::size_t limit=128*1024*1024/sizeof(std::uint16_t);
    std::mutex mutex_;
    std::deque<Entry> entries_;
    std::size_t elements_=0;
    std::shared_ptr<const Rows> find(const VisionItem& item)const{
        for(const auto& e:entries_)
            if(e.kind==item.kind && e.grid==item.grid && e.digest==item.content_digest)return e.rows;
        return {};
    }
public:
    std::shared_ptr<const Rows> lookup(const VisionItem& item){
        std::lock_guard lock(mutex_);
        return find(item);
    }
    void save(const VisionItem& item,Rows rows){
        if(rows.empty() || rows.size()>limit)return;
        std::lock_guard lock(mutex_);
        if(find(item))return;
        while(elements_+rows.size()>limit){
            elements_-=entries_.front().rows->size();
            entries_.pop_front();
        }
        entries_.push_back({item.kind,item.grid,item.content_digest,std::make_shared<const Rows>(std::move(rows))});
        elements_+=entries_.back().rows->size();
    }
};

} // namespace ninfer::targets::qwen4_35b_a3b
