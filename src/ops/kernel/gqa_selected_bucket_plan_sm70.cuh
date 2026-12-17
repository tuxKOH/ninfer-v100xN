#pragma once

// Included inside the selected-GQA implementation namespace.
// Same unique Page4 union and fixed bucket ordering as selected_page4_plan.
template<bool Resident>
__global__ void selected_bucket_union(const int* selected,const int* positions,
    unsigned long long* bucket_entries,int* bucket_counts,int tokens,
    const int* logical_table,int logical_pages){
    extern __shared__ unsigned masks[];
    __shared__ int invalid,total;
    using Scan=cub::BlockScan<int,256>;
    __shared__ typename Scan::TempStorage scan;
    const int tid=threadIdx.x,bucket=blockIdx.x,group_row=blockIdx.y;
    const int first=group_row*selected_page4_queries-(positions[0]&7);
    const int start=max(0,-first),end=min(selected_page4_queries,tokens-first);
    const int last_group=start<end?positions[first+end-1]/4:-1;
    const int slots=last_group<bucket?0:(last_group-bucket)/splits+1;
    if(tid==0){invalid=0;total=0;}
    for(int i=tid;i<slots;i+=256)masks[i]=0;
    __syncthreads();
    for(int at=tid;at<selected_page4_queries*515;at+=256){
        const int local=at/515,slot=at%515,token=first+local;
        if(token<0 || token>=tokens)continue;
        if(positions[token]!=positions[0]+token){atomicOr(&invalid,1);continue;}
        const int* row=selected+static_cast<std::int64_t>(token)*2051;
        unsigned mask=0;int group=-1;
        if(slot<512){
            const int a=row[slot*4],b=row[slot*4+1],c=row[slot*4+2],d=row[slot*4+3];
            if(a<0 && b<0 && c<0 && d<0)continue;
            if(a<0 || (a&3) || b!=a+1 || c!=a+2 || d!=a+3){atomicOr(&invalid,1);continue;}
            group=a/4;
            for(int j=0;j<4;++j)if(a+j<=positions[token])mask|=1U<<j;
        }else{
            const int p=row[2048+slot-512];
            if(p<0 || p>positions[token])continue;
            group=p/4;mask=1U<<(p&3);
        }
        if(!mask || group%splits!=bucket)continue;
        if constexpr(Resident){
            const int page=group*4>>kPagedKVPageShift;
            if(page>=logical_pages || logical_table[page]<0)continue;
        }
        atomicOr(masks+group/splits,mask<<(local*4));
    }
    __syncthreads();
    auto* output=bucket_entries+(static_cast<std::int64_t>(group_row)*splits+bucket)*selected_page4_entries;
    for(int first_slot=0;first_slot<slots;first_slot+=256){
        const int index=first_slot+tid;
        const unsigned mask=index<slots?masks[index]:0;
        int offset,count;
        Scan(scan).ExclusiveSum(int(mask!=0),offset,count);
        const int base=total;
        if(mask){
            const unsigned group=index*splits+bucket;
            const unsigned ordered=(bucket<<selected_page4_group_bits)|group;
            output[base+offset]=(static_cast<unsigned long long>(ordered)<<32)|mask;
        }
        __syncthreads();
        if(tid==0)total+=count;
        __syncthreads();
    }
    if(tid==0)bucket_counts[group_row*splits+bucket]=invalid?-1:total;
}

__global__ void publish_selected_bucket_plan(const unsigned long long* entries,
    const int* counts,unsigned long long* plan){
    const int row=blockIdx.x,tid=threadIdx.x;
    __shared__ int offsets[splits+1],invalid;
    if(tid==0){
        invalid=0;offsets[0]=0;
        for(int bucket=0;bucket<splits;++bucket){
            const int n=counts[row*splits+bucket];invalid|=n<0;
            offsets[bucket+1]=offsets[bucket]+max(0,n);
        }
    }
    __syncthreads();
    auto* output=plan+static_cast<std::int64_t>(row)*selected_page4_stride;
    if(invalid){if(tid==0)output[0]=~0ULL;return;}
    if(tid==0)output[0]=offsets[splits];
    if(tid<=splits)output[tid+1]=offsets[tid];
    for(int bucket=0;bucket<splits;++bucket){
        const auto* source=entries+(static_cast<std::int64_t>(row)*splits+bucket)*selected_page4_entries;
        for(int at=tid;at<offsets[bucket+1]-offsets[bucket];at+=256)
            output[selected_page4_header+offsets[bucket]+at]=source[at];
    }
}
