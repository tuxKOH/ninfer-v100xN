#pragma once

#include "ops/common/bf16_vector.cuh"

namespace ninfer::ops {

__device__ __forceinline__ Bf16x8Pack allreduce_packet_load(const Bf16x8Pack* address) {
    uint4 bits;
    asm volatile("ld.volatile.global.v4.b32 {%0,%1,%2,%3},[%4];"
                 : "=r"(bits.x), "=r"(bits.y), "=r"(bits.z), "=r"(bits.w)
                 : "l"(address));
    return *reinterpret_cast<const Bf16x8Pack*>(&bits);
}

__device__ __forceinline__ void allreduce_packet_store(Bf16x8Pack* address,
                                                       const Bf16x8Pack& value) {
    const auto& bits = *reinterpret_cast<const uint4*>(&value);
    asm volatile("st.volatile.global.v4.b32 [%4],{%0,%1,%2,%3};"
                 : : "r"(bits.x), "r"(bits.y), "r"(bits.z), "r"(bits.w), "l"(address)
                 : "memory");
}

__device__ __forceinline__ bool allreduce_packet_ready(const Bf16x8Pack& received) {
    const auto words = *reinterpret_cast<const uint4*>(&received);
    // Detect a zero halfword in the complement, hence a reserved 0xffff
    // in the packet. Any borrow from a zero low half already means unready.
    const auto empty_halfword = [](unsigned bits) {
        return (bits & (~bits - 0x00010001U)) & 0x80008000U;
    };
    return (empty_halfword(words.x) | empty_halfword(words.y) |
            empty_halfword(words.z) | empty_halfword(words.w)) == 0;
}

} // namespace ninfer::ops
