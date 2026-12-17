#pragma once

#include "ops/op_tester.h"
#include <bit>

namespace ninfer::test {
inline std::uint16_t a16_bits(float value,bool fp16){
    return fp16?std::bit_cast<std::uint16_t>(static_cast<_Float16>(value)):f32_to_bf16(value);
}
inline float a16_float(std::uint16_t value,bool fp16){
    return fp16?static_cast<float>(std::bit_cast<_Float16>(value)):bf16_to_f32(value);
}
inline void round_to_a16(std::vector<float>& values,bool fp16){
    for(auto& value:values)value=a16_float(a16_bits(value,fp16),fp16);
}
inline DeviceBuffer to_device_a16(const std::vector<float>& values,bool fp16){
    std::vector<std::uint16_t> bits(values.size());
    for(std::size_t i=0;i<bits.size();++i)bits[i]=a16_bits(values[i],fp16);
    return to_device(bits);
}
inline std::vector<double> from_device_a16(const void* source,std::size_t count,bool fp16){
    const auto bits=from_device<std::uint16_t>(source,count);
    std::vector<double> values(count);
    for(std::size_t i=0;i<count;++i)values[i]=a16_float(bits[i],fp16);
    return values;
}
} // namespace ninfer::test
