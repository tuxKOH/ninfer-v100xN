#pragma once

#include "media/decode/decode.h"

namespace ninfer::media::decode {

inline constexpr int kVisionPatch=16;
inline constexpr int kVisionTemporal=2;
inline constexpr int kVisionMerge=2;
inline constexpr int kVisionPatchFeatures=3*kVisionTemporal*kVisionPatch*kVisionPatch;

struct ImageSize {
    int h;
    int w;
};

// Qwen-family dynamic pixel bounds with temporal pairs and 32-pixel spatial alignment.
ImageSize smart_resize_image(int height,int width,std::uint64_t min_pixels,std::uint64_t max_pixels);
ImageSize smart_resize_video(int frames,int height,int width,std::uint64_t min_pixels,std::uint64_t max_pixels);

// FFmpeg-decoded RGB images followed by antialiased uint8 bicubic resize.
Image resize_bicubic(const Image& input,ImageSize size,const std::function<void()>& checkpoint);

// Write one temporal pair as [H * W, 3 * 2 * 16 * 16] BF16 rows in spatial merge order.
// The caller supplies one output span for both frames, or passes the same image twice.
void write_vision_patch_pair(const Image& first,const Image& second,std::span<std::uint16_t> output,
                             const std::function<void()>& checkpoint);

} // namespace ninfer::media::decode
