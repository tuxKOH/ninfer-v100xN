// ninfer::ops - rmsnorm wrapper: public api validation and launcher dispatch.
#include "ninfer/ops/rmsnorm.h"
#include "ninfer/ops/gated_rmsnorm.h"

#include "ops/launcher/rmsnorm.h" // detail::rmsnorm_launch

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninfer::ops {
namespace {

std::int64_t numel_allow_zero(const Tensor& t, const char* label) {
    bool has_zero = false;
    for (int d = 0; d < 4; ++d) {
        if (t.ne[d] < 0) {
            throw std::invalid_argument(std::string("rmsnorm: ") + label +
                                        " dimensions must be nonnegative");
        }
        if (t.ne[d] == 0) { has_zero = true; }
    }
    if (has_zero) { return 0; }

    std::int64_t total = 1;
    for (int d = 0; d < 4; ++d) {
        if (total > std::numeric_limits<std::int64_t>::max() / t.ne[d]) {
            throw std::overflow_error("rmsnorm: tensor size overflows int64");
        }
        total *= t.ne[d];
    }
    return total;
}

void require_same_shape(const Tensor& a, const Tensor& b, const char* b_label) {
    for (int d = 0; d < 4; ++d) {
        if (a.ne[d] != b.ne[d]) {
            throw std::invalid_argument(std::string("rmsnorm: x/") + b_label +
                                        " shapes must match");
        }
    }
}

} // namespace

namespace {

void rmsnorm_impl(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                  const Tensor* z, Tensor& out, cudaStream_t stream,bool sigmoid_gate=false) {
    const bool half_profile=x.dtype==DType::FP16 && out.dtype==DType::FP16 &&
        (z==nullptr || z->dtype==DType::FP16) &&
        (x.ne[0]==128 || x.ne[0]==256 || x.ne[0]==2048 || x.ne[0]==8192);
    const bool bf16_profile=x.dtype==DType::BF16 &&
        (out.dtype==DType::BF16 || (z!=nullptr && out.dtype==DType::FP16)) &&
        (z==nullptr || z->dtype==DType::BF16);
    if(weight.dtype!=DType::BF16 || (!half_profile && !bf16_profile))
        throw std::invalid_argument("rmsnorm: dtype is outside the registered A16 profile");
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("rmsnorm: eps must be positive and finite");
    }

    const std::int64_t n = numel_allow_zero(x, "x");
    (void)numel_allow_zero(out, "out");
    (void)numel_allow_zero(weight, "weight");
    require_same_shape(x, out, "out");
    if (z != nullptr) {
        (void)numel_allow_zero(*z, "z");
        require_same_shape(x, *z, "z");
    }
    if (weight.ne[0] != x.ne[0] || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm: weight must be 1-D with ne[0] == x.ne[0]");
    }
    if (n == 0) { return; }
    const std::int64_t rows = n / x.ne[0];
    if (rows > std::numeric_limits<int>::max()) {
        throw std::overflow_error("rmsnorm: row count exceeds CUDA grid limit");
    }

    if (!x.is_contiguous() || !weight.is_contiguous() || !out.is_contiguous() ||
        (z != nullptr && !z->is_contiguous())) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || out.data == nullptr ||
        (z != nullptr && z->data == nullptr)) {
        throw std::invalid_argument("rmsnorm: x/weight/z/out data must be non-null");
    }

    detail::rmsnorm_launch(x, weight, eps, unit_offset, z, out, stream,sigmoid_gate);
}

} // namespace

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, unit_offset, nullptr, out, stream);
}

void rmsnorm_fp16_pair(const Tensor& embedding, const Tensor& embedding_gain, Tensor& embedding_out,
                       const Tensor& hidden, const Tensor& hidden_gain, Tensor& hidden_out,
                       float eps, cudaStream_t stream) {
    require_same_shape(embedding, embedding_out, "embedding_out");
    require_same_shape(hidden, hidden_out, "hidden_out");
    const auto row_count = embedding.ne[1];
    const auto valid = [](const Tensor& value, DType dtype, int width, int rows) {
        return value.data && value.dtype == dtype && value.is_contiguous() && value.ne[0] == width &&
            value.ne[1] == rows && value.ne[2] == 1 && value.ne[3] == 1 &&
            reinterpret_cast<std::uintptr_t>(value.data) % 16 == 0;
    };
    if (row_count < 1 || row_count > 6 || !std::isfinite(eps) || eps <= 0.F ||
        !valid(embedding, DType::FP16, 2048, row_count) || !valid(embedding_out, DType::FP16, 2048, row_count) ||
        !valid(hidden, DType::FP16, 8192, row_count) || !valid(hidden_out, DType::FP16, 8192, row_count) ||
        !valid(embedding_gain, DType::BF16, 2048, 1) || !valid(hidden_gain, DType::BF16, 8192, 1)) {
        throw std::invalid_argument("paired FP16 RMSNorm requires aligned matching [2048,T] and [8192,T] rows with T1..6");
    }
    detail::rmsnorm_fp16_pair_launch(embedding, embedding_gain, embedding_out, hidden, hidden_gain, hidden_out, eps, stream);
}

void rmsnorm_four_streams(const Tensor& x, const std::array<Tensor, 4>& weights, float eps,
                          Tensor& out, cudaStream_t stream) {
    require_same_shape(x, out, "out");
    if (x.dtype != DType::FP16 || out.dtype != DType::FP16 || x.ne[0] != 2048 || x.ne[1] != 4 ||
        x.ne[2] <= 0 || x.ne[2] > std::numeric_limits<int>::max() / 4 || x.ne[3] != 1 ||
        !x.data || !out.data || x.data == out.data || !x.is_contiguous() || !out.is_contiguous() ||
        !(eps > 0.F) || !std::isfinite(eps)) {
        throw std::invalid_argument("four-stream RMSNorm requires disjoint FP16 [2048,4,T] activations and finite positive epsilon");
    }
    for (const auto& weight : weights) {
        if (weight.dtype != DType::BF16 || weight.ne[0] != 2048 || weight.ne[1] != 1 ||
            weight.ne[2] != 1 || weight.ne[3] != 1 || !weight.data || !weight.is_contiguous()) {
            throw std::invalid_argument("four-stream RMSNorm requires one BF16 [2048] gain per stream");
        }
    }
    detail::rmsnorm_four_streams_launch(x, weights, eps, out, stream);
}

void gated_rmsnorm(const Tensor& x, const Tensor& weight, const Tensor& z, float eps, Tensor& out,
                   cudaStream_t stream) {
    rmsnorm_impl(x, weight, eps, false, &z, out, stream);
}

void gated_rmsnorm(const Tensor& x,const Tensor& weight,const Tensor& z,float eps,
                   GatedNormActivation activation,Tensor& out,cudaStream_t stream){
    if(activation!=GatedNormActivation::Silu && activation!=GatedNormActivation::Sigmoid)
        throw std::invalid_argument("gated RMSNorm requires Silu or Sigmoid activation");
    rmsnorm_impl(x,weight,eps,false,&z,out,stream,activation==GatedNormActivation::Sigmoid);
}

} // namespace ninfer::ops
