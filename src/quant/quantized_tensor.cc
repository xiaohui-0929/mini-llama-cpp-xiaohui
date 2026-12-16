#include "mini_llama/quant/quantized_tensor.h"

#include <limits>

namespace mini_llama{
    
QuantizedTensor ToQuantizedTensor(const Tensor& t) {
    QuantizedTensor q;
    q.type = QuantType::kF32;
    q.shape = t.shape;
    q.f32_data = t.data;
    return q;
}

Tensor ToTensor(const QuantizedTensor& q) {
    if (q.type != QuantType::kF32) {
        throw std::runtime_error{
            "(ToTensor): expected F32 QuantizedTensor, got quantized type"
        };
    }
    size_t element_num = 1;
    for (size_t i = 0; i < q.shape.size(); ++i) {
        if (q.shape[i] <= 0) {
            throw std::runtime_error(
                "(ToTensor): dimension at axis " + std::to_string(i) +
                " must be positive, got " + std::to_string(q.shape[i])
            );
        }

        size_t dim = static_cast<size_t>(q.shape[i]);
        if (element_num > std::numeric_limits<size_t>::max() / dim) {
            throw std::runtime_error(
                "(ToTensor): QuantizedTensor shape element count overflow"
            );
        }
        element_num *= q.shape[i];
    }
    if (element_num != q.f32_data.size()) {
        throw std::runtime_error(
            "(ToTensor): QuantizedTensor shape element count mismatch f32_data size"
        );
    }

    Tensor t(q.shape, 0.0f);
    if (q.f32_data.size() == t.data.size()) {
        t.data = q.f32_data;
    }
    return t;
}

} // namespace mini_llama
