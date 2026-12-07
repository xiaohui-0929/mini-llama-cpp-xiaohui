#ifndef INCLUDE_MINI_LLAMA_QUANT_H_
#define INCLUDE_MINI_LLAMA_QUANT_H_

#include <vector>

#include "mini_llama/tensor_and_Ops/tensor.h"
#include "mini_llama/quant/quantized_tensor.h"

namespace mini_llama {
// ----------------------------------------------------------------------
// Quantize / Dequantize (Q8_0)
// ----------------------------------------------------------------------
std::vector<BlockQ80> QuantizeToQ80(const Tensor& src);

// shape 必须和原始 tensor 的 shape 匹配
Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks,
                         const std::vector<int>& shape);

}   // mini_llame

#endif  // INCLUDE_MINI_LLAMA_QUANT_H_