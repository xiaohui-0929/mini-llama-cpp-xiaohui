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

// ----------------------------------------------------------------------
// Quantize / Dequantize (Q4_0)
// ----------------------------------------------------------------------
std::vector<BlockQ40> QuantizeToQ40(const Tensor& src);

Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks,
                         const std::vector<int>& shape);

Tensor DequantizeFromQ4K(const std::vector<BlockQ4K>& blocks,
                         const std::vector<int>& shape);

Tensor DequantizeFromQ6K(const std::vector<BlockQ6K>& blocks,
                         const std::vector<int>& shape);

// Q8_0 Linear算子
Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<int>& weight_shape);

// Q8_0 Linear算子
Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<int>& weight_shape);

// Q4_K Linear算子
Tensor LinearQ4K(const Tensor& x, const std::vector<BlockQ4K>& weight,
                 const std::vector<int>& weight_shape);

// Q6_K Linear算子
Tensor LinearQ6K(const Tensor& x, const std::vector<BlockQ6K>& weight,
                 const std::vector<int>& weight_shape);

// 伪量化乘法
// 仅用于测试用例里，检查 Q8_0 和 F32 相乘差异
Tensor MatmulQ80(const std::vector<BlockQ80>& weight, 
                 const Tensor& input,
                 const std::vector<int>& weight_shape);

// 比较相同输入下
// Q8_0 和 F32 乘法运算后的最大误差
float CompareMatmulError(const Tensor& weight, const Tensor& input);

}   // mini_llame

#endif  // INCLUDE_MINI_LLAMA_QUANT_H_