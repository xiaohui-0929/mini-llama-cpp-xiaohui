#ifndef INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_
#define INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_

#include <cstdint>
#include <vector>
#include <string>
#include <stdexcept>

#include "mini_llama/tensor_and_Ops/tensor.h"

namespace mini_llama {

// 量化类型
enum class QuantType {
    kF32,
    kQ80,
    kQ40,
    kQ4K,
    kQ6K,
};

//-------------------------------------------------------------------------
// Q8_0 block layout 和ggml保持一致
//-------------------------------------------------------------------------
constexpr int kQ80BlockSize = 32;

struct BlockQ80 {
    uint16_t d;     // FP16 block的缩放因子
    int8_t qs[32];  // int8 32个量化值
};

static_assert(sizeof(BlockQ80) == sizeof(uint16_t) + kQ80BlockSize, 
              "worng Q8_0 block size");

//-------------------------------------------------------------------------
// Q4_0 block layout 和ggml保持一致
//-------------------------------------------------------------------------
constexpr int kQ40BlockSize = 32;

struct BlockQ40 {
    uint16_t d;     // FP16 block的缩放因子
    uint8_t qs[16]; // int8 32个量化值 每byte存放2个
};

static_assert(sizeof(BlockQ40) == sizeof(uint16_t) + kQ40BlockSize / 2,
              "worng Q4_0 block size");

//-------------------------------------------------------------------------
// Q4_K block layout 和ggml保持一致
//-------------------------------------------------------------------------
constexpr int kQ4KBlockSize = 256;

struct BlockQ4K {
    uint16_t d;             // super-block 的 scale
    uint16_t dmin;          // super-block 的 min 偏移基准
    uint8_t scales[12];     // 8 组 scale + 8 组 min，每个 6 bit 打包
    uint8_t qs[128];        // 256个量化值
};

static_assert(sizeof(BlockQ4K) == sizeof(uint16_t) * 2 + 12 + kQ4KBlockSize / 2,
              "worng Q4_K block size");

//-------------------------------------------------------------------------
// Q6_K block layout 和ggml保持一致
//-------------------------------------------------------------------------
constexpr int kQ6KBlockSize = 256;

struct BlockQ6K {
    uint8_t ql[128];    // 低 4 位量化值，每字节 2 个
    uint8_t qh[64];     // 高 2 位量化值，每字节 4 个
    int8_t scales[16];  // 16 个子块缩放因子，每 16 个权重一个
    uint16_t d;         // FP16 super-block 缩放因子
};

static_assert(sizeof(BlockQ6K) == kQ6KBlockSize / 2 + kQ6KBlockSize / 4 +
                                    kQ6KBlockSize / 16 + sizeof(uint16_t),
              "worng Q6_K block size");

//-------------------------------------------------------------------------
// QuantizedTensor
//-------------------------------------------------------------------------
struct QuantizedTensor {
    QuantType type = QuantType::kF32;
    std::vector<int> shape;

    std::vector<float> f32_data = {};
    std::vector<BlockQ80> q8_0_data = {};
    std::vector<BlockQ40> q4_0_data = {};
    std::vector<BlockQ4K> q4_k_data = {};
    std::vector<BlockQ6K> q6_k_data = {};

    // 获取元素个数
    size_t num_elements() const {
        size_t n = 1;
        for (int d : shape) {
            n *= static_cast<size_t>(d);
        }
        return n;
    }

    // 输出shape的字符串表达
    std::string ShapeStringShort() const {
        std::string s = "[";
        for (size_t i = 0; i < shape.size(); ++i) {
            s += std::to_string(shape[i]);
            if (i < shape.size() - 1) {
                s += ", ";
            }
        }
        s += "]";
        return s;
    }

    // 判断shape是否符合预期
    void AssertShape(const std::vector<int>& expected, std::string_view caller) const {
        if (shape != expected) {
            throw std::runtime_error(
                std::string(caller) + ": shape mismatch, expected " +
                QuantizedTensor{QuantType::kF32, expected}.ShapeStringShort() +
                ", got " + ShapeStringShort());
        }
    }

    // 获取维数
    int num_dims() const {
        return static_cast<int>(shape.size());
    }
};

// F32 Tensor 转为 QuantizedTensor
QuantizedTensor ToQuantizedTensor(const Tensor& t);

// QuantizedTensor 转为 F32 Tensor
Tensor ToTensor(const QuantizedTensor& q);

}   // mini_llama

#endif  // INCLUDE_MINI_LLAMA_QUANTIZED_TENSOR_H_