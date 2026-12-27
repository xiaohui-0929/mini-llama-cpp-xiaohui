#include "mini_llama/quant/quant.h"

#include <cstring>
#include <cmath>
#include <algorithm>

#include "mini_llama/tensor_and_Ops/ops.h"
#include "mini_llama/tensor_and_Ops/thread_pool.h"

namespace mini_llama {

namespace {

constexpr float kFp16Max = 65504.0f;

// 通过位运算 将 float 转为 FP16
uint16_t FloatToFp16(float value) {
    // 将 value 按位取出
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    uint32_t sign = (bits >> 16) & 0x8000u; // 符号位 1
    int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;   // 指数 8
    uint32_t mantissa = bits & 0x7fffffu;   // 尾数 23

    if (exponent <= 0) {
        if (exponent < -10) {
            return static_cast<uint16_t>(sign);
        }
        mantissa |= 0x800000u;
        uint32_t shifted = mantissa >> (1 - exponent);
        if ((shifted & 0x00001000u) != 0) {
            shifted += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (shifted >> 13));
    }

    if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }

    if ((mantissa & 0x00001000u) != 0) {
        mantissa += 0x00002000u;
        if ((mantissa & 0x00800000u) != 0) {
            mantissa = 0;
            ++exponent;
            if (exponent >= 31) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
    }

    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) |
                               (mantissa >> 13));
}

// 通过位运算 将 FP16 转为 float
float Fp16ToFloat(uint16_t value) {
    uint32_t sign = static_cast<uint32_t>(value & 0x8000u) << 16;   // 符号位 1
    uint32_t exponent = (value >> 10) & 0x1fu;  // 指数 5
    uint32_t mantissa = value & 0x03ffu;    // 尾数 10
    uint32_t bits = 0;

    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            exponent = 1;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --exponent;
            }
            mantissa &= 0x03ffu;
            uint32_t exp32 = exponent + (127 - 15);
            bits = sign | (exp32 << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        uint32_t exp32 = exponent + (127 - 15);
        bits = sign | (exp32 << 23) | (mantissa << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// 检查 shape 数值的正确性
size_t CheckedNumel(const std::vector<int>& shape, const std::string_view caller) {
    size_t total = 1;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        int dim = shape[axis];
        if (dim <= 0) {
            throw std::runtime_error(std::string(caller) + ": dimension at axis " +
                               std::to_string(axis) +
                               " must be positive, got " + std::to_string(dim));
        }
        size_t dim_size = static_cast<size_t>(dim);
        if (total > std::numeric_limits<size_t>::max() / dim_size) {
            throw std::runtime_error(std::string(caller) +
                               ": shape element count overflow");
        }
        total *= dim_size;
    }
    return total;
}

// 检查 shape 和 data 是否匹配
void CheckedElementMatch(const Tensor& x, const std::string_view caller) {
    size_t element_num = CheckedNumel(x.shape, caller);
    if (element_num != x.data.size()) {
        throw std::runtime_error(
            std::string(caller) + 
            ": Tensor shape element count mismatch f32_data size"
        );
    }
}

// 从 scales[12] 中取出第 j 个 sub-block 的 6-bit scale 和 min
void GetScaleMinK4(int j, const uint8_t* scales, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = scales[j] & 0x3F;
        *m = scales[j + 4] & 0x3F;
    } else {
        *sc = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        *m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

// 模板函数
template <typename BlockType, int kBlockSize>
Tensor LinearQuantizedImpl(const Tensor& x,
                           const std::vector<BlockType>& blocks,
                           const std::vector<int>& weight_shape,
                           float (*dequant_fn)(const BlockType&, int)) {
    if (weight_shape.size() != 2) {
        throw std::runtime_error("(linear_quantized): expected 2D weight shape");
    }                       

    int in_features;
    int rows = 1;
    bool is_one = false;
    if (x.num_dims() == 1) {
        in_features = x.shape[0];
        is_one = true;
    } else if (x.num_dims() == 2) {
        in_features = x.shape[1];
        rows = x.shape[0];
    } else {
        throw std::runtime_error(
            "(linear_quantized): expected x shape [in_features] or [batch, "
            "in_features], got " +
            x.ShapeStringShort());
    }

    CheckedElementMatch(x, "(linear_quantized)");

    int out_features = weight_shape[0];
    if (in_features != weight_shape[1]) {
        throw std::runtime_error(
            "(linear_quantized): dimension mismatch x=" + x.ShapeStringShort() +
            " weight=" +
            QuantizedTensor{QuantType::kF32, weight_shape, {}, {}, {}}.ShapeStringShort());
    }

    // 校验block数量
    int n_pre_row_block_num = (in_features + kBlockSize - 1) / kBlockSize;
    size_t expected_block_num = static_cast<size_t>(out_features * n_pre_row_block_num);
    if (expected_block_num != blocks.size()) {
        throw std::runtime_error(
            "(linear_quantized): block count mismatch: expected " +
            std::to_string(expected_block_num) + ", got " +
            std::to_string(blocks.size()));
    }

    Tensor result(is_one ? std::vector<int>{out_features}
                         : std::vector<int>{rows, out_features});
    
    // 计算
    // 要生成的目标元素个数 rows * out_features
    ParallelFor(rows * out_features, [&](int begin, int end) {
        for (int result_index = begin; result_index < end; ++result_index) {
            // 确定 x 对应行
            int row = result_index / out_features;
            // 获取对应行的元素 (in_features个元素)
            const float* x_row = x.data.data() + static_cast<size_t>(row) * in_features;
            // blocks 可被分为 out_features 组 [0, out_features)
            // 确定 weight 对应 blocks 组别
            int blocks_group_index = result_index % out_features;
            // 确定 blocks 组别 的起始位置
            int blocks_group_base = blocks_group_index * n_pre_row_block_num;
            // 求和值
            float sum = 0.0;
            for (int block_index = 0; block_index < n_pre_row_block_num; ++block_index) {
                // 获取组别内对应的block
                const BlockType& block = blocks[blocks_group_base  + block_index];
                // block 起始位置
                int block_base = block_index * kBlockSize;
                // block 终止位置
                int block_end = std::min(block_base + kBlockSize, in_features);
                // block 内各个元素进行乘积
                for (int k = block_base; k < block_end; ++k) {
                    // 反量化权重
                    float w = dequant_fn(block, k - block_base);
                    sum += w * x_row[k];
                }
            }
            // 填充result对应位置
            result.data[result_index] = sum;
        }
    });

    return result;
}

// 获取Q8_0内指定idx的反量化值
float DequantQ80(const BlockQ80& block, int idx) {
    float scale = Fp16ToFloat(block.d);
    return scale * static_cast<float>(block.qs[idx]);
}

float DequantQ40(const BlockQ40& block, int idx) {
    float scale = Fp16ToFloat(block.d);
    int idx_ac = idx % 16;
    int qi = 0;
    if (idx >= 0 && idx <= 15) {
        qi = static_cast<int>(block.qs[idx_ac] & 0x0F) - 8;
    } else if (idx >= 16 && idx <= 31) {
        qi = static_cast<int>(block.qs[idx_ac] >> 4) - 8;
    }
    return scale * static_cast<float>(qi);
}

// 获取 Q4_K block 内指定 idx 的反量化值
float DequantQ4K(const BlockQ4K& block, int idx) {
    const float d = Fp16ToFloat(block.d);
    const float dmin = Fp16ToFloat(block.dmin);
    const int g = idx / 64;      // 256 个元素分 4 组，每组 64 个
    const int pos = idx % 64;
    const int l = pos % 32;
    const uint8_t byte = block.qs[g * 32 + l];
    int q = 0;
    int sub = 0;
    if (pos < 32) {
        q = static_cast<int>(byte & 0x0F);
        sub = 2 * g;
    } else {
        q = static_cast<int>(byte >> 4);
        sub = 2 * g + 1;
    }
    uint8_t sc = 0, m = 0;
    GetScaleMinK4(sub, block.scales, &sc, &m);
    return d * static_cast<float>(sc) * static_cast<float>(q) -
           dmin * static_cast<float>(m);
}

// 获取 Q6_K block 内指定 idx 的反量化值
float DequantQ6K(const BlockQ6K& block, int idx) {
    const float d = Fp16ToFloat(block.d);
    const int half = idx / 128;        // 256 个元素分 2 组，每组 128 个
    const int local = idx % 128;
    const int l = local % 32;          // 0..31
    const int quarter = local / 32;    // 0..3 对应 q1..q4

    // q1/q3 使用 ql[+0]，q2/q4 使用 ql[+32]；q1/q2 取低 4 位，q3/q4 取高 4 位
    const uint8_t ql_byte = block.ql[half * 64 + ((quarter & 1) ? 32 : 0) + l];
    const uint8_t qh_byte = block.qh[half * 32 + l];
    const int low4 = (quarter < 2) ? static_cast<int>(ql_byte & 0x0F)
                                   : static_cast<int>(ql_byte >> 4);
    const int high2 = static_cast<int>((qh_byte >> (quarter * 2)) & 0x03);
    // 6 bit 原值减去 32 还原为有符号量化值
    const int q = (low4 | (high2 << 4)) - 32;
    // 每 16 个连续元素共用一个 int8 scale
    const float sc = static_cast<float>(block.scales[idx / 16]);
    return d * sc * static_cast<float>(q);
}

}   // namespace

std::vector<BlockQ80> QuantizeToQ80(const Tensor& src) {
    if (src.size() == 0) {
        return {};
    }

    // [out, in]
    // 确定一行的数量
    int row_size = 
        src.num_dims() >= 2 ? src.shape.back() : static_cast<int>(src.size());
    // 确定有几行
    int n_rows =
        src.num_dims() >= 2 ? static_cast<int>(src.size() / row_size) : 1;

    // block 按行切
    // 一行可以容纳几个 block
    int row_blocks = (row_size + kQ80BlockSize - 1) / kQ80BlockSize;
    size_t total_blocks = static_cast<size_t>(n_rows) * row_blocks;

    std::vector<BlockQ80> blocks;
    blocks.reserve(total_blocks);

    // 按行切分
    for (int row = 0; row < n_rows; ++row) {
        int row_offset = row * row_size;
        // 每行切若干 block
        for (int rb = 0; rb < row_blocks; ++rb) {
            int base = row_offset + rb * kQ80BlockSize; // 基准位置
            int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);  // 终止点
            int block_len = k_end - base;

            // 获取该组中的最大绝对值
            float max_abs = 0.0f;
            for (int k = 0; k < block_len; ++k) {
                float abs_val = std::abs(src.data[base + k]);
                if (abs_val > max_abs) {
                    max_abs = abs_val;
                }
            }

            BlockQ80 block;
            std::memset(&block, 0, sizeof(block));
            if (max_abs > 0.0f) {
                float d = max_abs / 127.0f; // 获取缩放因子
                // 防止d超过Fp16上界导致 d=inf
                if (d > kFp16Max) {
                    d = kFp16Max;
                }
                block.d = FloatToFp16(d);   // 缩放因子转为Fp16存储
                // 此处将Fp16反向转为Fp32 是为了对齐反量化操作
                float stored_d = Fp16ToFloat(block.d);
                float id = stored_d == 0.0f ? 0.0f : 1.0f / stored_d;
                // Q8_0 量化的本质 是将 block 内的数映射到 [-127, 127] 的 int8 区间
                for (int i = 0; i < block_len; ++i) {
                    float q = src.data[base + i] * id;
                    if (!std::isfinite(q)) {
                        q = q > 0.0f ? 127.0f : -127.0f;
                    }
                    // 每个数都将对应四舍五入后的一个整数
                    int qi = static_cast<int>(std::round(q));
                    if (qi > 127) {
                        qi = 127;
                    } else if (qi < -127) {
                        qi = -127;
                    }
                    block.qs[i] = static_cast<int8_t>(qi);
                }
            } else {
                block.d = 0;
            }

            // 空位置为0
            for (int i = block_len; i < kQ80BlockSize; ++i) {
                block.qs[i] = 0;
            }
            
            blocks.push_back(block);
        }
    }

    return blocks;
}

Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks,
                         const std::vector<int>& shape) {
    size_t total = CheckedNumel(shape, "(DequantizeFromQ80)");

    // 通过 shape 算出当前 shape 期望的 block 数量
    int row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
    int n_rows = shape.size() >= 2? static_cast<int>(total) / row_size : 1;
    int row_blocks = (row_size + kQ80BlockSize - 1) / kQ80BlockSize;
    size_t expected_blocks = static_cast<size_t>(n_rows) * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error(
        "(DequantizeFromQ80): block count mismatch: expected " +
        std::to_string(expected_blocks) + ", got " +
        std::to_string(blocks.size()));
    }
    
    Tensor dst(shape);
    size_t block_idx = 0;
    // 将各 blocks 内的元素 还原后 填入 dst
    for (int row = 0; row < n_rows; ++row) {
        int row_offset = row * row_size;
        for (int rb = 0; rb < row_blocks; rb++) {
            int base = row_offset + rb * kQ80BlockSize;
            int k_end = std::min(base + kQ80BlockSize, row_offset + row_size);
            const BlockQ80& block = blocks[block_idx++];
            float d = Fp16ToFloat(block.d);
            for (int k = base; k < k_end; ++k) {
                dst.data[k] = d * static_cast<float>(block.qs[k - base]);
            }
        }
    }

    return dst;
}

std::vector<BlockQ40> QuantizeToQ40(const Tensor& src) {
    if (src.size() == 0) {
        return {};
    }

    int row_size = src.num_dims() >= 2 ?
        src.shape.back() : static_cast<int>(src.size());
    int row_num = src.num_dims() >= 2 ?
        static_cast<int>(src.size()) / row_size : 1;
    int row_blocks = (row_size + kQ40BlockSize - 1) / kQ40BlockSize;
    size_t total_blocks = static_cast<size_t>(row_blocks) * row_num;

    std::vector<BlockQ40> blocks;
    blocks.reserve(total_blocks);

    auto quantize_q4 = [](float x, const int idx) -> int {
        if (std::isnan(x)) {
            throw std::runtime_error(
                "(QuantizeToQ40): src.data[" + 
                std::to_string(idx) + 
                "] * id is Nan");
        }
        x = std::clamp(x, -7.0f, 7.0f);
        return static_cast<int>(std::round(x + 8.0f));
    };

    for (int row = 0; row < row_num; ++row) {
        int row_offset = row * row_size;
        for (int row_b = 0; row_b < row_blocks; ++row_b) {
            int base = row_offset + row_b * kQ40BlockSize;
            int k_end = std::min(base + kQ40BlockSize, row_offset + row_size);

            // 获取当前 block 的最大值
            float max_abs = 0.0f;
            for (int k = base; k < k_end; ++k) {
                float tmp = std::abs(src.data[k]);
                if (tmp > max_abs) {
                    max_abs = tmp;
                }
            }

            BlockQ40 block;
            std::memset(&block, 0, sizeof(block));
            if (max_abs > 0) {
                float d = max_abs / 7.0f;
                // 防止d超过Fp16上界导致 d=inf
                if (d > kFp16Max) {
                    d = kFp16Max;
                }
                block.d = FloatToFp16(d);
                float stored_d = Fp16ToFloat(block.d);
                float id = stored_d == 0.0f ? 0.0f : 1.0f / stored_d;

                for (int j = 0; j < kQ40BlockSize / 2; ++j) {
                    float x0 = 0.0f, x1 = 0.0f;
                    int idx0 = base + j;
                    int idx1 = base + j + kQ40BlockSize / 2;
                    if (idx0 < k_end) {
                        x0 = src.data[idx0] * id;
                    }
                    if (idx1 < k_end) {
                        x1 = src.data[idx1] * id;
                    }

                    int qi0 = quantize_q4(x0, idx0);
                    int qi1 = quantize_q4(x1, idx1);
            
                    block.qs[j] = static_cast<uint8_t>(qi0 | (qi1 << 4));
                }
            } else {
                block.d = 0;
            }

            blocks.push_back(block);
        }
    }
    return blocks;
}

Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks,
                         const std::vector<int>& shape) {
    size_t total = CheckedNumel(shape, "(DequantizeFromQ40)");

    int row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
    int row_num = shape.size() >= 2 ? static_cast<int>(total) / row_size : 1;
    int row_blocks = (row_size + kQ40BlockSize - 1) / kQ40BlockSize;
    size_t expected_blocks = static_cast<size_t>(row_num) * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error(
            "(DequantizeFromQ40): block count mismatch: expected " +
            std::to_string(expected_blocks) + ", got " +
            std::to_string(blocks.size()));
    }

    Tensor dst(shape);
    for (int row = 0; row < row_num; ++row) {
        int row_offset = row * row_size;
        for (int row_b = 0; row_b < row_blocks; ++row_b) {
            int base = row_offset + row_b * kQ40BlockSize;
            int k_end = std::min(base + kQ40BlockSize, row_offset + row_size);
            if (static_cast<size_t>(row * row_blocks + row_b) > blocks.size()) {
                throw std::runtime_error(
                    "(DequantizeFromQ40): out of blocks range");
            }
            const BlockQ40& block = blocks[row * row_blocks + row_b];
            float d = Fp16ToFloat(block.d);
            for (int j = 0; j < kQ40BlockSize / 2; ++j) {
                int idx0 = base + j;
                int idx1 = base + j + kQ40BlockSize / 2;
                // 从高低4位中取出元素
                int q0 = static_cast<int>(block.qs[j] & 0x0F) - 8;
                int q1 = static_cast<int>(block.qs[j] >> 4) - 8;
                if (idx0 < k_end) {
                    dst.data[idx0] = d * static_cast<float>(q0);
                }
                if (idx1 < k_end) {
                    dst.data[idx1] = d * static_cast<float>(q1);
                }
            }
        }
    }

    return dst;
}

Tensor DequantizeFromQ4K(const std::vector<BlockQ4K>& blocks,
                         const std::vector<int>& shape) {
    size_t total = CheckedNumel(shape, "(DequantizeFromQ4K)");
    
    int row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
    int row_num = shape.size() >= 2 ? static_cast<int>(total) / row_size : 1;
    // Q4_K 一个 block 固定 256 个元素，行长度必须是 256 的倍数
    if (row_size % kQ4KBlockSize != 0) {
        throw std::runtime_error(
            "(DequantizeFromQ4K): row size must be a multiple of " +
            std::to_string(kQ4KBlockSize) + ", got " + std::to_string(row_size));
    }
    int row_blocks = row_size / kQ4KBlockSize;
    size_t expected_blocks = static_cast<size_t>(row_num) * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error(
            "(DequantizeFromQ4K): block count mismatch: expected " +
            std::to_string(expected_blocks) + ", got " +
            std::to_string(blocks.size()));
    }

    Tensor dst(shape);
    for (int row = 0; row < row_num; ++row) {
        int row_offset = row * row_size;
        for (int row_b = 0; row_b < row_blocks; ++row_b) {
            const BlockQ4K& block = blocks[row * row_blocks + row_b];
            int base = row_offset + row_b * kQ4KBlockSize;

            const float d = Fp16ToFloat(block.d);
            const float dmin = Fp16ToFloat(block.dmin);
            const uint8_t* qs = block.qs;

            // 256个元素分 4 组，每组对应 2 个 sub_block
            for (int g = 0; g < kQ4KBlockSize / 64; ++g) {
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                GetScaleMinK4(2 * g, block.scales, &sc1, &m1);
                GetScaleMinK4(2 * g + 1, block.scales, &sc2, &m2);

                const float d1 = d * static_cast<float>(sc1);
                const float min1 = dmin * static_cast<float>(m1);
                const float d2 = d * static_cast<float>(sc2);
                const float min2 = dmin * static_cast<float>(m2);

                int group_base = base + g * 64;
                for (int l = 0; l < 32; ++l) {
                    // 低 4 位
                    int q0 = static_cast<int>(qs[l] & 0x0F);
                    dst.data[group_base + l] = d1 * static_cast<float>(q0) - min1;
                    // 高 4 位
                    int q1 = static_cast<int>(qs[l] >> 4);
                    dst.data[group_base + l + 32] = d2 * static_cast<float>(q1) - min2;
                }
                qs += 32;
            }
        }
    }

    return dst;
}

Tensor DequantizeFromQ6K(const std::vector<BlockQ6K>& blocks,
                         const std::vector<int>& shape) {
    size_t total = CheckedNumel(shape, "(DequantizeFromQ6K)");

    int row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
    int row_num = shape.size() >= 2 ? static_cast<int>(total) / row_size : 1;
    // Q6_K 一个 block 固定 256 个元素，行长度必须是 256 的倍数
    if (row_size % kQ6KBlockSize != 0) {
        throw std::runtime_error(
            "(DequantizeFromQ6K): row size must be a multiple of " +
            std::to_string(kQ6KBlockSize) + ", got " + std::to_string(row_size));
    }
    int row_blocks = row_size / kQ6KBlockSize;
    size_t expected_blocks = static_cast<size_t>(row_num) * row_blocks;

    if (blocks.size() != expected_blocks) {
        throw std::runtime_error(
            "(DequantizeFromQ6K): block count mismatch: expected " +
            std::to_string(expected_blocks) + ", got " +
            std::to_string(blocks.size()));
    }

    Tensor dst(shape);
    for (int row = 0; row < row_num; ++row) {
        int row_offset = row * row_size;
        for (int row_b = 0; row_b < row_blocks; ++row_b) {
            const BlockQ6K& block = blocks[row * row_blocks + row_b];
            int base = row_offset + row_b * kQ6KBlockSize;
            for (int i = 0; i < kQ6KBlockSize; ++i) {
                dst.data[base + i] = DequantQ6K(block, i);
            }
        }
    }

    return dst;
}

Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<int>& weight_shape) {
    return LinearQuantizedImpl<BlockQ80, kQ80BlockSize>(x, weight, weight_shape,
                                                        DequantQ80);
}

Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<int>& weight_shape) {
    return LinearQuantizedImpl<BlockQ40, kQ40BlockSize>(x, weight, weight_shape,
                                                        DequantQ40);
}

Tensor LinearQ4K(const Tensor& x, const std::vector<BlockQ4K>& weight,
                 const std::vector<int>& weight_shape) {
    return LinearQuantizedImpl<BlockQ4K, kQ4KBlockSize>(x, weight, weight_shape,
                                                        DequantQ4K);
}

Tensor LinearQ6K(const Tensor& x, const std::vector<BlockQ6K>& weight,
                 const std::vector<int>& weight_shape) {
    return LinearQuantizedImpl<BlockQ6K, kQ6KBlockSize>(x, weight, weight_shape,
                                                        DequantQ6K);
}

Tensor MatmulQ80(const std::vector<BlockQ80>& weight, 
                 const Tensor& input,
                 const std::vector<int>& weight_shape) {
    auto weight_f32 = DequantizeFromQ80(weight, weight_shape);
    return Matmul(weight_f32, input);
    
}

float CompareMatmulError(const Tensor& weight, const Tensor& input) {
    Tensor result_f32 = Matmul(weight, input);
    auto weight_q80 = QuantizeToQ80(weight);
    Tensor result_q80 = MatmulQ80(weight_q80, input, weight.shape);

    if (result_f32.shape != result_q80.shape) {
        throw std::runtime_error("(CompareMatmulError): shape mismatch");
    }

    float max_err = 0.0f;
    for (size_t i = 0; i < result_f32.size(); ++i) {
        float err = std::abs(result_f32.data[i] - result_q80.data[i]);
        if (err > max_err) {
            max_err = err;
        }
    }

    return max_err;
}

}   // mini_llama