#include "mini_llama/gguf/gguf_loader.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <set>

#include "mini_llama/gguf/gguf.h"
#include "mini_llama/quant/quantized_tensor.h"
#include "mini_llama/quant/quant.h"

namespace mini_llama {

namespace {

constexpr uint64_t kQuantBlockSize_Q80 = kQ80BlockSize;
constexpr uint64_t kQuantBlockBytes_Q80 = sizeof(BlockQ80);

constexpr uint64_t kQuantBlockSize_Q40 = kQ40BlockSize;
constexpr uint64_t kQuantBlockBytes_Q40 = sizeof(BlockQ40);

constexpr uint64_t kQuantBlockSize_Q4K = kQ4KBlockSize;
constexpr uint64_t kQuantBlockBytes_Q4K = sizeof(BlockQ4K);

constexpr uint64_t kQuantBlockSize_Q6K = kQ6KBlockSize;
constexpr uint64_t kQuantBlockBytes_Q6K = sizeof(BlockQ6K);

/**
 * 支持的模型架构。
 * 表里没有的架构直接拒绝，不做静默降级（否则 RoPE 用错也不报错）。
 * forward_supported == false 表示"架构已知但 forward 还没实现对应的 RoPE"，
 * 此时只报明确的未支持错误，避免加载成功却算出垃圾输出。
 */
struct ArchSpec {
    const char* name;
    RopeType rope_type;
    bool forward_supported;
};

constexpr ArchSpec kSupportedArchs[] = {
    {"qwen2", RopeType::kNeoX, true},
    // Llama 用 kNormal（交错配对），forward 支持后把 false 改成 true 即可开放
    {"llama", RopeType::kNormal, false},
};

/**
 * metadata类型枚举转名称 仅用于错误信息
 */
const char* MetadataTypeName(GgufMetadataValueType type) {
    return GgufReader::GgufMetadataValueTypeName(static_cast<uint32_t>(type));
}

/**
 * 整型标量统一取成 int64_t：u8/i8/u16/i16/u32/i32/u64/i64 都接受。
 * 非整型返回 false；error 内同时给出实际类型和期望类型。
 */
bool TryReadInt(const GgufMetadataKV& kv, int64_t& out, std::string& error) {
    switch (kv.value.value_type) {
        case GgufMetadataValueType::kgguf_uint8:
        case GgufMetadataValueType::kgguf_uint16:
        case GgufMetadataValueType::kgguf_uint32:
            out = static_cast<int64_t>(kv.value.u64);
            return true;
        case GgufMetadataValueType::kgguf_uint64:
            // 先判上限，否则超过 INT64_MAX 的 u64 转下来会变成负数
            if (kv.value.u64 >
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                error = "(BuildConfig) metadata value overflow: " + kv.key;
                return false;
            }
            out = static_cast<int64_t>(kv.value.u64);
            return true;
        case GgufMetadataValueType::kgguf_int8:
        case GgufMetadataValueType::kgguf_int16:
        case GgufMetadataValueType::kgguf_int32:
        case GgufMetadataValueType::kgguf_int64:
            out = kv.value.i64;
            return true;
        default:
            error = "(BuildConfig) metadata type mismatch: " + kv.key +
                    " expected integer, got " + MetadataTypeName(kv.value.value_type);
            return false;
    }
}

/**
 * 浮点标量统一取成 double：f32/f64 都接受。
 * 非浮点返回 false，error 内同时给出实际类型和期望类型。
 */
bool TryReadFloat(const GgufMetadataKV& kv, double& out, std::string& error) {
    switch (kv.value.value_type) {
        case GgufMetadataValueType::kgguf_float32:
        case GgufMetadataValueType::kgguf_float64:
            out = kv.value.f64;
            return true;
        default:
            error = "(BuildConfig) metadata type mismatch: " + kv.key +
                    " expected float, got " + MetadataTypeName(kv.value.value_type);
            return false;
    }
}

/**
 * 字符串标量保持严格：只接受 string 类型。
 */
bool TryReadString(const GgufMetadataKV& kv, std::string& out,
                   std::string& error) {
    if (kv.value.value_type != GgufMetadataValueType::kgguf_string) {
        error = "(BuildConfig) metadata type mismatch: " + kv.key +
                " expected string, got " + MetadataTypeName(kv.value.value_type);
        return false;
    }
    out = kv.value.string;
    return true;
}

/**
 * 取指定key的整型值 缺失或类型不符时抛异常
 */
int64_t RequireInt(const GgufReader& reader, const std::string& key) {
    const GgufMetadataKV* kv = reader.GetMetadataByKey(key);
    if (kv == nullptr) {
        throw std::runtime_error("(BuildConfig) missing metadata: " + key);
    }
    int64_t value = 0;
    std::string error;
    if (!TryReadInt(*kv, value, error)) {
        throw std::runtime_error(error);
    }
    return value;
}

/**
 * 取指定key的正整型值 并检查范围(0, INT_MAX]
 */
int RequirePositiveInt(const GgufReader& reader, const std::string& key) {
    const int64_t value = RequireInt(reader, key);
    if (value <= 0 ||
        value > static_cast<int64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("(BuildConfig) " + key +
                                 " out of range: " + std::to_string(value));
    }
    return static_cast<int>(value);
}

/**
 * 取指定key的正浮点值 并检查有限性
 */
double RequirePositiveFloat(const GgufReader& reader, const std::string& key) {
    const GgufMetadataKV* kv = reader.GetMetadataByKey(key);
    if (kv == nullptr) {
        throw std::runtime_error("(BuildConfig) missing metadata: " + key);
    }
    double value = 0.0;
    std::string error;
    if (!TryReadFloat(*kv, value, error)) {
        throw std::runtime_error(error);
    }
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::runtime_error("(BuildConfig) " + key +
                                 " must be positive and finite");
    }
    return value;
}

/**
 * 取指定key的字符串值
 */
std::string RequireString(const GgufReader& reader, const std::string& key) {
    const GgufMetadataKV* kv = reader.GetMetadataByKey(key);
    if (kv == nullptr) {
        throw std::runtime_error("(BuildConfig) missing metadata: " + key);
    }
    std::string value;
    std::string error;
    if (!TryReadString(*kv, value, error)) {
        throw std::runtime_error(error);
    }
    return value;
}

/**
 * 取指定key的字符串数组长度（用于 tokenizer.ggml.tokens -> vocab_size）
 */
int RequireStringArraySize(const GgufReader& reader, const std::string& key) {
    const GgufMetadataKV* kv = reader.GetMetadataByKey(key);
    if (kv == nullptr) {
        throw std::runtime_error("(BuildConfig) missing metadata: " + key);
    }
    if (kv->value.value_type != GgufMetadataValueType::kgguf_array) {
        throw std::runtime_error("(BuildConfig) metadata type mismatch: " + key +
                                 " expected array, got " +
                                 MetadataTypeName(kv->value.value_type));
    }
    const uint64_t count = kv->value.array.size();
    if (count == 0) {
        throw std::runtime_error("(BuildConfig) empty array: " + key);
    }
    if (count > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error("(BuildConfig) array too large: " + key);
    }
    if (kv->value.array.front().value_type !=
        GgufMetadataValueType::kgguf_string) {
        throw std::runtime_error("(BuildConfig) metadata type mismatch: " + key +
                                 " expected array of string, got array of " +
                                 MetadataTypeName(
                                     kv->value.array.front().value_type));
    }
    return static_cast<int>(count);
}

/**
 * 从架构表里查规格 查不到或未开放时抛异常
 */
const ArchSpec& FindArchSpec(const std::string& architecture) {
    for (const ArchSpec& spec : kSupportedArchs) {
        if (architecture != spec.name) {
            continue;
        }
        if (!spec.forward_supported) {
            // 架构认识，但 forward 还没实现对应的 RoPE：
            // 此时放行只会得到"加载成功但输出乱码"，所以直接拒绝
            throw std::runtime_error("(BuildConfig) architecture '" +
                                     architecture +
                                     "' is known but not supported yet: "
                                     "forward needs a matching RoPE implementation");
        }
        return spec;
    }
    throw std::runtime_error("(BuildConfig) unsupported architecture: " +
                             architecture);
}

/**
 * 通过 reader 获取映射的 modelconfig 信息
 */
ModelConfig BuildConfig(const GgufReader& reader) {
    ModelConfig config;

    // 架构先校验：否则非目标架构的模型会在找 <arch>.* 时报"缺 key"，误导排查方向
    const std::string architecture = RequireString(reader, "general.architecture");
    const ArchSpec& spec = FindArchSpec(architecture);
    config.rope_type = spec.rope_type;

    // 各架构的 metadata key 前缀就是架构名（qwen2.xxx / llama.xxx）
    const auto key = [&architecture](const char* suffix) {
        return architecture + "." + suffix;
    };

    config.dim = RequirePositiveInt(reader, key("embedding_length"));
    config.hidden_dim = RequirePositiveInt(reader, key("feed_forward_length"));
    config.n_layers = RequirePositiveInt(reader, key("block_count"));
    config.n_heads = RequirePositiveInt(reader, key("attention.head_count"));
    config.n_kv_heads =
        RequirePositiveInt(reader, key("attention.head_count_kv"));

    // 加载时便对必要的数学前提条件进行检查
    if (config.dim % config.n_heads != 0) {
        throw std::runtime_error("(BuildConfig) dim must be divisible by n_heads");
    }
    if (config.n_heads % config.n_kv_heads != 0) {
        throw std::runtime_error(
            "(BuildConfig) n_heads must be divisible by n_kv_heads");
    }

    // head_dim：有 attention.key_length 就用它，但必须和 dim/n_heads 一致
    const int derived_head_dim = config.dim / config.n_heads;
    const GgufMetadataKV* key_length_kv =
        reader.GetMetadataByKey(key("attention.key_length"));
    if (key_length_kv != nullptr) {
        int64_t key_length = 0;
        std::string error;
        if (!TryReadInt(*key_length_kv, key_length, error)) {
            throw std::runtime_error(error);
        }
        if (key_length != derived_head_dim) {
            throw std::runtime_error(
                "(BuildConfig) key_length mismatch: key_length=" +
                std::to_string(key_length) +
                ", dim/n_heads=" + std::to_string(derived_head_dim));
        }
        config.head_dim = static_cast<int>(key_length);
    } else {
        config.head_dim = derived_head_dim;
    }

    config.rope_theta =
        static_cast<float>(RequirePositiveFloat(reader, key("rope.freq_base")));
    config.rms_norm_eps = static_cast<float>(
        RequirePositiveFloat(reader, key("attention.layer_norm_rms_epsilon")));

    // max_seq_len -> context_length
    const std::string context_key = key("context_length");
    const int64_t context_length = RequireInt(reader, context_key);
    if (context_length <= 0) {
        throw std::runtime_error("(BuildConfig) " + context_key +
                                 " out of range: " + std::to_string(context_length));
    }
    config.max_seq_len = context_length;

    // vocab_size -> tokenizer.ggml.tokens 的数组长度
    config.vocab_size = RequireStringArraySize(reader, "tokenizer.ggml.tokens");

    return config;
}

// ---------------------------------------------------------------------------
// 权重加载
// ---------------------------------------------------------------------------

/**
 * 按 ggml 类型返回元素字节数；不支持的类型直接抛
 */
size_t ElementBytes(GgufGgmlType type) {
    switch (type) {
        case GgufGgmlType::kggml_F32: return sizeof(float);
        case GgufGgmlType::kggml_F16: return sizeof(uint16_t);
        default:
            throw std::runtime_error(
                "(BuildWeight) unsupported tensor type: " +
                std::string(GgufReader::GgmlTypeName(static_cast<uint32_t>(type))));
    }
}

/**
 * IEEE 754 half(16bit) -> float(32bit)
 * 覆盖：正规数、次正规数、±0、±inf、NaN
 */
float HalfToFloat(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;                                    // ±0
        } else {
            // 次正规数：左移到隐式 1 落在 bit10，再折算指数
            uint32_t e = 0;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                ++e;
            }
            m &= 0x03FFu;
            const uint32_t exp32 = 113u - e;                // 127 - 14 - e
            bits = sign | (exp32 << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);           // ±inf / NaN
    } else {
        const uint32_t exp32 = exp - 15u + 127u;
        bits = sign | (exp32 << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/**
 * 期望加载的 tensor。
 * shape 用项目内约定 [out, in]；required=false 表示允许缺失（bias、untied 的 output.weight）
 */
struct ExpectedTensor {
    std::string name;
    std::vector<int> shape;
    bool required = true;
};

/**
 * 整个模型只有这一处知道"每个 tensor 应该多大"。
 * 加新架构时只需改这里（tensor 命名在 llama/qwen2 之间是一致的）
 */
std::vector<ExpectedTensor> ExpectedTensors(const ModelConfig& config) {
    const int q_dim = config.n_heads * config.head_dim;
    const int kv_dim = config.n_kv_heads * config.head_dim;

    std::vector<ExpectedTensor> list;
    list.push_back({"token_embd.weight", {config.vocab_size, config.dim}, true});
    list.push_back({"output_norm.weight", {config.dim}, true});
    // tied 模型没有 output.weight，untied 模型才有
    list.push_back({"output.weight", {config.vocab_size, config.dim}, false});

    for (int layer = 0; layer < config.n_layers; ++layer) {
        const std::string p = "blk." + std::to_string(layer) + ".";
        list.push_back({p + "attn_norm.weight", {config.dim}, true});
        list.push_back({p + "attn_q.weight", {q_dim, config.dim}, true});
        list.push_back({p + "attn_k.weight", {kv_dim, config.dim}, true});
        list.push_back({p + "attn_v.weight", {kv_dim, config.dim}, true});
        list.push_back({p + "attn_q.bias", {q_dim}, false});
        list.push_back({p + "attn_k.bias", {kv_dim}, false});
        list.push_back({p + "attn_v.bias", {kv_dim}, false});
        list.push_back({p + "attn_output.weight", {config.dim, q_dim}, true});
        list.push_back({p + "ffn_norm.weight", {config.dim}, true});
        list.push_back({p + "ffn_gate.weight", {config.hidden_dim, config.dim}, true});
        list.push_back({p + "ffn_up.weight", {config.hidden_dim, config.dim}, true});
        list.push_back({p + "ffn_down.weight", {config.dim, config.hidden_dim}, true});
    }
    return list;
}

/**
 * GGUF 的 dims 是 [in, out]（ne[0] 在前），项目内是 [out, in]，反序即可
 */
std::vector<int> ReverseShape(const GgufTensorInfo& info,
                              const std::string& name) {
    std::vector<int> shape;
    shape.reserve(info.dims.size());
    for (auto it = info.dims.rbegin(); it != info.dims.rend(); ++it) {
        if (*it > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("(BuildWeight) " + name +
                                     ": dimension exceeds INT_MAX");
        }
        shape.push_back(static_cast<int>(*it));
    }
    return shape;
}

/**
 * 检查 shape（反序后逐维）
 */
void CheckTensorDims(const GgufTensorInfo& info,
                     const std::vector<int>& expected_shape,
                     const std::string& name) {
    const std::vector<int> actual = ReverseShape(info, name);
    if (actual != expected_shape) {
        std::string expected_text = "[";
        for (size_t i = 0; i < expected_shape.size(); ++i) {
            expected_text += (i == 0 ? "" : ", ") + std::to_string(expected_shape[i]);
        }
        expected_text += "]";
        std::string actual_text = "[";
        for (size_t i = 0; i < actual.size(); ++i) {
            actual_text += (i == 0 ? "" : ", ") + std::to_string(actual[i]);
        }
        actual_text += "]";
        throw std::runtime_error("(BuildWeight) " + name + ": shape mismatch, file=" +
                                 actual_text + ", expected=" + expected_text);
    }
}

/**
 * 读字节前集中校验：tensor 是否齐全、shape 是否和 config 推导一致。
 * 只访问 TensorInfo，不读一个字节的权重，290 个 tensor 毫秒级完成。
 */
void PrecheckTensors(const GgufReader& reader, const ModelConfig& config) {
    for (const ExpectedTensor& expected : ExpectedTensors(config)) {
        const GgufTensorInfo* info = reader.GetTensorInfo(expected.name);
        if (info == nullptr) {
            if (expected.required) {
                throw std::runtime_error("(BuildWeight) missing required tensor: " +
                                         expected.name);
            }
            continue;
        }
        CheckTensorDims(*info, expected.shape, expected.name);
    }
}

/**
 * 通用加载：shape 从文件推导（反序），类型决定转换方式。
 */
QuantizedTensor LoadTensor(GgufReader& reader, const std::string& name) {
    const GgufTensorInfo* info = reader.GetTensorInfo(name);
    if (info == nullptr) {
        throw std::runtime_error("(BuildWeight) missing tensor: " + name);
    }
    const std::vector<int> shape = ReverseShape(*info, name);

    uint64_t numel = 1;
    for (int dim : shape) {
        numel *= static_cast<uint64_t>(dim);
    }

    // 读取Tensor对应的字节
    std::vector<uint8_t> raw;
    std::string error;
    if (!reader.ReadTensorData(name, raw, error)) {
        throw std::runtime_error("(BuildWeight) read " + name + " failed: " + error);
    }
    // 校验读取的字节和理论字节数是否一致
    bool mismatch = false;
    uint64_t expected = 0;
    if (info->ggml_type == GgufGgmlType::kggml_F16 || 
        info->ggml_type == GgufGgmlType::kggml_F32) {
        const size_t elem = ElementBytes(info->ggml_type);
        expected = numel * elem;
        if (raw.size() != expected) {
            mismatch = true;
        }
    } else if (info->ggml_type == GgufGgmlType::kggml_Q8_0) {
        if (numel % kQuantBlockSize_Q80 != 0) {
            throw std::runtime_error("(BuildWeight) " + name + 
                ": The number of elements cannot be divided by Q8-0 block");
        }
        uint64_t block_number = numel / kQuantBlockSize_Q80;
        if (block_number > std::numeric_limits<uint64_t>::max() / kQuantBlockBytes_Q80) {
            throw std::runtime_error("(BuildWeight) " + name +
                        ": Q8_0 block byte_size overflow");
        }
        expected = block_number * kQuantBlockBytes_Q80;
        if (raw.size() != expected) {
            mismatch = true;
        }
    } else if (info->ggml_type == GgufGgmlType::kggml_Q4_0) {
        if (numel % kQuantBlockSize_Q40 != 0) {
            throw std::runtime_error("(BuildWeight) " + name + 
                ": The number of elements cannot be divided by Q4-0 block");
        }
        uint64_t block_number = numel / kQuantBlockSize_Q40;
        if (block_number > std::numeric_limits<uint64_t>::max() / kQuantBlockBytes_Q40) {
            throw std::runtime_error("(BuildWeight) " + name +
                        ": Q4_0 block byte_size overflow");
        }
        expected = block_number * kQuantBlockBytes_Q40;
        if (raw.size() != expected) {
            mismatch = true;
        }
    } else if (info->ggml_type == GgufGgmlType::kggml_Q4_K) {
        if (numel % kQuantBlockSize_Q4K != 0) {
            throw std::runtime_error("(BuildWeight) " + name + 
                ": The number of elements cannot be divided by Q4-K block");
        }
        if (shape.back() % kQuantBlockSize_Q4K != 0) {
            throw std::runtime_error("(BuildWeight) " + name + 
                ": row size cannot be divided by Q4-K block");            
        }
        uint64_t block_number = numel / kQuantBlockSize_Q4K;
        if (block_number > std::numeric_limits<uint64_t>::max() / kQuantBlockBytes_Q4K) {
            throw std::runtime_error("(BuildWeight) " + name +
                        ": Q4_K block byte_size overflow");
        }
        expected = block_number * kQuantBlockBytes_Q4K;
        if (raw.size() != expected) {
            mismatch = true;
        }
    } else if (info->ggml_type == GgufGgmlType::kggml_Q6_K) {
        if (numel % kQuantBlockSize_Q6K != 0) {
            throw std::runtime_error("(BuildWeight) " + name +
                ": The number of elements cannot be divided by Q6-K block");
        }
        if (shape.back() % kQuantBlockSize_Q6K != 0) {
            throw std::runtime_error("(BuildWeight) " + name +
                ": row size cannot be divided by Q6-K block");
        }
        uint64_t block_number = numel / kQuantBlockSize_Q6K;
        if (block_number > std::numeric_limits<uint64_t>::max() / kQuantBlockBytes_Q6K) {
            throw std::runtime_error("(BuildWeight) " + name +
                        ": Q6_K block byte_size overflow");
        }
        expected = block_number * kQuantBlockBytes_Q6K;
        if (raw.size() != expected) {
            mismatch = true;
        }
    }
    if (mismatch) {
        throw std::runtime_error("(BuildWeight) " + name + ": byte count mismatch, got=" +
                                    std::to_string(raw.size()) + ", expected=" +
                                    std::to_string(expected));
    }

    QuantizedTensor quant_tensor;
    if (info->ggml_type == GgufGgmlType::kggml_F32) {
        quant_tensor.type = QuantType::kF32;
        quant_tensor.shape = shape;
        quant_tensor.f32_data.resize(static_cast<size_t>(numel));
        std::memcpy(quant_tensor.f32_data.data(), raw.data(), raw.size());
    } else if (info->ggml_type == GgufGgmlType::kggml_F16) {
        Tensor tensor(shape, 0.0f);
        // F16：逐字节拼出 uint16，避免 reinterpret_cast 的对齐/别名问题
        for (size_t i = 0; i < numel; ++i) {
            const uint16_t h = static_cast<uint16_t>(
                static_cast<uint16_t>(raw[2 * i]) |
                (static_cast<uint16_t>(raw[2 * i + 1]) << 8));
            tensor.data[i] = HalfToFloat(h);
        }
        quant_tensor = ToQuantizedTensor(tensor);
    } else if (info->ggml_type == GgufGgmlType::kggml_Q8_0) {
        // Q8_0：前2字节为缩放因子 后续32字节为量化的具体内容
        quant_tensor.type = QuantType::kQ80;
        quant_tensor.shape = shape;
        // block数量无法被整除的情况在上方被排除掉了
        size_t block_number = numel / kQuantBlockSize_Q80;
        quant_tensor.q8_0_data.resize(block_number);
        std::memcpy(quant_tensor.q8_0_data.data(), raw.data(), raw.size());
    } else if (info->ggml_type == GgufGgmlType::kggml_Q4_0) {
        quant_tensor.type = QuantType::kQ40;
        quant_tensor.shape = shape;
        size_t block_number = numel / kQuantBlockSize_Q40;
        quant_tensor.q4_0_data.resize(block_number);
        std::memcpy(quant_tensor.q4_0_data.data(), raw.data(), raw.size());
    } else if (info->ggml_type == GgufGgmlType::kggml_Q4_K) {
        quant_tensor.type = QuantType::kQ4K;
        quant_tensor.shape = shape;
        size_t block_number = numel / kQuantBlockSize_Q4K;
        quant_tensor.q4_k_data.resize(block_number);
        std::memcpy(quant_tensor.q4_k_data.data(), raw.data(), raw.size());
    } else if (info->ggml_type == GgufGgmlType::kggml_Q6_K) {
        quant_tensor.type = QuantType::kQ6K;
        quant_tensor.shape = shape;
        size_t block_number = numel / kQuantBlockSize_Q6K;
        quant_tensor.q6_k_data.resize(block_number);
        std::memcpy(quant_tensor.q6_k_data.data(), raw.data(), raw.size());
    }
    return quant_tensor;
}

/**
 * 加载后的结构性校验：规模、空 tensor、embedding 与词表一致性。
 * 逐 tensor 的 shape 已由 PrecheckTensors 保证，这里不重复。
 */
void ValidateLoadedModel(const MiniLlamaModel& model) {
    const ModelConfig& c = model.config;

    if (model.layers.size() != static_cast<size_t>(c.n_layers)) {
        throw std::runtime_error("(BuildWeight) layer count mismatch: expected " +
                                 std::to_string(c.n_layers) + ", got " +
                                 std::to_string(model.layers.size()));
    }
    if (model.token_embedding.data.empty() ||
        model.token_embedding.shape.size() != 2 ||
        model.token_embedding.shape[0] != c.vocab_size ||
        model.token_embedding.shape[1] != c.dim) {
        throw std::runtime_error("(BuildWeight) token_embedding is inconsistent "
                                 "with config");
    }
    if (model.final_norm.data.size() != static_cast<size_t>(c.dim)) {
        throw std::runtime_error("(BuildWeight) final_norm is inconsistent with config");
    }

    bool lm_head_inconsisitent = false;
    if (model.lm_head.type == QuantType::kF32) {
        if (model.lm_head.f32_data.size() != model.token_embedding.data.size()) {
            lm_head_inconsisitent = true;
        }
    } else if (model.lm_head.type == QuantType::kQ80 ||
               model.lm_head.type == QuantType::kQ40 ||
               model.lm_head.type == QuantType::kQ4K ||
               model.lm_head.type == QuantType::kQ6K) {
        size_t numel = 1;
        for (int dim : model.lm_head.shape) {
            numel *= static_cast<size_t>(dim);
        }
        if (numel != model.token_embedding.data.size()) {
            lm_head_inconsisitent = true;
        }
    }
    if (lm_head_inconsisitent) {
        throw std::runtime_error("(BuildWeight) lm_head is inconsistent with "
                                 "token_embedding");
    }
}

}   // namespace

MiniLlamaModel LoadGgufModel(const std::string& gguf_path) {
    MiniLlamaModel model;
    std::string error;
    GgufReader reader;
    if (!reader.Open(gguf_path, error)) {
        model.load_error = "GGUF parse error: " + error;
        return model;
    }
    return LoadGgufModel(reader);
}

MiniLlamaModel LoadGgufModel(GgufReader& reader) {
    MiniLlamaModel model;

    if (!reader.Loaded()) {
        model.load_error = "reader not loaded";
        return model;
    }

    try {
        model.config = BuildConfig(reader);
    } catch (const std::exception& e) {
        model.load_error = std::string("Failed to build config: ") + e.what();
        return model;
    }

    const ModelConfig& c = model.config;
    std::cout << "config: vocab=" << c.vocab_size << " dim=" << c.dim
              << " hidden=" << c.hidden_dim << " layers=" << c.n_layers
              << " heads=" << c.n_heads << " kv=" << c.n_kv_heads
              << " head_dim=" << c.head_dim << " max_seq=" << c.max_seq_len
              << " theta=" << c.rope_theta << " eps=" << c.rms_norm_eps
              << " rope=" << static_cast<int>(c.rope_type) << "\n";

    const auto begin = std::chrono::steady_clock::now();
    try {
        // 1. 读字节前集中校验：齐全性 + shape
        PrecheckTensors(reader, c);

        // 2. 通用加载

        // 加载时记录被消费的 tensor 名
        std::set<std::string> loaded;
        auto load = [&](const std::string& name) -> QuantizedTensor {
            loaded.insert(name);
            return LoadTensor(reader, name);
        };

        auto load_f32 = [&](const std::string& name) -> Tensor {
            QuantizedTensor qt = load(name);
            switch (qt.type) {
                case QuantType::kQ80:
                    return DequantizeFromQ80(qt.q8_0_data, qt.shape);
                case QuantType::kQ40:
                    return DequantizeFromQ40(qt.q4_0_data, qt.shape);
                case QuantType::kQ4K:
                    return DequantizeFromQ4K(qt.q4_k_data, qt.shape);
                case QuantType::kQ6K:
                    return DequantizeFromQ6K(qt.q6_k_data, qt.shape);
                case QuantType::kF32:
                default:
                    return ToTensor(qt);
            }
        };

        model.token_embedding = load_f32("token_embd.weight");
        model.final_norm = load_f32("output_norm.weight");

        model.layers.resize(static_cast<size_t>(c.n_layers));
        for (int layer = 0; layer < c.n_layers; ++layer) {
            LayerWeights& lw = model.layers[static_cast<size_t>(layer)];
            const std::string p = "blk." + std::to_string(layer) + ".";
            lw.attention_norm = load_f32(p + "attn_norm.weight");
            lw.wq = load(p + "attn_q.weight");
            lw.wk = load(p + "attn_k.weight");
            lw.wv = load(p + "attn_v.weight");
            lw.wo = load(p + "attn_output.weight");
            lw.ffn_norm = load_f32(p + "ffn_norm.weight");
            lw.w_gate = load(p + "ffn_gate.weight");
            lw.w_up = load(p + "ffn_up.weight");
            lw.w_down = load(p + "ffn_down.weight");
            // bias 可选：Llama 架构没有
            if (reader.GetTensorInfo(p + "attn_q.bias") != nullptr) {
                lw.bq = load_f32(p + "attn_q.bias");
            }
            if (reader.GetTensorInfo(p + "attn_k.bias") != nullptr) {
                lw.bk = load_f32(p + "attn_k.bias");
            }
            if (reader.GetTensorInfo(p + "attn_v.bias") != nullptr) {
                lw.bv = load_f32(p + "attn_v.bias");
            }
        }

        // 3. lm_head：untied 读 output.weight；tied 复用 token_embedding
        if (reader.GetTensorInfo("output.weight") != nullptr) {
            model.lm_head = load("output.weight");
        } else {
            // TODO(T3): tied 模型目前做拷贝（多占 544MB），
            // 后续改成共享存储或 MiniLlamaModel::tied_lm_head 标记，forward 里回退
            model.lm_head = ToQuantizedTensor(model.token_embedding);
        }

        // 4. 结构性校验
        ValidateLoadedModel(model);

        // 5. 确保“期望表”内张量都在文件内 都被加载
        for (const ExpectedTensor& e : ExpectedTensors(c)) {
            const bool in_file = reader.GetTensorInfo(e.name) != nullptr;
            const bool consumed = loaded.count(e.name) > 0;
            if (in_file && !consumed) {
                throw std::runtime_error("(BuildWeight) tensor present but not loaded: " +
                                        e.name);
            }
        }
    } catch (const std::exception& e) {
        model.load_error = std::string("Failed to build GGUF weights: ") + e.what();
        return model;
    }

    const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - begin);
    std::cout << "weights: token_embd=" << model.token_embedding.ShapeStringShort()
              << " layers=" << model.layers.size()
              << " lm_head=" << (reader.GetTensorInfo("output.weight") != nullptr
                                     ? "untied"
                                     : "tied")
              << " time=" << elapsed.count() << "ms\n";

    // 数值探针：前 8 个 final_norm，用于和 Python 对拍
    std::cout << std::setprecision(9) << "final_norm[0..7] =";
    for (size_t i = 0; i < 8 && i < model.final_norm.size(); ++i) {
        std::cout << " " << model.final_norm.data[i];
    }
    std::cout << "\n";

    model.loaded = true;
    return model;
}

}   // namespace mini_llama
