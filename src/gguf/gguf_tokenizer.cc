#include "mini_llama/gguf/gguf_tokenizer.h"

#include <iostream>

#include "mini_llama/gguf/gguf.h"
#include "mini_llama/tokenizer/tokenizer.h"

namespace mini_llama {

namespace {

bool ReadStringArray(const GgufReader& r, const std::string& key,
                     std::vector<std::string>& out, bool required, std::string& err) {
    const GgufMetadataKV* metadataKV = r.GetMetadataByKey(key);
    if (metadataKV == nullptr) {
        if (required) {
            err = "(CreateGgufTokenizer) fail to find metadata: " + key;
            return false;
        } else {
            out.clear();
            return true;
        }
    }
    if (metadataKV->value.value_type != GgufMetadataValueType::kgguf_array) {
        err = "(CreateGgufTokenizer) metadata type error: " + key;
        return false;
    }
    out.clear();
    out.reserve(metadataKV->value.array.size());
    for (const auto& data : metadataKV->value.array) {
        if (data.value_type != GgufMetadataValueType::kgguf_string) {
            err = "(CreateGgufTokenizer) array elements not match, metadataName: " + key +
                    " array element type: " + GgufReader::GgufMetadataValueTypeName(static_cast<uint32_t>(data.value_type)) +
                    " expect array element type: string";
            return false;
        }
        out.push_back(data.string);
    }
    return true;
}

bool ReadIntArray(const GgufReader& r, const std::string& key,
                  std::vector<int32_t>& out, bool required, std::string& err) {
    const GgufMetadataKV* metadataKV = r.GetMetadataByKey(key);
    if (metadataKV == nullptr) {
        if (required) {
            err = "(CreateGgufTokenizer) fail to find metadata: " + key;
            return false;
        } else {
            out.clear();
            return true;
        }
    }
    if (metadataKV->value.value_type != GgufMetadataValueType::kgguf_array) {
        err = "(CreateGgufTokenizer) metadata type error: " + key;
        return false;
    }
    out.clear();
    out.reserve(metadataKV->value.array.size());
    for (const auto& data : metadataKV->value.array) {
        switch (data.value_type) {
            case GgufMetadataValueType::kgguf_int8:
            case GgufMetadataValueType::kgguf_int16:
            case GgufMetadataValueType::kgguf_int32:
            case GgufMetadataValueType::kgguf_int64:
                out.push_back(static_cast<int32_t>(data.i64));
                break;
            case GgufMetadataValueType::kgguf_uint8:
            case GgufMetadataValueType::kgguf_uint16:
            case GgufMetadataValueType::kgguf_uint32:
            case GgufMetadataValueType::kgguf_uint64:
                out.push_back(static_cast<int32_t>(data.u64));
                break;
            default: 
                err = "(CreateGgufTokenizer) array elements not match, metadataName: " + key +
                    " array element type: " + GgufReader::GgufMetadataValueTypeName(static_cast<uint32_t>(data.value_type)) +
                    " expect array element type: int8/16/32/64 or uint8/16/32/64";
                return false;
        }
    }
    return true;            
}

bool ReadIntScalar(const GgufReader& r, const std::string& key,
                   int& out, bool required, std::string& err) {
    const GgufMetadataKV* metadataKV = r.GetMetadataByKey(key);
    if (metadataKV == nullptr) {
        if (required) {
            err = "(CreateGgufTokenizer) fail to find metadata: " + key;
            return false;
        } else {
            out = -1;       // 缺失 置为-1
            return true;
        }
    }

    switch (metadataKV->value.value_type) {
        case GgufMetadataValueType::kgguf_int8:
        case GgufMetadataValueType::kgguf_int16:
        case GgufMetadataValueType::kgguf_int32:
        case GgufMetadataValueType::kgguf_int64:
            out = static_cast<int>(metadataKV->value.i64);
            break;
        case GgufMetadataValueType::kgguf_uint8:
        case GgufMetadataValueType::kgguf_uint16:
        case GgufMetadataValueType::kgguf_uint32:
        case GgufMetadataValueType::kgguf_uint64:
            out = static_cast<int>(metadataKV->value.u64);
            break;
        default: 
            err = "(CreateGgufTokenizer) element type not match, metadataName: " + key +
                " element type: " + GgufReader::GgufMetadataValueTypeName(static_cast<uint32_t>(metadataKV->value.value_type)) +
                " expect element type: int8/16/32/64 or uint8/16/32/64";
            return false;
    }
    
    return true;
}

// 读取可选的字符串标量, 缺失时 out 置空
bool ReadStringScalar(const GgufReader& r, const std::string& key,
                      std::string& out, std::string& err) {
    out.clear();
    const GgufMetadataKV* metadataKV = r.GetMetadataByKey(key);
    if (metadataKV == nullptr) {
        return true;
    }
    if (metadataKV->value.value_type != GgufMetadataValueType::kgguf_string) {
        err = "(CreateGgufTokenizer) metadata type error: " + key;
        return false;
    }
    out = metadataKV->value.string;
    return true;
}

// tokenizer.ggml.pre -> 预分词规则; 未知取值打印警告并回退到 GPT-2
PreTokenizerType ParsePreTokenizerType(const std::string& pre) {
    if (pre == "qwen2") {
        return PreTokenizerType::kQwen2;
    }
    if (!pre.empty() && pre != "default" && pre != "gpt-2") {
        std::cerr << "(CreateGgufTokenizer) warning: unsupported tokenizer.ggml.pre '"
                  << pre << "', fallback to gpt-2 pre-tokenizer" << std::endl;
    }
    return PreTokenizerType::kGpt2;
}

}   // namespace

std::unique_ptr<ITokenizer> CreateGgufTokenizer(const std::string& gguf_path, std::string& error) {
    
    error.clear();
    // 加载gguf文件信息
    GgufReader reader;
    if (!reader.Open(gguf_path, error)) {
        return nullptr;
    }

    return CreateGgufTokenizer(reader, error);
}

std::unique_ptr<ITokenizer> CreateGgufTokenizer(const GgufReader& reader, std::string& error) {
    error.clear();
    
    if (!reader.Loaded()) {
        error = "(CreateGgufTokenizer) reader not loaded";
        return nullptr;
    }
    
    // 确认当前tokenizer风格是否为 gpt2 (其他风格不是bpe类型的tokenizer)
    const auto* modelKV = reader.GetMetadataByKey("tokenizer.ggml.model");
    if (modelKV == nullptr ||
        modelKV->value.value_type != GgufMetadataValueType::kgguf_string ||
        modelKV->value.string != "gpt2") {
        error = "(CreateGgufTokenizer) only gpt2-style tokenizer is supported";
        return nullptr;
    }

    // 通过reader获取 vocab merge token_type bos_id eos_id unk_id
    std::vector<std::string> vocab; 
    std::vector<std::string> merge; 
    std::vector<int32_t> token_type;
    int bos_id = -1, eos_id = -1, unk_id = -1;

    // tokenizer.ggml.tokens 是必须的
    if (!ReadStringArray(reader, "tokenizer.ggml.tokens", vocab, true, error)) {
        return nullptr;
    }
    if (!ReadStringArray(reader, "tokenizer.ggml.merges", merge, false, error)) {
        return nullptr;
    }
    if (!ReadIntArray(reader, "tokenizer.ggml.token_type", token_type, false, error)) {
        return nullptr;
    }
    if (!ReadIntScalar(reader, "tokenizer.ggml.bos_token_id", bos_id, false, error)) {
        return nullptr;
    }
    if (!ReadIntScalar(reader, "tokenizer.ggml.eos_token_id", eos_id, false, error)) {
        return nullptr;
    }
    if (!ReadIntScalar(reader, "tokenizer.ggml.unknown_token_id", unk_id, false, error)) {
        return nullptr;
    }
    // 获取预切分类型
    std::string pre;
    if (!ReadStringScalar(reader, "tokenizer.ggml.pre", pre, error)) {
        return nullptr;
    }

    auto tok = std::make_unique<BpeTokenizer>();
    if (!tok->LoadFromData(vocab, merge, token_type, bos_id, eos_id, unk_id,
                           ParsePreTokenizerType(pre))) {
        error = "(CreateGgufTokenizer) fail to load from gguf data";
        return nullptr;
    }

    return tok;
}

}   // namespace mini_llama