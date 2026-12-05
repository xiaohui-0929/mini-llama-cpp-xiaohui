#include <filesystem>
#include <string>
#include <vector>

#include "test_main.h"
#include "test_names.h"
#include "mini_llama/gguf/gguf_tokenizer.h"

#ifndef MINI_LLAMA_SOURCE_DIR
#define MINI_LLAMA_SOURCE_DIR "."
#endif

namespace {

std::string SourcePath(const std::string& relative) {
    return std::string(MINI_LLAMA_SOURCE_DIR) + "/" + relative;
}

/**
 * 真实 Qwen2.5 f16 GGUF：验证从 metadata 直接构建 tokenizer 的完整链路。
 * 本地没有大模型文件时跳过，避免 CI/其他机器失败。
 */
bool TestGgufTokenizerRealModel() {
    const std::string model_path =
        SourcePath("models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-f16.gguf");
    if (!std::filesystem::exists(model_path)) {
        return true;  // skip
    }

    std::string error;
    auto tok = mini_llama::CreateGgufTokenizer(model_path, error);
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);
    MINI_LLAMA_ASSERT_TRUE(error.empty());

    // 词表与特殊 token id（Qwen2.5-0.5B-Instruct）
    MINI_LLAMA_ASSERT_EQ(tok->vocab_size(), 151936);
    MINI_LLAMA_ASSERT_EQ(tok->bos_id(), 151643);
    MINI_LLAMA_ASSERT_EQ(tok->eos_id(), 151645);
    MINI_LLAMA_ASSERT_EQ(tok->unk_id(), -1);

    // 英文单词：hello -> 14990
    const std::vector<int> hello = tok->Encode("hello");
    MINI_LLAMA_ASSERT_EQ(hello.size(), static_cast<size_t>(1));
    MINI_LLAMA_ASSERT_EQ(hello[0], 14990);
    MINI_LLAMA_ASSERT_TRUE(tok->DecodeToken(14990) == "hello");

    // 中文：你好 -> 108386
    const std::vector<int> chinese = tok->Encode("你好");
    MINI_LLAMA_ASSERT_EQ(chinese.size(), static_cast<size_t>(1));
    MINI_LLAMA_ASSERT_EQ(chinese[0], 108386);
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(chinese) == "你好");

    // 特殊 token 必须原子匹配
    const std::vector<int> im_start = tok->Encode("<|im_start|>");
    MINI_LLAMA_ASSERT_EQ(im_start.size(), static_cast<size_t>(1));
    MINI_LLAMA_ASSERT_EQ(im_start[0], 151644);
    MINI_LLAMA_ASSERT_TRUE(tok->DecodeToken(151644) == "<|im_start|>");

    const std::vector<int> im_end = tok->Encode("<|im_end|>");
    MINI_LLAMA_ASSERT_EQ(im_end.size(), static_cast<size_t>(1));
    MINI_LLAMA_ASSERT_EQ(im_end[0], 151645);

    // byte-level BPE 应可无损 roundtrip
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(tok->Encode("你好，世界！")) ==
                           "你好，世界！");
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(tok->Encode("hello world")) ==
                           "hello world");

    // 与“导出文件”路径结果一致（只有导出文件存在时才比较）
    const std::string vocab_path =
        SourcePath("models/qwen2.5-0.5b/vocab.json");
    const std::string merges_path =
        SourcePath("models/qwen2.5-0.5b/merges.txt");
    const std::string special_path =
        SourcePath("models/qwen2.5-0.5b/special_tokens.json");
    if (std::filesystem::exists(vocab_path)) {
        auto file_tok =
            CreateBpeTokenizer(vocab_path, merges_path, special_path);
        MINI_LLAMA_ASSERT_TRUE(file_tok != nullptr);
        for (const std::string& prompt :
             {"hello", "你好", "Hello, world!"}) {
            MINI_LLAMA_ASSERT_TRUE(tok->Encode(prompt) ==
                                   file_tok->Encode(prompt));
        }
    }

    return true;
}

/**
 * minimal.gguf 有 general.* 元数据，但没有 tokenizer.ggml.*，必须明确拒绝。
 */
bool TestGgufTokenizerMissingMetadata() {
    std::string error;
    auto tok = mini_llama::CreateGgufTokenizer(
        SourcePath("tests/data/gguf/minimal.gguf"), error);
    MINI_LLAMA_ASSERT_TRUE(tok == nullptr);
    MINI_LLAMA_ASSERT_TRUE(!error.empty());
    return true;
}

bool TestGgufTokenizerMissingFile() {
    std::string error;
    auto tok = mini_llama::CreateGgufTokenizer(
        SourcePath("tests/data/gguf/does_not_exist.gguf"), error);
    MINI_LLAMA_ASSERT_TRUE(tok == nullptr);
    MINI_LLAMA_ASSERT_TRUE(!error.empty());
    return true;
}

static struct GgufTokenizerTestRegistrar {
    GgufTokenizerTestRegistrar() {
        RegisterTest("gguf_tokenizer_real_model", TestGgufTokenizerRealModel);
        RegisterTest("gguf_tokenizer_missing_metadata",
                     TestGgufTokenizerMissingMetadata);
        RegisterTest("gguf_tokenizer_missing_file",
                     TestGgufTokenizerMissingFile);
    }
} gguf_tokenizer_test_registrar;

}  // namespace
