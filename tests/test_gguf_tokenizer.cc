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

// ---------------------------------------------------------------------------
// Chat template tests
// ---------------------------------------------------------------------------

/**
 * gguf 自带 tokenizer.chat_template：原样返回，并能驱动 PromptBuilder，
 * 没有 system 消息时自动注入默认 system。
 */
bool TestChatTemplateFromGgufQwen2() {
    std::string error;
    const std::string tmpl = mini_llama::LoadChatTemplateFromGguf(
        SourcePath("tests/data/gguf/chat_template_qwen2.gguf"), error);
    MINI_LLAMA_ASSERT_TRUE(!tmpl.empty());
    MINI_LLAMA_ASSERT_TRUE(error.empty());

    MINI_LLAMA_ASSERT_TRUE(tmpl.find("{% for message in messages %}") !=
                           std::string::npos);

    PromptBuilder builder;
    builder.SetChatTemplate(tmpl);
    const std::string prompt = builder.Build({{"user", "Hello"}});

    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>system") !=
                           std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>user") !=
                           std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("Hello") != std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>assistant") !=
                           std::string::npos);
    return true;
}

/**
 * 已有 system 消息时，使用自定义 system，不再注入默认 system。
 */
bool TestChatTemplateFromGgufKeepsSystemMessage() {
    std::string error;
    const std::string tmpl = mini_llama::LoadChatTemplateFromGguf(
        SourcePath("tests/data/gguf/chat_template_qwen2.gguf"), error);
    MINI_LLAMA_ASSERT_TRUE(error.empty());

    PromptBuilder builder;
    builder.SetChatTemplate(tmpl);
    const std::string prompt = builder.Build(
        {{"system", "You are a coding assistant."},
         {"user", "Write a hello world program."}});

    MINI_LLAMA_ASSERT_TRUE(prompt.find("coding assistant") !=
                           std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("You are a helpful assistant") ==
                           std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>assistant") !=
                           std::string::npos);
    return true;
}

/**
 * 没有 tokenizer.chat_template：qwen2 架构回退为内置模板名 "qwen2"，
 * 其他架构返回空串。minimal.gguf 是 arch=qwen2 且没有模板。
 */
bool TestChatTemplateMissingUsesArchFallback() {
    std::string error;
    MINI_LLAMA_ASSERT_TRUE(
        mini_llama::LoadChatTemplateFromGguf(
            SourcePath("tests/data/gguf/minimal.gguf"), error) == "qwen2");
    MINI_LLAMA_ASSERT_TRUE(error.empty());

    MINI_LLAMA_ASSERT_TRUE(
        mini_llama::LoadChatTemplateFromGguf(SourcePath(
            "tests/data/gguf/chat_template_llama_no_template.gguf"), error)
            .empty());
    MINI_LLAMA_ASSERT_TRUE(error.empty());
    return true;
}

/**
 * tokenizer.chat_template 不是 string 类型：忽略，走架构回退。
 */
bool TestChatTemplateNonStringFallsBack() {
    std::string error;
    MINI_LLAMA_ASSERT_TRUE(
        mini_llama::LoadChatTemplateFromGguf(
            SourcePath("tests/data/gguf/chat_template_non_string.gguf"), error) ==
        "qwen2");
    MINI_LLAMA_ASSERT_TRUE(error.empty());
    return true;
}

bool TestChatTemplateMissingFile() {
    std::string error;
    MINI_LLAMA_ASSERT_TRUE(
        mini_llama::LoadChatTemplateFromGguf(
            SourcePath("tests/data/gguf/does_not_exist.gguf"), error)
            .empty());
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
        RegisterTest("chat_template_from_gguf_qwen2",
                     TestChatTemplateFromGgufQwen2);
        RegisterTest("chat_template_from_gguf_keeps_system_message",
                     TestChatTemplateFromGgufKeepsSystemMessage);
        RegisterTest("chat_template_missing_uses_arch_fallback",
                     TestChatTemplateMissingUsesArchFallback);
        RegisterTest("chat_template_non_string_falls_back",
                     TestChatTemplateNonStringFallsBack);
        RegisterTest("chat_template_missing_file",
                     TestChatTemplateMissingFile);
    }
} gguf_tokenizer_test_registrar;

}  // namespace
