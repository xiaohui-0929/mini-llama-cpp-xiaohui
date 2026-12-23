#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "test_main.h"
#include "test_names.h"
#include "mini_llama/gguf/gguf_loader.h"

#ifndef MINI_LLAMA_SOURCE_DIR
#define MINI_LLAMA_SOURCE_DIR "."
#endif

namespace {

std::string SourcePath(const std::string& relative) {
    return std::string(MINI_LLAMA_SOURCE_DIR) + "/" + relative;
}

/**
 * tiny_model.gguf：2 层、vocab=128、dim=32 的合成 Qwen2 模型。
 * 不依赖 1GB 真实模型，用于干净环境/CI 的正向回归。
 */
bool TestGgufLoaderTinyFixture() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/tiny_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());

    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 128);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 32);
    MINI_LLAMA_ASSERT_EQ(model.config.hidden_dim, 86);
    MINI_LLAMA_ASSERT_EQ(model.config.n_layers, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.n_heads, 4);
    MINI_LLAMA_ASSERT_EQ(model.config.n_kv_heads, 4);
    MINI_LLAMA_ASSERT_EQ(model.config.head_dim, 8);
    MINI_LLAMA_ASSERT_EQ(model.config.max_seq_len, 128);
    MINI_LLAMA_ASSERT_NEAR(model.config.rope_theta, 10000.0f, 1.0f);
    MINI_LLAMA_ASSERT_NEAR(model.config.rms_norm_eps, 1e-5f, 1e-7f);
    MINI_LLAMA_ASSERT_TRUE(model.config.rope_type == RopeType::kNeoX);

    MINI_LLAMA_ASSERT_TRUE(model.token_embedding.shape ==
                           std::vector<int>({128, 32}));
    MINI_LLAMA_ASSERT_TRUE(model.final_norm.shape == std::vector<int>({32}));
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.shape == std::vector<int>({128, 32}));
    // tiny fixture 没有 output.weight，lm_head 应与 token_embedding 共享数据
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.f32_data == model.token_embedding.data);

    MINI_LLAMA_ASSERT_EQ(model.layers.size(), static_cast<size_t>(2));
    const auto& lw = model.layers[0];
    MINI_LLAMA_ASSERT_TRUE(lw.attention_norm.shape == std::vector<int>({32}));
    MINI_LLAMA_ASSERT_TRUE(lw.wq.shape == std::vector<int>({32, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.wk.shape == std::vector<int>({32, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.wv.shape == std::vector<int>({32, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.wo.shape == std::vector<int>({32, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.ffn_norm.shape == std::vector<int>({32}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_gate.shape == std::vector<int>({86, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_up.shape == std::vector<int>({86, 32}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.shape == std::vector<int>({32, 86}));

    // tiny fixture 不带 bias；空 Tensor 应被接受
    MINI_LLAMA_ASSERT_TRUE(lw.bq.data.empty());
    MINI_LLAMA_ASSERT_TRUE(lw.bk.data.empty());
    MINI_LLAMA_ASSERT_TRUE(lw.bv.data.empty());

    return true;
}

/**
 * 加载 tiny fixture 后必须能进入 forward，而不是“只加载成功”。
 */
bool TestGgufLoaderTinyFixtureForward() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/tiny_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(model.loaded);

    MiniLlamaContext ctx(&model);
    ctx.pos = 0;
    Tensor logits = ForwardToken(ctx, model, 1);
    MINI_LLAMA_ASSERT_TRUE(logits.shape == std::vector<int>({128}));
    MINI_LLAMA_ASSERT_EQ(logits.data.size(), static_cast<size_t>(128));
    for (float v : logits.data) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(v));
    }
    return true;
}

/**
 * 真实 Qwen2.5 f16 GGUF：验证 config 映射和 24 层权重的 shape。
 * 本地没有大模型文件时跳过，避免 CI/其他机器失败。
 */
bool TestGgufLoaderRealModel() {
    const std::string path =
        SourcePath("models/qwen2.5-0.5b/Qwen2.5-0.5B-Instruct-f16.gguf");
    if (!std::filesystem::exists(path)) {
        return true;  // skip
    }

    MiniLlamaModel model = mini_llama::LoadGgufModel(path);
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());

    // config 映射
    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 151936);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 896);
    MINI_LLAMA_ASSERT_EQ(model.config.hidden_dim, 4864);
    MINI_LLAMA_ASSERT_EQ(model.config.n_layers, 24);
    MINI_LLAMA_ASSERT_EQ(model.config.n_heads, 14);
    MINI_LLAMA_ASSERT_EQ(model.config.n_kv_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.head_dim, 64);
    MINI_LLAMA_ASSERT_EQ(model.config.max_seq_len, 32768);
    MINI_LLAMA_ASSERT_NEAR(model.config.rope_theta, 1e6f, 1.0f);
    MINI_LLAMA_ASSERT_NEAR(model.config.rms_norm_eps, 1e-6f, 1e-7f);
    MINI_LLAMA_ASSERT_TRUE(model.config.rope_type == RopeType::kNeoX);

    // embedding / final_norm / lm_head
    MINI_LLAMA_ASSERT_TRUE(model.token_embedding.shape ==
                           std::vector<int>({151936, 896}));
    MINI_LLAMA_ASSERT_EQ(model.token_embedding.data.size(),
                         static_cast<size_t>(151936) * 896);
    MINI_LLAMA_ASSERT_TRUE(model.final_norm.shape == std::vector<int>({896}));
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.shape ==
                           std::vector<int>({151936, 896}));
    if (model.lm_head.type == QuantType::kF32) {
        MINI_LLAMA_ASSERT_EQ(model.lm_head.f32_data.size(),
                             model.token_embedding.data.size());
    } else if (model.lm_head.type == QuantType::kQ80) {
        size_t numel = 1;
        for (int dim : model.lm_head.shape) {
            numel *= static_cast<size_t>(dim);
        }
        MINI_LLAMA_ASSERT_EQ(numel, model.token_embedding.data.size());
    }

    // 24 层，抽查第 0 层的 shape 和 bias
    MINI_LLAMA_ASSERT_EQ(model.layers.size(), static_cast<size_t>(24));
    const auto& lw = model.layers[0];
    MINI_LLAMA_ASSERT_TRUE(lw.attention_norm.shape ==
                           std::vector<int>({896}));
    MINI_LLAMA_ASSERT_TRUE(lw.wq.shape == std::vector<int>({896, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.wk.shape == std::vector<int>({128, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.wv.shape == std::vector<int>({128, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.wo.shape == std::vector<int>({896, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.ffn_norm.shape == std::vector<int>({896}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_gate.shape ==
                           std::vector<int>({4864, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_up.shape == std::vector<int>({4864, 896}));
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.shape ==
                           std::vector<int>({896, 4864}));

    // Qwen2.5 的 q/k/v 有 bias
    MINI_LLAMA_ASSERT_EQ(lw.bq.data.size(), static_cast<size_t>(896));
    MINI_LLAMA_ASSERT_EQ(lw.bk.data.size(), static_cast<size_t>(128));
    MINI_LLAMA_ASSERT_EQ(lw.bv.data.size(), static_cast<size_t>(128));

    return true;
}

/**
 * 文件不存在：LoadGgufModel 应返回 loaded=false，并给出错误。
 */
bool TestGgufLoaderMissingFile() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/does_not_exist.gguf"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    return true;
}

/**
 * 非 GGUF 文件（JSON）：magic 不对，应失败。
 */
bool TestGgufLoaderInvalidFile() {
    MiniLlamaModel model =
        mini_llama::LoadGgufModel(SourcePath("models/tiny/model.json"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    return true;
}

/**
 * bad_magic.gguf：GGUF 解析阶段失败。
 */
bool TestGgufLoaderRejectsBadMagic() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/bad_magic.gguf"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    return true;
}

/**
 * minimal.gguf 只有 general.*，缺少 qwen2.* 配置，BuildConfig 应失败。
 */
bool TestGgufLoaderRejectsIncompleteConfig() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/minimal.gguf"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    return true;
}

/**
 * 真实 Qwen2 q8_0 GGUF
 */
static bool TestGgufLoaderLoadsQ80() {
    const std::string path =
        SourcePath("models/qwen2.5-0.5b/qwen2-0_5b-instruct-q8_0.gguf");
    if (!std::filesystem::exists(path)) {
        return true;  // skip
    }

    MiniLlamaModel model = mini_llama::LoadGgufModel(path);
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());
    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 151936);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 896);
    MINI_LLAMA_ASSERT_EQ(model.config.n_layers, 24);
    MINI_LLAMA_ASSERT_EQ(model.config.n_heads, 14);
    MINI_LLAMA_ASSERT_EQ(model.config.n_kv_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.head_dim, 64);
    MINI_LLAMA_ASSERT_EQ(model.config.hidden_dim, 4864);
    MINI_LLAMA_ASSERT_EQ(model.config.max_seq_len, 32768);
    MINI_LLAMA_ASSERT_NEAR(model.config.rms_norm_eps, 1e-6f, 1e-7f);
    return true;
}

/**
 * 合成 Q4_K 小模型：dim=256（行长度是 256 的倍数）、1 层、vocab=256，
 * 所有线性权重为 Q4_K（d=2^-8、scale=1、min=0、q=1 -> 反量化值均为 2^-8），
 * norm 权重为 F32 1.0。验证 Q4_K 加载 + 反量化 + forward 端到端可用。
 */
static bool TestGgufLoaderQ4KTinyModel() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/q4_k_tiny_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());

    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.hidden_dim, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.n_layers, 1);
    MINI_LLAMA_ASSERT_EQ(model.config.n_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.n_kv_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.head_dim, 128);

    MINI_LLAMA_ASSERT_TRUE(model.token_embedding.shape ==
                           std::vector<int>({256, 256}));
    // token_embd.weight 是 Q4_K，加载时已反量化为 F32
    const float expected_w = 1.0f / 256.0f;  // d = 0x1C00 = 2^-8
    for (float v : model.token_embedding.data) {
        MINI_LLAMA_ASSERT_NEAR(v, expected_w, 1e-6f);
    }

    const auto& lw = model.layers[0];
    MINI_LLAMA_ASSERT_TRUE(lw.wq.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.wq.shape == std::vector<int>({256, 256}));
    // 256 * 256 / 256 = 256 个 Q4_K block
    MINI_LLAMA_ASSERT_EQ(lw.wq.q4_k_data.size(), static_cast<size_t>(256));
    MINI_LLAMA_ASSERT_TRUE(lw.wo.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_gate.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_up.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.type == QuantType::kQ4K);

    // tiny fixture 没有 output.weight，lm_head 复用 token_embedding
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.type == QuantType::kF32);
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.f32_data == model.token_embedding.data);

    // 能进入 forward 且输出有限
    MiniLlamaContext ctx(&model);
    ctx.pos = 0;
    Tensor logits = ForwardToken(ctx, model, 1);
    MINI_LLAMA_ASSERT_TRUE(logits.shape == std::vector<int>({256}));
    for (float v : logits.data) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(v));
    }
    return true;
}

/**
 * Q4_K 要求每行元素数是 256 的倍数：dim=128 的模型元素总数能整除 256，
 * 但行长度不满足，加载阶段应明确报错而不是越界。
 */
static bool TestGgufLoaderQ4KRejectsNonMultipleRow() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/q4_k_bad_row_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    MINI_LLAMA_ASSERT_TRUE(model.load_error.find("Q4-K") != std::string::npos);
    return true;
}

/**
 * 合成 Q6_K 小模型：所有线性权重为 Q6_K（d=2^-8、scale=1、q=1 -> 反量化值 2^-8），
 * 验证 Q6_K 加载 + 反量化 + forward 端到端可用。
 */
static bool TestGgufLoaderQ6KTinyModel() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/q6_k_tiny_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());

    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.hidden_dim, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.n_layers, 1);
    MINI_LLAMA_ASSERT_EQ(model.config.n_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.n_kv_heads, 2);
    MINI_LLAMA_ASSERT_EQ(model.config.head_dim, 128);

    const float expected_w = 1.0f / 256.0f;  // d = 0x1C00 = 2^-8
    MINI_LLAMA_ASSERT_TRUE(model.token_embedding.shape ==
                           std::vector<int>({256, 256}));
    for (float v : model.token_embedding.data) {
        MINI_LLAMA_ASSERT_NEAR(v, expected_w, 1e-6f);
    }

    const auto& lw = model.layers[0];
    MINI_LLAMA_ASSERT_TRUE(lw.wq.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.wq.shape == std::vector<int>({256, 256}));
    // 256 * 256 / 256 = 256 个 Q6_K block
    MINI_LLAMA_ASSERT_EQ(lw.wq.q6_k_data.size(), static_cast<size_t>(256));
    MINI_LLAMA_ASSERT_TRUE(lw.wk.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.wv.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.wo.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_gate.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_up.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.type == QuantType::kQ6K);

    // tiny fixture 没有 output.weight，lm_head 复用 token_embedding
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.type == QuantType::kF32);
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.f32_data == model.token_embedding.data);

    MiniLlamaContext ctx(&model);
    ctx.pos = 0;
    Tensor logits = ForwardToken(ctx, model, 1);
    MINI_LLAMA_ASSERT_TRUE(logits.shape == std::vector<int>({256}));
    for (float v : logits.data) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(v));
    }
    return true;
}

/**
 * 模拟 Q4_K_M 的混合模型：主体 Q4_K，attn_v / ffn_down / output.weight 为 Q6_K，
 * 验证同一模型内多种量化类型共存加载、untied lm_head（Q6_K）及 forward。
 */
static bool TestGgufLoaderQ4KMMixedModel() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/q4_k_m_tiny_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(model.loaded);
    MINI_LLAMA_ASSERT_TRUE(model.load_error.empty());

    MINI_LLAMA_ASSERT_EQ(model.config.vocab_size, 256);
    MINI_LLAMA_ASSERT_EQ(model.config.dim, 256);

    const float expected_w = 1.0f / 256.0f;
    for (float v : model.token_embedding.data) {
        MINI_LLAMA_ASSERT_NEAR(v, expected_w, 1e-6f);
    }

    const auto& lw = model.layers[0];
    MINI_LLAMA_ASSERT_TRUE(lw.wq.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.wk.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.wv.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.wv.q6_k_data.size() == static_cast<size_t>(256));
    MINI_LLAMA_ASSERT_TRUE(lw.wo.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_gate.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_up.type == QuantType::kQ4K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(lw.w_down.q6_k_data.size() == static_cast<size_t>(256));

    // output.weight 存在且为 Q6_K（untied lm_head）
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.type == QuantType::kQ6K);
    MINI_LLAMA_ASSERT_TRUE(model.lm_head.shape == std::vector<int>({256, 256}));
    MINI_LLAMA_ASSERT_EQ(model.lm_head.q6_k_data.size(), static_cast<size_t>(256));

    MiniLlamaContext ctx(&model);
    ctx.pos = 0;
    Tensor logits = ForwardToken(ctx, model, 1);
    MINI_LLAMA_ASSERT_TRUE(logits.shape == std::vector<int>({256}));
    for (float v : logits.data) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(v));
    }
    return true;
}

/**
 * Q6_K 要求每行元素数是 256 的倍数，行长度不满足时加载阶段应明确报错。
 */
static bool TestGgufLoaderQ6KRejectsNonMultipleRow() {
    MiniLlamaModel model = mini_llama::LoadGgufModel(
        SourcePath("tests/data/gguf/q6_k_bad_row_model.gguf"));
    MINI_LLAMA_ASSERT_TRUE(!model.loaded);
    MINI_LLAMA_ASSERT_TRUE(!model.load_error.empty());
    MINI_LLAMA_ASSERT_TRUE(model.load_error.find("Q6-K") != std::string::npos);
    return true;
}

static struct GgufLoaderTestRegistrar {
    GgufLoaderTestRegistrar() {
        RegisterTest("gguf_loader_tiny_fixture", TestGgufLoaderTinyFixture);
        RegisterTest("gguf_loader_tiny_fixture_forward",
                     TestGgufLoaderTinyFixtureForward);
        RegisterTest("gguf_loader_real_model", TestGgufLoaderRealModel);
        RegisterTest("gguf_loader_missing_file", TestGgufLoaderMissingFile);
        RegisterTest("gguf_loader_invalid_file", TestGgufLoaderInvalidFile);
        RegisterTest("gguf_loader_bad_magic", TestGgufLoaderRejectsBadMagic);
        RegisterTest("gguf_loader_incomplete_config",
                     TestGgufLoaderRejectsIncompleteConfig);
        RegisterTest("gguf_loader_loads_Q80",
                     TestGgufLoaderLoadsQ80);
        RegisterTest("gguf_loader_q4_k_tiny_model",
                     TestGgufLoaderQ4KTinyModel);
        RegisterTest("gguf_loader_q4_k_rejects_non_multiple_row",
                     TestGgufLoaderQ4KRejectsNonMultipleRow);
        RegisterTest("gguf_loader_q6_k_tiny_model",
                     TestGgufLoaderQ6KTinyModel);
        RegisterTest("gguf_loader_q4_k_m_mixed_model",
                     TestGgufLoaderQ4KMMixedModel);
        RegisterTest("gguf_loader_q6_k_rejects_non_multiple_row",
                     TestGgufLoaderQ6KRejectsNonMultipleRow);
    }
} gguf_loader_test_registrar;

}  // namespace
