#include "test_main.h"
#include "test_names.h"

#include <limits>

// ---------------------------------------------------------------------------
// Q8_0 quantization / dequantization
// ---------------------------------------------------------------------------
static bool TestQ80BlockLayout() {
    MINI_LLAMA_ASSERT_EQ(kQ80BlockSize, 32);
    MINI_LLAMA_ASSERT_EQ(sizeof(BlockQ80), 34);
    return true;
}

static bool TestQ80RoundtripIdentity() {
    Tensor src({32}, 0.0f);
    for (int i = 0; i < 32; ++i) {
        src.data[i] = static_cast<float>(i) * 0.1f;
    }

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);
    
    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.shape.size(), 1);
    MINI_LLAMA_ASSERT_EQ(dst.shape[0], 32);
    
    // 检查量化 反量化前后的每个元素的最大误差
    // 由Q8_0的机制，单元素的理论误差上界是 0.5 * scale
    // 同时由于F16存储缩放因子，上述误差上界会被进一步放大
    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        float err = std::abs(src.data[i] - dst.data[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    // 按照本例中的最大值3.2, scale为3.2/127.0 ≈ 0.0252
    // 此处取宽松的范围
    MINI_LLAMA_ASSERT_TRUE(max_err < 6e-2f);
    return true;
}

static bool TestQ80AllZeros() {
    Tensor src({64}, 0.0f);
    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 2);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    MINI_LLAMA_ASSERT_TRUE(dst.size() == 64);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

static bool TestQ80MultiBlock() {
    Tensor src({200}, 0.0f);
    for (int i = 0; i < 200; ++i) {
        src.data[i] = static_cast<float>(i) * 0.05f;
    }

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 7);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.shape[0], 200);

    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        float err = std::abs(src.data[i] - dst.data[i]);
        if (err > max_err) {
        max_err = err;
        }
    }
    // 0.5 * 9.95 / 127.0 ≈ 0.0392
    MINI_LLAMA_ASSERT_TRUE(max_err < 6e-2f);

    return true;
}

static bool TestDequantizeRejectsBlockCountMismatch() {
    Tensor src({64}, 1.0f);
    auto blocks = QuantizeToQ80(src);
    blocks.pop_back();

    try {
        (void)DequantizeFromQ80(blocks, src.shape);
        MINI_LLAMA_ASSERT_FAIL("expected exception for block count mismatch");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

static bool TestDequantizeRejectsBadShape() {
    Tensor src({32}, 1.0f);
    auto blocks = QuantizeToQ80(src);

    try {
        (void)DequantizeFromQ80(blocks, {-1});
        MINI_LLAMA_ASSERT_FAIL("expected exception for negative shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    try {
        (void)DequantizeFromQ80(blocks, {0});
        MINI_LLAMA_ASSERT_FAIL("expected exception for zero shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    return true;
}

// 检查 Q8_0 和 F32 经过矩阵乘法后的误差
static bool TestMatmulQ80MatchesF32() {
    Tensor a({2, 3});
    for (size_t i = 0; i < a.size(); ++i) {
        a.data[i] = static_cast<float>(i) + 1.0f;
    }

    Tensor b({3, 2});
    for (size_t i = 0; i < b.size(); ++i) {
        b.data[i] = static_cast<float>(i) + 1.0f;
    }

    auto qA = QuantizeToQ80(a);
    Tensor c_f32 = Matmul(a, b);
    Tensor c_q8 = MatmulQ80(qA, b, a.shape);

    MINI_LLAMA_ASSERT_EQ(c_f32.shape.size(), 2);
    MINI_LLAMA_ASSERT_EQ(c_q8.shape.size(), 2);
    MINI_LLAMA_ASSERT_EQ(c_f32.shape[0], c_q8.shape[0]);
    MINI_LLAMA_ASSERT_EQ(c_f32.shape[1], c_q8.shape[1]);

    for (size_t i = 0; i < c_f32.size(); ++i) {
        // 因为每元素的误差在矩阵乘法过程中会累加
        // 此处采用更宽松的容差
        MINI_LLAMA_ASSERT_NEAR(c_f32.data[i], c_q8.data[i], 2e-1f);
    }

    return true;
}

static bool TestCompareMatmulError() {
    Tensor a({16, 16}, 0.0f);
    Tensor b({16, 16}, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        a.data[i] = static_cast<float>(i) * 0.01f - 1.0f;
    }
    for (size_t i = 0; i < b.size(); ++i) {
        b.data[i] = static_cast<float>(i) * 0.01f - 0.5f;
    }

    float err = CompareMatmulError(a, b);
    MINI_LLAMA_ASSERT_TRUE(err >= 0.0f);
    MINI_LLAMA_ASSERT_TRUE(err < 1e-1f);  // Q8_0 error should be small
    return true;
}

// 最大值超出 FP16 缩放因子上界时，缩放因子被钳制且反量化结果仍为有限值
static bool TestQ80HugeValueClampsScaleNoNaN() {
    Tensor src({32}, 0.0f);
    src.data[0] = 1e7f;

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
    }
    // d 被钳制到 65504，最大可表示值约为 65504 * 127 ≈ 8.32e6
    MINI_LLAMA_ASSERT_TRUE(dst.data[0] > 8.0e6f);
    MINI_LLAMA_ASSERT_TRUE(dst.data[0] < 9.0e6f);
    return true;
}

// 缩放因子未超出 FP16 上界时不应被钳制，应保持足够精度
static bool TestQ80LargeValueNotClamped() {
    Tensor src({32}, 0.0f);
    src.data[0] = 2e6f;  // d = 2e6 / 127 ≈ 15748 < 65504

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[0]));
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 2e6f, 2e4f);
    return true;
}

// Inf / NaN 输入不应让量化或反量化产生 NaN/Inf
static bool TestQ80NonFiniteInputsStayFinite() {
    Tensor src({32}, 1.0f);
    src.data[0] = std::numeric_limits<float>::infinity();
    src.data[1] = -std::numeric_limits<float>::infinity();
    src.data[2] = std::numeric_limits<float>::quiet_NaN();

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
    }
    MINI_LLAMA_ASSERT_TRUE(dst.data[0] > 0.0f);
    MINI_LLAMA_ASSERT_TRUE(dst.data[1] < 0.0f);
    return true;
}

// 全 NaN 的 block 应退化为全零，而不是 NaN
static bool TestQ80AllNaNBecomesZero() {
    Tensor src({32}, std::numeric_limits<float>::quiet_NaN());

    auto blocks = QuantizeToQ80(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ80(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

// LinearQ80 应校验输入 Tensor 的 shape 与实际数据长度一致
static bool TestLinearQ80RejectsInputDataSizeMismatch() {
    Tensor weight({1, 32}, 1.0f);
    auto blocks = QuantizeToQ80(weight);

    // 1D 输入数据少于 shape 声明
    Tensor short_x({32}, 1.0f);
    short_x.data.pop_back();
    try {
        (void)LinearQ80(short_x, blocks, weight.shape);
        MINI_LLAMA_ASSERT_FAIL(
            "expected exception for LinearQ80 x data shorter than shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    // 1D 输入数据多于 shape 声明
    Tensor long_x({32}, 1.0f);
    long_x.data.push_back(1.0f);
    try {
        (void)LinearQ80(long_x, blocks, weight.shape);
        MINI_LLAMA_ASSERT_FAIL(
            "expected exception for LinearQ80 x data longer than shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    // 2D 输入 shape 与数据长度不匹配
    Tensor x2d({2, 32}, 1.0f);
    x2d.data.pop_back();
    try {
        (void)LinearQ80(x2d, blocks, weight.shape);
        MINI_LLAMA_ASSERT_FAIL(
            "expected exception for LinearQ80 2D x data size mismatch");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// LinearQ80 的 block 数量不匹配时应抛出带 (linear_quantized) 前缀的错误
static bool TestLinearQ80RejectsBlockCountMismatch() {
    Tensor x({32}, 1.0f);
    Tensor weight({1, 32}, 1.0f);
    auto blocks = QuantizeToQ80(weight);
    blocks.pop_back();

    try {
        (void)LinearQ80(x, blocks, weight.shape);
        MINI_LLAMA_ASSERT_FAIL(
            "expected exception for LinearQ80 block count mismatch");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(linear_quantized): block count mismatch") !=
            std::string::npos);
    }
    return true;
}

// ToTensor: 正常 F32 转换
static bool TestToTensorValid() {
    QuantizedTensor q;
    q.type = QuantType::kF32;
    q.shape = {2, 2};
    q.f32_data = {1.0f, 2.0f, 3.0f, 4.0f};

    Tensor t = ToTensor(q);
    MINI_LLAMA_ASSERT_EQ(t.shape.size(), 2);
    MINI_LLAMA_ASSERT_EQ(t.shape[0], 2);
    MINI_LLAMA_ASSERT_EQ(t.shape[1], 2);
    MINI_LLAMA_ASSERT_EQ(t.size(), 4);
    for (size_t i = 0; i < 4; ++i) {
        MINI_LLAMA_ASSERT_NEAR(t.data[i], static_cast<float>(i + 1), 1e-6f);
    }
    return true;
}

// ToTensor: shape 元素数和 f32_data 长度不一致时抛异常
static bool TestToTensorRejectsShapeDataMismatch() {
    QuantizedTensor q;
    q.type = QuantType::kF32;
    q.shape = {2, 3};

    q.f32_data.assign(5, 1.0f);
    try {
        (void)ToTensor(q);
        MINI_LLAMA_ASSERT_FAIL("expected exception for shorter data");
    } catch (const std::runtime_error&) {
        // expected
    }

    q.f32_data.assign(7, 1.0f);
    try {
        (void)ToTensor(q);
        MINI_LLAMA_ASSERT_FAIL("expected exception for longer data");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// ToTensor: 非法 shape（0/负数/元素数溢出）应抛异常而不是崩溃
static bool TestToTensorRejectsInvalidShape() {
    QuantizedTensor q;
    q.type = QuantType::kF32;

    q.shape = {0};
    try {
        (void)ToTensor(q);
        MINI_LLAMA_ASSERT_FAIL("expected exception for zero dimension");
    } catch (const std::runtime_error&) {
        // expected
    }

    q.shape = {-1};
    try {
        (void)ToTensor(q);
        MINI_LLAMA_ASSERT_FAIL("expected exception for negative dimension");
    } catch (const std::runtime_error&) {
        // expected
    }

    const int kIntMax = std::numeric_limits<int>::max();
    q.shape = {kIntMax, kIntMax, kIntMax};
    try {
        (void)ToTensor(q);
        MINI_LLAMA_ASSERT_FAIL("expected exception for shape element overflow");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// ---------------------------------------------------------------------------
// Q4_0 quantization / dequantization
// ---------------------------------------------------------------------------
static bool TestQ40BlockLayout() {
    MINI_LLAMA_ASSERT_EQ(kQ40BlockSize, 32);
    MINI_LLAMA_ASSERT_EQ(sizeof(BlockQ40), 18);
    return true;
}

static bool TestQ40RoundtripIdentity() {
    Tensor src({32}, 0.0f);
    for (int i = 0; i < 32; ++i) {
        src.data[i] = static_cast<float>(i) * 0.1f;
    }

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.shape.size(), 1);
    MINI_LLAMA_ASSERT_EQ(dst.shape[0], 32);

    // Q4_0 单元素理论误差上界是 0.5 * scale
    // 本例最大值 3.1，scale = 3.1 / 7.0 ≈ 0.443，误差上界约 0.221
    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        float err = std::abs(src.data[i] - dst.data[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    MINI_LLAMA_ASSERT_TRUE(max_err < 0.25f);
    return true;
}

static bool TestQ40AllZeros() {
    Tensor src({64}, 0.0f);
    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 2);

    for (size_t b = 0; b < blocks.size(); ++b) {
        MINI_LLAMA_ASSERT_EQ(blocks[b].d, 0);
        for (int j = 0; j < 16; ++j) {
            MINI_LLAMA_ASSERT_EQ(blocks[b].qs[j], 0);
        }
    }

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.size(), 64);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

static bool TestQ40MultiBlock() {
    Tensor src({200}, 0.0f);
    for (int i = 0; i < 200; ++i) {
        src.data[i] = static_cast<float>(i) * 0.05f;
    }

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 7);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.shape[0], 200);

    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        float err = std::abs(src.data[i] - dst.data[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    // 0.5 * 9.95 / 7.0 ≈ 0.711
    MINI_LLAMA_ASSERT_TRUE(max_err < 0.8f);

    return true;
}

// 验证 nibble 打包顺序（低4位=前半块、高4位=后半块）、偏移 8 以及 ±7 边界
static bool TestQ40PackingAndLevels() {
    Tensor src({32}, 0.0f);
    src.data[0] = 7.0f;
    src.data[16] = -7.0f;

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    // max_abs = 7 -> d = 1.0，FP16 编码为 0x3C00
    MINI_LLAMA_ASSERT_EQ(blocks[0].d, 0x3C00);
    // +7 -> 编码 15（低4位），-7 -> 编码 1（高4位）
    MINI_LLAMA_ASSERT_EQ(blocks[0].qs[0], 0x1F);
    // 其余元素为 0 -> 编码 8
    for (int j = 1; j < 16; ++j) {
        MINI_LLAMA_ASSERT_EQ(blocks[0].qs[j], 0x88);
    }

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 7.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[16], -7.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[1], 0.0f, 1e-6f);
    return true;
}

// 当前量化方案下编码值只落在 [1, 15]，0 号编码不会被产生
static bool TestQ40CodesNeverZero() {
    Tensor src({64}, 0.0f);
    for (int i = 0; i < 64; ++i) {
        src.data[i] = static_cast<float>(i % 17) * 0.37f - 2.5f;
    }

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 2);

    for (size_t b = 0; b < blocks.size(); ++b) {
        for (int j = 0; j < 16; ++j) {
            int q0 = static_cast<int>(blocks[b].qs[j] & 0x0F);
            int q1 = static_cast<int>(blocks[b].qs[j] >> 4);
            MINI_LLAMA_ASSERT_TRUE(q0 >= 1 && q0 <= 15);
            MINI_LLAMA_ASSERT_TRUE(q1 >= 1 && q1 <= 15);
        }
    }
    return true;
}

// 2D 张量按行分块；行尾不足 32 个元素时，缺失位置量化后反量化应为 0
static bool TestQ40MultiRowPartialBlock() {
    Tensor src({2, 40});
    for (size_t i = 0; i < src.size(); ++i) {
        src.data[i] = static_cast<float>(i) * 0.01f - 0.2f;
    }

    // 每行 40 个元素 -> 2 个 block，共 4 个 block
    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 4);

    // 第 0 行第 2 个 block 只有 8 个有效元素（下标 32..39，对应 qs[0..7] 低4位）
    // 其余位置按 0 编码为 8
    for (int j = 0; j < 8; ++j) {
        MINI_LLAMA_ASSERT_EQ(blocks[1].qs[j] >> 4, 8);
    }
    for (int j = 8; j < 16; ++j) {
        MINI_LLAMA_ASSERT_EQ(blocks[1].qs[j], 0x88);
    }

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_EQ(dst.shape.size(), 2);
    MINI_LLAMA_ASSERT_EQ(dst.shape[0], 2);
    MINI_LLAMA_ASSERT_EQ(dst.shape[1], 40);
    MINI_LLAMA_ASSERT_EQ(dst.size(), 80);

    float max_err = 0.0f;
    for (size_t i = 0; i < src.size(); ++i) {
        float err = std::abs(src.data[i] - dst.data[i]);
        if (err > max_err) {
            max_err = err;
        }
    }
    // 该组数据最大绝对值 0.59，scale 约 0.084，单元素误差上界约 0.042
    MINI_LLAMA_ASSERT_TRUE(max_err < 0.08f);
    return true;
}

// 最大值超出 FP16 缩放因子上界时，缩放因子被钳制且反量化结果仍为有限值
static bool TestQ40HugeValueClampsScaleNoNaN() {
    Tensor src({32}, 0.0f);
    src.data[0] = 1e7f;

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);
    // d = 1e7 / 7 被钳制到 FP16 上界 65504 (0x7BFF)
    MINI_LLAMA_ASSERT_EQ(blocks[0].d, 0x7BFF);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
    }
    // 最大可表示值为 65504 * 7 = 458528
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 458528.0f, 1.0f);
    return true;
}

// 缩放因子未超出 FP16 上界时不应被钳制
static bool TestQ40LargeValueNotClamped() {
    Tensor src({32}, 0.0f);
    src.data[0] = 2e5f;  // d = 2e5 / 7 ≈ 28571 < 65504

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[0]));
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 2e5f, 2e4f);
    return true;
}

// Inf 输入被夹到 ±7，量化/反量化结果仍为有限值
static bool TestQ40InfInputsStayFinite() {
    Tensor src({32}, 1.0f);
    src.data[0] = std::numeric_limits<float>::infinity();
    src.data[1] = -std::numeric_limits<float>::infinity();

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
    }
    MINI_LLAMA_ASSERT_TRUE(dst.data[0] > 0.0f);
    MINI_LLAMA_ASSERT_TRUE(dst.data[1] < 0.0f);
    return true;
}

// 含 NaN 的 block 应抛出带 (QuantizeToQ40) 前缀的错误
static bool TestQ40NaNThrows() {
    Tensor src({32}, 1.0f);
    src.data[5] = std::numeric_limits<float>::quiet_NaN();

    try {
        (void)QuantizeToQ40(src);
        MINI_LLAMA_ASSERT_FAIL("expected exception for NaN input");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(QuantizeToQ40)") != std::string::npos);
    }
    return true;
}

// 全 NaN 的 block 当前走 max_abs == 0 分支，退化为全零而不抛异常
static bool TestQ40AllNaNBecomesZero() {
    Tensor src({32}, std::numeric_limits<float>::quiet_NaN());

    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 1);
    MINI_LLAMA_ASSERT_EQ(blocks[0].d, 0);

    Tensor dst = DequantizeFromQ40(blocks, src.shape);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

static bool TestQ40EmptyTensor() {
    Tensor src;
    auto blocks = QuantizeToQ40(src);
    MINI_LLAMA_ASSERT_EQ(blocks.size(), 0);
    return true;
}

// 手工构造 block 验证反量化：低4位对应前半块、高4位对应后半块，
// 编码 q 解码为 (q - 8) * d
static bool TestQ40DequantizeManualBlock() {
    BlockQ40 block{};
    block.d = 0x3C00;    // FP16 1.0
    for (int j = 0; j < 16; ++j) {
        block.qs[j] = 0x88;  // 编码 8 -> 数值 0
    }
    block.qs[0] = 0x0F;  // 低4位=15 -> 下标 0 为 +7；高4位=0 -> 下标 16 为 -8
    block.qs[1] = 0x00;  // 下标 1 与 17 均为 -8

    std::vector<BlockQ40> blocks = {block};
    Tensor dst = DequantizeFromQ40(blocks, {32});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 32);
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 7.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[16], -8.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[1], -8.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[17], -8.0f, 1e-6f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[2], 0.0f, 1e-6f);
    return true;
}

static bool TestDequantizeQ40RejectsBlockCountMismatch() {
    Tensor src({64}, 1.0f);
    auto blocks = QuantizeToQ40(src);

    auto fewer = blocks;
    fewer.pop_back();
    try {
        (void)DequantizeFromQ40(fewer, src.shape);
        MINI_LLAMA_ASSERT_FAIL("expected exception for too few blocks");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ40)") != std::string::npos);
    }

    auto more = blocks;
    more.push_back(blocks[0]);
    try {
        (void)DequantizeFromQ40(more, src.shape);
        MINI_LLAMA_ASSERT_FAIL("expected exception for too many blocks");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

static bool TestDequantizeQ40RejectsBadShape() {
    Tensor src({32}, 1.0f);
    auto blocks = QuantizeToQ40(src);

    try {
        (void)DequantizeFromQ40(blocks, {-1});
        MINI_LLAMA_ASSERT_FAIL("expected exception for negative shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    try {
        (void)DequantizeFromQ40(blocks, {0});
        MINI_LLAMA_ASSERT_FAIL("expected exception for zero shape");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// ---------------------------------------------------------------------------
// Q4_K dequantization
// ---------------------------------------------------------------------------
static bool TestQ4KBlockLayout() {
    MINI_LLAMA_ASSERT_EQ(kQ4KBlockSize, 256);
    MINI_LLAMA_ASSERT_EQ(sizeof(BlockQ4K), 144);
    return true;
}

// 手工构造 block 验证反量化：
// - 每 64 个元素一组，低 4 位对应 sub-block 2g 的前 32 个元素，
//   高 4 位对应 sub-block 2g+1 的后 32 个元素
// - qs 每组只前进 32 字节
// - j >= 4 的 scale/min 低 4 位来自 scales[8..11]，高 2 位从 scales[0..7] 拼回
// - 反量化公式 w = d * sc * q - dmin * m
static bool TestQ4KDequantizeManualBlock() {
    BlockQ4K block{};
    block.d = 0x3C00;     // FP16 1.0
    block.dmin = 0x3800;  // FP16 0.5

    // 目标 scale/min：
    // j=0..3: sc=1, m=0
    // j=4: sc=18, m=35；j=5: sc=52, m=21；j=6,7: sc=2, m=3
    block.scales[0] = 0x41;   // sc0 低6位=1，sc4 高2位=1
    block.scales[1] = 0xC1;   // sc1 低6位=1，sc5 高2位=3
    block.scales[2] = 0x01;   // sc2 低6位=1，sc6 高2位=0
    block.scales[3] = 0x01;   // sc3 低6位=1，sc7 高2位=0
    block.scales[4] = 0x80;   // m0 低6位=0，m4 高2位=2
    block.scales[5] = 0x40;   // m1 低6位=0，m5 高2位=1
    block.scales[6] = 0x00;   // m2 低6位=0，m6 高2位=0
    block.scales[7] = 0x00;   // m3 低6位=0，m7 高2位=0
    block.scales[8]  = 0x32;  // sc4 低4位=2，m4 低4位=3
    block.scales[9]  = 0x54;  // sc5 低4位=4，m5 低4位=5
    block.scales[10] = 0x32;  // sc6 低4位=2，m6 低4位=3
    block.scales[11] = 0x32;  // sc7 低4位=2，m7 低4位=3

    block.qs[0]  = 0x1F;  // 组 0：sub-block 0 = 15，sub-block 1 = 1
    block.qs[32] = 0x2F;  // 组 1：sub-block 2 = 15，sub-block 3 = 2
    block.qs[64] = 0x2F;  // 组 2：sub-block 4 = 15，sub-block 5 = 2
    block.qs[96] = 0x50;  // 组 3：sub-block 6 = 0，sub-block 7 = 5

    std::vector<BlockQ4K> blocks = {block};
    Tensor dst = DequantizeFromQ4K(blocks, {256});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 256);

    // 组 0：d=1, dmin=0.5, sc=1, m=0 -> 1 * 1 * q - 0
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], 15.0f, 1e-4f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[32], 1.0f, 1e-4f);
    // 未赋值的 qs 为 0
    MINI_LLAMA_ASSERT_NEAR(dst.data[1], 0.0f, 1e-4f);

    // 组 1：sc=1, m=0
    MINI_LLAMA_ASSERT_NEAR(dst.data[64], 15.0f, 1e-4f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[96], 2.0f, 1e-4f);

    // 组 2：sub-block 4 sc=18, m=35 -> 18 * 15 - 0.5 * 35 = 252.5
    MINI_LLAMA_ASSERT_NEAR(dst.data[128], 252.5f, 1e-3f);
    // sub-block 5 sc=52, m=21 -> 52 * 2 - 0.5 * 21 = 93.5
    MINI_LLAMA_ASSERT_NEAR(dst.data[160], 93.5f, 1e-3f);
    // 未赋值的 qs 为 0：0 - 0.5 * 35 = -17.5
    MINI_LLAMA_ASSERT_NEAR(dst.data[129], -17.5f, 1e-3f);

    // 组 3：sub-block 6/7 sc=2, m=3
    MINI_LLAMA_ASSERT_NEAR(dst.data[192], -1.5f, 1e-3f);
    MINI_LLAMA_ASSERT_NEAR(dst.data[224], 8.5f, 1e-3f);
    return true;
}

// 2D 张量按行分块：shape {2, 512} -> 每行 2 个 block，共 4 个 block
static bool TestQ4KMultiRowMultiBlock() {
    const uint16_t d_vals[4] = {0x3C00, 0x4000, 0x4200, 0x4400};  // 1.0, 2.0, 3.0, 4.0
    std::vector<BlockQ4K> blocks;
    for (int b = 0; b < 4; ++b) {
        BlockQ4K block{};
        block.d = d_vals[b];
        // 所有 sub-block sc=1, m=0：j=0..3 在 scales[0..3]，j=4..7 在 scales[8..11]
        for (int j = 0; j < 4; ++j) {
            block.scales[j] = 1;
            block.scales[j + 8] = 1;
        }
        for (int j = 0; j < 128; ++j) {
            block.qs[j] = 0x11;  // 低 4 位 = 1，高 4 位 = 1
        }
        blocks.push_back(block);
    }

    Tensor dst = DequantizeFromQ4K(blocks, {2, 512});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 1024);

    // 行 0
    for (int i = 0; i < 256; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 1.0f, 1e-4f);
    }
    for (int i = 256; i < 512; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 2.0f, 1e-4f);
    }
    // 行 1
    for (int i = 512; i < 768; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 3.0f, 1e-4f);
    }
    for (int i = 768; i < 1024; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 4.0f, 1e-4f);
    }
    return true;
}

// 全零 block（d=dmin=0, scales/qs 全 0）反量化为全 0
static bool TestQ4KAllZeroBlock() {
    std::vector<BlockQ4K> blocks(1);
    Tensor dst = DequantizeFromQ4K(blocks, {256});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 256);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

static bool TestDequantizeQ4KRejectsBlockCountMismatch() {
    BlockQ4K block{};
    // shape {256} 需要 1 个 block

    try {
        (void)DequantizeFromQ4K({}, {256});
        MINI_LLAMA_ASSERT_FAIL("expected exception for too few blocks");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ4K)") != std::string::npos);
    }

    try {
        (void)DequantizeFromQ4K({block, block}, {256});
        MINI_LLAMA_ASSERT_FAIL("expected exception for too many blocks");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ4K)") != std::string::npos);
    }
    return true;
}

static bool TestDequantizeQ4KRejectsBadShape() {
    std::vector<BlockQ4K> blocks(1);

    try {
        (void)DequantizeFromQ4K(blocks, {-1});
        MINI_LLAMA_ASSERT_FAIL("expected exception for negative shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    try {
        (void)DequantizeFromQ4K(blocks, {0});
        MINI_LLAMA_ASSERT_FAIL("expected exception for zero shape");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// 行长度不是 256 的倍数时应抛出带 (DequantizeFromQ4K) 前缀的错误
static bool TestDequantizeQ4KRejectsNonMultipleRowSize() {
    std::vector<BlockQ4K> blocks(1);

    try {
        (void)DequantizeFromQ4K(blocks, {200});
        MINI_LLAMA_ASSERT_FAIL("expected exception for non-multiple row size");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ4K)") != std::string::npos);
    }

    // 2D 张量同样按最后一维（每行长度）校验
    std::vector<BlockQ4K> blocks2(2);
    try {
        (void)DequantizeFromQ4K(blocks2, {2, 128});
        MINI_LLAMA_ASSERT_FAIL("expected exception for non-multiple row size");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ4K)") != std::string::npos);
    }
    return true;
}

// LinearQ4K 与先反量化再做 F32 点积的结果一致，覆盖 256 个元素的分组/子块映射
static bool TestLinearQ4KMatchesDequant() {
    BlockQ4K block{};
    block.d = 0x3C00;     // FP16 1.0
    block.dmin = 0x3800;  // FP16 0.5
    for (int j = 0; j < 4; ++j) {
        block.scales[j] = 3;
        block.scales[j + 4] = 2;
        block.scales[j + 8] = 0x41;  // sc 低 4 位 = 1，m 低 4 位 = 4
    }
    for (int j = 0; j < 128; ++j) {
        block.qs[j] = static_cast<uint8_t>(((j % 15) << 4) | ((j + 3) % 16));
    }

    std::vector<BlockQ4K> blocks = {block};
    std::vector<int> wshape = {1, 256};
    Tensor w = DequantizeFromQ4K(blocks, wshape);

    Tensor x({256}, 0.0f);
    for (int i = 0; i < 256; ++i) {
        x.data[i] = static_cast<float>(i % 7) * 0.25f - 0.5f;
    }

    float expected = 0.0f;
    for (int i = 0; i < 256; ++i) {
        expected += w.data[i] * x.data[i];
    }

    Tensor out = LinearQ4K(x, blocks, wshape);
    MINI_LLAMA_ASSERT_EQ(out.size(), 1);
    MINI_LLAMA_ASSERT_NEAR(out.data[0], expected, 1e-3f);
    return true;
}

// ---------------------------------------------------------------------------
// Q6_K dequantization
// ---------------------------------------------------------------------------
static bool TestQ6KBlockLayout() {
    MINI_LLAMA_ASSERT_EQ(kQ6KBlockSize, 256);
    MINI_LLAMA_ASSERT_EQ(sizeof(BlockQ6K), 210);
    return true;
}

// 手工构造 block 验证反量化：
// - 256 个元素分 2 个 128 组，每组内分 4 个 32 元素 quarter（q1..q4）
// - q1/q2 取 ql 低 4 位，q3/q4 取 ql 高 4 位；高 2 位按 quarter 从 qh 的 2 bit 字段取
// - 6 bit 原值减 32 还原为有符号值
// - 每 16 个连续元素共用一个 int8 scale（可正可负）
// - 反量化公式 w = d * sc * q
static bool TestQ6KDequantizeManualBlock() {
    BlockQ6K block{};
    block.d = 0x3C00;  // FP16 1.0

    block.scales[0] = 1;
    block.scales[1] = 4;
    block.scales[2] = 3;
    block.scales[3] = 2;
    block.scales[4] = 2;
    block.scales[6] = -1;
    block.scales[8] = 1;
    block.scales[12] = 1;

    block.ql[0] = 0x31;   // 低 4 位 = 1，高 4 位 = 3
    block.ql[16] = 0x02;  // 低 4 位 = 2
    block.ql[32] = 0x5A;  // 低 4 位 = 10，高 4 位 = 5
    block.ql[48] = 0x03;  // 低 4 位 = 3
    block.ql[64] = 0x0F;  // 低 4 位 = 15，高 4 位 = 0

    // qh[0]: q1 高 2 位 = 0, q2 = 1, q3 = 2, q4 = 3
    block.qh[0] = 0xE4;
    // qh[16]: q1 高 2 位 = 1，其余为 0
    block.qh[16] = 0x01;
    // qh[32]: q1 高 2 位 = 2，其余为 0
    block.qh[32] = 0x02;

    std::vector<BlockQ6K> blocks = {block};
    Tensor dst = DequantizeFromQ6K(blocks, {256});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 256);

    // 未赋值的 ql/qh 为 0：stored=0 -> q=-32，scale=scales[0]=1
    MINI_LLAMA_ASSERT_NEAR(dst.data[1], -32.0f, 1e-4f);
    // idx 0: q = (1 | 0<<4) - 32 = -31, scale=1
    MINI_LLAMA_ASSERT_NEAR(dst.data[0], -31.0f, 1e-4f);
    // idx 16: q = (2 | 1<<4) - 32 = -14, scale=4 -> -56
    MINI_LLAMA_ASSERT_NEAR(dst.data[16], -56.0f, 1e-4f);
    // idx 32: q = (10 | 1<<4) - 32 = -6, scale=3 -> -18
    MINI_LLAMA_ASSERT_NEAR(dst.data[32], -18.0f, 1e-4f);
    // idx 48: q = (3 | 0<<4) - 32 = -29, scale=2 -> -58
    MINI_LLAMA_ASSERT_NEAR(dst.data[48], -58.0f, 1e-4f);
    // idx 64: q = (3 | 2<<4) - 32 = 3, scale=2 -> 6
    MINI_LLAMA_ASSERT_NEAR(dst.data[64], 6.0f, 1e-4f);
    // idx 96: q = (5 | 3<<4) - 32 = 21, scale=-1 -> -21
    MINI_LLAMA_ASSERT_NEAR(dst.data[96], -21.0f, 1e-4f);
    // idx 128（第二个 128 组）：q = (15 | 2<<4) - 32 = 15, scale=1 -> 15
    MINI_LLAMA_ASSERT_NEAR(dst.data[128], 15.0f, 1e-4f);
    // idx 192（第二个 128 组的 q3）：q = (0 | 0<<4) - 32 = -32, scale=1 -> -32
    MINI_LLAMA_ASSERT_NEAR(dst.data[192], -32.0f, 1e-4f);
    return true;
}

// 2D 张量按行分块：shape {2, 512} -> 每行 2 个 block，共 4 个 block
static bool TestQ6KMultiRowMultiBlock() {
    const uint16_t d_vals[4] = {0x3C00, 0x4000, 0x4200, 0x4400};  // 1.0, 2.0, 3.0, 4.0
    std::vector<BlockQ6K> blocks;
    for (int b = 0; b < 4; ++b) {
        BlockQ6K block{};
        block.d = d_vals[b];
        for (int i = 0; i < 16; ++i) {
            block.scales[i] = 1;
        }
        for (int i = 0; i < 128; ++i) {
            block.ql[i] = 0x11;  // 低/高 4 位均为 1
        }
        for (int i = 0; i < 64; ++i) {
            block.qh[i] = 0xAA;  // 4 个高 2 位字段均为 2 -> stored = 1 | 2<<4 = 33 -> q = 1
        }
        blocks.push_back(block);
    }

    Tensor dst = DequantizeFromQ6K(blocks, {2, 512});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 1024);

    for (int i = 0; i < 256; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 1.0f, 1e-4f);
    }
    for (int i = 256; i < 512; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 2.0f, 1e-4f);
    }
    for (int i = 512; i < 768; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 3.0f, 1e-4f);
    }
    for (int i = 768; i < 1024; ++i) {
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 4.0f, 1e-4f);
    }
    return true;
}

// 全零 block（d=0, scales/ql/qh 全 0）反量化为全 0
static bool TestQ6KAllZeroBlock() {
    std::vector<BlockQ6K> blocks(1);
    Tensor dst = DequantizeFromQ6K(blocks, {256});
    MINI_LLAMA_ASSERT_EQ(dst.size(), 256);
    for (size_t i = 0; i < dst.size(); ++i) {
        MINI_LLAMA_ASSERT_TRUE(std::isfinite(dst.data[i]));
        MINI_LLAMA_ASSERT_NEAR(dst.data[i], 0.0f, 1e-6f);
    }
    return true;
}

static bool TestDequantizeQ6KRejectsBlockCountMismatch() {
    BlockQ6K block{};

    try {
        (void)DequantizeFromQ6K({}, {256});
        MINI_LLAMA_ASSERT_FAIL("expected exception for too few blocks");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ6K)") != std::string::npos);
    }

    try {
        (void)DequantizeFromQ6K({block, block}, {256});
        MINI_LLAMA_ASSERT_FAIL("expected exception for too many blocks");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ6K)") != std::string::npos);
    }
    return true;
}

static bool TestDequantizeQ6KRejectsBadShape() {
    std::vector<BlockQ6K> blocks(1);

    try {
        (void)DequantizeFromQ6K(blocks, {-1});
        MINI_LLAMA_ASSERT_FAIL("expected exception for negative shape");
    } catch (const std::runtime_error&) {
        // expected
    }

    try {
        (void)DequantizeFromQ6K(blocks, {0});
        MINI_LLAMA_ASSERT_FAIL("expected exception for zero shape");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

// 行长度不是 256 的倍数时应抛出带 (DequantizeFromQ6K) 前缀的错误
static bool TestDequantizeQ6KRejectsNonMultipleRowSize() {
    std::vector<BlockQ6K> blocks(1);

    try {
        (void)DequantizeFromQ6K(blocks, {200});
        MINI_LLAMA_ASSERT_FAIL("expected exception for non-multiple row size");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ6K)") != std::string::npos);
    }

    std::vector<BlockQ6K> blocks2(2);
    try {
        (void)DequantizeFromQ6K(blocks2, {2, 128});
        MINI_LLAMA_ASSERT_FAIL("expected exception for non-multiple row size");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_TRUE(
            std::string(e.what()).find("(DequantizeFromQ6K)") != std::string::npos);
    }
    return true;
}

// LinearQ6K 与先反量化再做 F32 点积的结果一致，覆盖 256 个元素的分组/子块映射
static bool TestLinearQ6KMatchesDequant() {
    BlockQ6K block{};
    block.d = 0x3C00;  // FP16 1.0
    for (int i = 0; i < 16; ++i) {
        block.scales[i] = static_cast<int8_t>((i % 5) - 2);  // -2..2
    }
    for (int i = 0; i < 128; ++i) {
        block.ql[i] = static_cast<uint8_t>(((i * 7) % 16) | (((i * 3) % 16) << 4));
    }
    for (int i = 0; i < 64; ++i) {
        block.qh[i] = static_cast<uint8_t>((i * 5) & 0xFF);
    }

    std::vector<BlockQ6K> blocks = {block};
    std::vector<int> wshape = {1, 256};
    Tensor w = DequantizeFromQ6K(blocks, wshape);

    Tensor x({256}, 0.0f);
    for (int i = 0; i < 256; ++i) {
        x.data[i] = static_cast<float>(i % 7) * 0.25f - 0.5f;
    }

    float expected = 0.0f;
    for (int i = 0; i < 256; ++i) {
        expected += w.data[i] * x.data[i];
    }

    Tensor out = LinearQ6K(x, blocks, wshape);
    MINI_LLAMA_ASSERT_EQ(out.size(), 1);
    MINI_LLAMA_ASSERT_NEAR(out.data[0], expected, 1e-3f);
    return true;
}

static struct QuantTestRegistrar {
    QuantTestRegistrar() {
        RegisterTest("q8_0_block_layout", TestQ80BlockLayout);
        RegisterTest("q8_0_roundtrip_identity", TestQ80RoundtripIdentity);
        RegisterTest("q8_0_all_zeros", TestQ80AllZeros);
        RegisterTest("q8_0_multi_block", TestQ80MultiBlock);
        RegisterTest("dequantize_rejects_block_count_mismatch",
                 TestDequantizeRejectsBlockCountMismatch);
        RegisterTest("dequantize_rejects_bad_shape", TestDequantizeRejectsBadShape);
        RegisterTest("matmul_q8_0_matches_f32", TestMatmulQ80MatchesF32);
        RegisterTest("CompareMatmulError", TestCompareMatmulError);
        RegisterTest("q8_0_huge_value_clamps_scale_no_nan",
                 TestQ80HugeValueClampsScaleNoNaN);
        RegisterTest("q8_0_large_value_not_clamped",
                 TestQ80LargeValueNotClamped);
        RegisterTest("q8_0_non_finite_inputs_stay_finite",
                 TestQ80NonFiniteInputsStayFinite);
        RegisterTest("q8_0_all_nan_becomes_zero",
                 TestQ80AllNaNBecomesZero);
        RegisterTest("linear_q8_0_rejects_input_data_size_mismatch",
                 TestLinearQ80RejectsInputDataSizeMismatch);
        RegisterTest("linear_q8_0_rejects_block_count_mismatch",
                 TestLinearQ80RejectsBlockCountMismatch);
        RegisterTest("q4_0_block_layout", TestQ40BlockLayout);
        RegisterTest("q4_0_roundtrip_identity", TestQ40RoundtripIdentity);
        RegisterTest("q4_0_all_zeros", TestQ40AllZeros);
        RegisterTest("q4_0_multi_block", TestQ40MultiBlock);
        RegisterTest("q4_0_packing_and_levels", TestQ40PackingAndLevels);
        RegisterTest("q4_0_codes_never_zero", TestQ40CodesNeverZero);
        RegisterTest("q4_0_multi_row_partial_block",
                 TestQ40MultiRowPartialBlock);
        RegisterTest("q4_0_huge_value_clamps_scale_no_nan",
                 TestQ40HugeValueClampsScaleNoNaN);
        RegisterTest("q4_0_large_value_not_clamped",
                 TestQ40LargeValueNotClamped);
        RegisterTest("q4_0_inf_inputs_stay_finite", TestQ40InfInputsStayFinite);
        RegisterTest("q4_0_nan_throws", TestQ40NaNThrows);
        RegisterTest("q4_0_all_nan_becomes_zero", TestQ40AllNaNBecomesZero);
        RegisterTest("q4_0_empty_tensor", TestQ40EmptyTensor);
        RegisterTest("q4_0_dequantize_manual_block",
                 TestQ40DequantizeManualBlock);
        RegisterTest("dequantize_q4_0_rejects_block_count_mismatch",
                 TestDequantizeQ40RejectsBlockCountMismatch);
        RegisterTest("dequantize_q4_0_rejects_bad_shape",
                 TestDequantizeQ40RejectsBadShape);
        RegisterTest("q4_k_block_layout", TestQ4KBlockLayout);
        RegisterTest("q4_k_dequantize_manual_block",
                 TestQ4KDequantizeManualBlock);
        RegisterTest("q4_k_multi_row_multi_block", TestQ4KMultiRowMultiBlock);
        RegisterTest("q4_k_all_zero_block", TestQ4KAllZeroBlock);
        RegisterTest("dequantize_q4_k_rejects_block_count_mismatch",
                 TestDequantizeQ4KRejectsBlockCountMismatch);
        RegisterTest("dequantize_q4_k_rejects_bad_shape",
                 TestDequantizeQ4KRejectsBadShape);
        RegisterTest("dequantize_q4_k_rejects_non_multiple_row_size",
                 TestDequantizeQ4KRejectsNonMultipleRowSize);
        RegisterTest("linear_q4_k_matches_dequant", TestLinearQ4KMatchesDequant);
        RegisterTest("q6_k_block_layout", TestQ6KBlockLayout);
        RegisterTest("q6_k_dequantize_manual_block",
                 TestQ6KDequantizeManualBlock);
        RegisterTest("q6_k_multi_row_multi_block", TestQ6KMultiRowMultiBlock);
        RegisterTest("q6_k_all_zero_block", TestQ6KAllZeroBlock);
        RegisterTest("dequantize_q6_k_rejects_block_count_mismatch",
                 TestDequantizeQ6KRejectsBlockCountMismatch);
        RegisterTest("dequantize_q6_k_rejects_bad_shape",
                 TestDequantizeQ6KRejectsBadShape);
        RegisterTest("dequantize_q6_k_rejects_non_multiple_row_size",
                 TestDequantizeQ6KRejectsNonMultipleRowSize);
        RegisterTest("linear_q6_k_matches_dequant", TestLinearQ6KMatchesDequant);
        RegisterTest("to_tensor_valid", TestToTensorValid);
        RegisterTest("to_tensor_rejects_shape_data_mismatch",
                 TestToTensorRejectsShapeDataMismatch);
        RegisterTest("to_tensor_rejects_invalid_shape",
                 TestToTensorRejectsInvalidShape);
    }
} quant_test_registrar;
