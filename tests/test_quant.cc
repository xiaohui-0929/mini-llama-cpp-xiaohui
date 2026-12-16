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
        RegisterTest("to_tensor_valid", TestToTensorValid);
        RegisterTest("to_tensor_rejects_shape_data_mismatch",
                 TestToTensorRejectsShapeDataMismatch);
        RegisterTest("to_tensor_rejects_invalid_shape",
                 TestToTensorRejectsInvalidShape);
    }
} quant_test_registrar;
