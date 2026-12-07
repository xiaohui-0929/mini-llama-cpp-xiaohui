
#include <chrono>
#include <filesystem>
#include <fstream>

#include "test_main.h"
#include "test_names.h"

// 资源文件路径以源码根目录为基准。
// CMake 构建时通过 target_compile_definitions 注入 MINI_LLAMA_SOURCE_DIR；
// 若当前工具链没有注入该宏（如 IDE 的 IntelliSense 未读取编译数据库），
// 回退为 "."，即假定工作目录就是仓库根——与 ctest 的 WORKING_DIRECTORY 一致。
#ifndef MINI_LLAMA_SOURCE_DIR
#define MINI_LLAMA_SOURCE_DIR "."
#endif

namespace {
    
static std::string TestDataPath(const std::string& relative) {
    return std::string(MINI_LLAMA_SOURCE_DIR) + "/" + relative;
}

struct TempBpeFiles {
    std::filesystem::path dir;
    std::filesystem::path vocab;
    std::filesystem::path merges;
    std::filesystem::path special;
};

static TempBpeFiles WriteTempBpeFiles() {
    const auto stamp = 
        std::chrono::steady_clock::now().time_since_epoch().count();
    TempBpeFiles files;
    files.dir = std::filesystem::temp_directory_path() / 
                ("mini_llama_bpe_tokenizer_" + std::to_string(stamp));
    std::filesystem::create_directories(files.dir);
    files.vocab = files.dir / "vocab.json";
    files.merges = files.dir / "merges.txt";
    files.special = files.dir / "special_tokens.json";

    {
        std::ofstream out(files.vocab);
        out << "{\n"
            << "  \"h\": 0,\n"
            << "  \"e\": 1,\n"
            << "  \"l\": 2,\n"
            << "  \"o\": 3,\n"
            << "  \"he\": 4,\n"
            << "  \"hel\": 5,\n"
            << "  \"hell\": 6,\n"
            << "  \"hello\": 7,\n"
            << "  \"<|im_start|>\": 8,\n"
            << "  \"<unk>\": 9,\n"
            << "  \"<bos>\": 10,\n"
            << "  \"<eos>\": 11,\n"
            << "  \"ä\": 12,\n"      // 0xE4
            << "  \"¸\": 13,\n"      // 0xB8
            << "  \"ĸ\": 14,\n"      // 0x96
            << "  \"ç\": 15,\n"      // 0xE7
            << "  \"ķ\": 16,\n"      // 0x95
            << "  \"Į\": 17,\n"      // 0x8C
            << "  \"ä¸ĸ\": 18,\n"
            << "  \"çķĮ\": 19,\n"
            << "  \"Ġ\": 20,\n"      // 空格 0x20
            << "  \"oĠ\": 21\n"
            << "}\n";
    }
    {
        std::ofstream out(files.merges);
        // "o Ġ" 排第一: 若没有预切分, "hello hello" 中的 "o" 与 "Ġ" 会跨词合并
        out << "o Ġ\n"
            << "h e\n"
            << "he l\n"
            << "hel l\n"
            << "hell o\n"
            << "ä ¸\n"
            << "ä¸ ĸ\n"
            << "ç ķ\n"
            << "çķ Į\n";
    }
    {
        std::ofstream out(files.special);
        out << "{ \"bos_id\": 10, \"eos_id\": 11, \"unk_id\": 9 }\n";
    }
    return files;
}

static void RemoveTempBpeFiles(const TempBpeFiles& files) {
    std::error_code ec;
    std::filesystem::remove_all(files.dir, ec);
}

}   // namespace

/**
 * AsciiTokenizer
 */
static bool TestAsciiEncodeBasic() {
    AsciiTokenizer tok;
    auto tokens = tok.Encode("hello");
    MINI_LLAMA_ASSERT_EQ(tokens.size(), 6);
    MINI_LLAMA_ASSERT_EQ(tokens[0], tok.bos_id());  // 1
    MINI_LLAMA_ASSERT_EQ(tokens[1], static_cast<int>('h'));
    MINI_LLAMA_ASSERT_EQ(tokens[2], static_cast<int>('e'));
    MINI_LLAMA_ASSERT_EQ(tokens[3], static_cast<int>('l'));
    MINI_LLAMA_ASSERT_EQ(tokens[4], static_cast<int>('l'));
    MINI_LLAMA_ASSERT_EQ(tokens[5], static_cast<int>('o'));
    return true;
}

static bool TestAsciiEncodeEmpty() {
    AsciiTokenizer tok;
    auto tokens = tok.Encode("");
    MINI_LLAMA_ASSERT_EQ(tokens.size(), 1);
    MINI_LLAMA_ASSERT_EQ(tokens[0], tok.bos_id());
    return true;
}

static bool TestAsciiDecodeToken() {
    AsciiTokenizer tok;
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(tok.bos_id()) == "<bos>");
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(tok.eos_id()) == "<eos>");
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(tok.unk_id()) == "<unk>");
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(static_cast<int>('a')) == "a");
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(32) == " ");
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(10) == "");        // control char
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(127) == "");       // DEL
    MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(200) == "<unk>");  // out of range
    return true;
}

static bool TestAsciiDecodeSequence() {
    AsciiTokenizer tok;
    std::vector<int> tokens = {tok.bos_id(), static_cast<int>('h'),
                                static_cast<int>('i')};
    std::string text = tok.Decode(tokens);
    MINI_LLAMA_ASSERT_TRUE(text == "<bos>hi");
    return true;
}

static bool TestAsciiVocabSize() {
    AsciiTokenizer tok;
    MINI_LLAMA_ASSERT_EQ(tok.vocab_size(), 128);
    MINI_LLAMA_ASSERT_EQ(tok.bos_id(), 1);
    MINI_LLAMA_ASSERT_EQ(tok.eos_id(), 2);
    MINI_LLAMA_ASSERT_EQ(tok.unk_id(), 0);
    return true;
}

/**
 * JsonVocabTokenizer
 */
static bool TestJsonVocabLoads() {
    try {
        JsonVocabTokenizer tok(TestDataPath("models/tiny/vocab.json"));
        MINI_LLAMA_ASSERT_EQ(tok.vocab_size(), 128);
        MINI_LLAMA_ASSERT_EQ(tok.bos_id(), 1);
        MINI_LLAMA_ASSERT_EQ(tok.eos_id(), 2);
        MINI_LLAMA_ASSERT_EQ(tok.unk_id(), 0);
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_FAIL(std::string("failed to load vocab.json: ") +
                               e.what());
    }
    return true;
}

static bool TestJsonVocabEncodeBasic() {
    try {
        JsonVocabTokenizer tok(TestDataPath("models/tiny/vocab.json"));
        auto tokens = tok.Encode("hi");
        MINI_LLAMA_ASSERT_EQ(tokens.size(), 3);
        MINI_LLAMA_ASSERT_EQ(tokens[0], tok.bos_id());
        MINI_LLAMA_ASSERT_EQ(tokens[1], static_cast<int>('h'));
        MINI_LLAMA_ASSERT_EQ(tokens[2], static_cast<int>('i'));
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_FAIL(std::string("failed to load vocab.json: ") +
                               e.what());
    }
    return true;
}

static bool TestJsonVocabDecodeToken() {
    try {
        JsonVocabTokenizer tok(TestDataPath("models/tiny/vocab.json"));
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(0) == "<unk>");
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(1) == "<bos>");
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(2) == "<eos>");
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(static_cast<int>('a')) == "a");
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(32) == " ");
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(10) ==
                               "");  // control char maps to empty
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(127) == "");       // DEL
        MINI_LLAMA_ASSERT_TRUE(tok.DecodeToken(200) == "<unk>");  // out of range
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_FAIL(std::string("failed to load vocab.json: ") +
                               e.what());
    }
    return true;
}

static bool TestJsonVocabDecodeSequence() {
    try {
        JsonVocabTokenizer tok(TestDataPath("models/tiny/vocab.json"));
        std::vector<int> tokens = {1, static_cast<int>('h'), static_cast<int>('i')};
        std::string text = tok.Decode(tokens);
        MINI_LLAMA_ASSERT_TRUE(text == "<bos>hi");
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_FAIL(std::string("failed to load vocab.json: ") +
                               e.what());
    }
    return true;
}

static bool TestJsonVocabMatchesAscii() {
    try {
        AsciiTokenizer ascii_tok;
        JsonVocabTokenizer json_tok(TestDataPath("models/tiny/vocab.json"));

        std::string prompt = "hello!";
        auto ascii_tokens = ascii_tok.Encode(prompt);
        auto json_tokens = json_tok.Encode(prompt);

        MINI_LLAMA_ASSERT_EQ(ascii_tokens.size(), json_tokens.size());
        for (size_t i = 0; i < ascii_tokens.size(); ++i) {
            MINI_LLAMA_ASSERT_EQ(ascii_tokens[i], json_tokens[i]);
        }

        std::string ascii_decoded = ascii_tok.Decode(ascii_tokens);
        std::string json_decoded = json_tok.Decode(json_tokens);
        MINI_LLAMA_ASSERT_TRUE(ascii_decoded == json_decoded);
    } catch (const std::runtime_error& e) {
        MINI_LLAMA_ASSERT_FAIL(std::string("failed to load vocab.json: ") +
                               e.what());
    }
    return true;
}

static bool TestJsonVocabMissingFile() {
    try {
        JsonVocabTokenizer tok(
            TestDataPath("models/tiny/nonexistent_vocab.json"));
        MINI_LLAMA_ASSERT_FAIL("expected exception for missing vocab file");
    } catch (const std::runtime_error&) {
        // expected
    }
    return true;
}

static bool TestJsonVocabUnicodeEscape() {
    const auto path = std::filesystem::temp_directory_path() /
        ("mini_llama_json_unicode_" +
         std::to_string(std::chrono::steady_clock::now()
                            .time_since_epoch().count()) + ".json");
    {
        std::ofstream out(path);
        out << "[\n"
            << "  {\"id\": 0, \"content\": \"<unk>\", \"special\": true},\n"
            << "  {\"id\": 1, \"content\": \"<bos>\", \"special\": true},\n"
            << "  {\"id\": 2, \"content\": \"<eos>\", \"special\": true},\n"
            << "  {\"id\": 3, \"content\": \"\\u4e16\"},\n"
            << "  {\"id\": 4, \"content\": \"\\u754c\"}\n"
            << "]\n";
    }
    bool ok = true;
    try {
        JsonVocabTokenizer tok(path.string());
        ok = ok && tok.DecodeToken(3) == "世";
        ok = ok && tok.DecodeToken(4) == "界";
        auto ids = tok.Encode("世界");
        ok = ok && ids.size() == 3 && ids[1] == 3 && ids[2] == 4;
    } catch (const std::exception&) {
        ok = false;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    MINI_LLAMA_ASSERT_TRUE(ok);
    return true;
}

static bool TestJsonVocabRejectsDuplicateId() {
    const auto path = std::filesystem::temp_directory_path() /
        ("mini_llama_json_dup_id_" +
         std::to_string(std::chrono::steady_clock::now()
                            .time_since_epoch().count()) + ".json");
    {
        std::ofstream out(path);
        out << "[\n"
            << "  {\"id\": 0, \"content\": \"<unk>\", \"special\": true},\n"
            << "  {\"id\": 3, \"content\": \"a\"},\n"
            << "  {\"id\": 3, \"content\": \"b\"}\n"
            << "]\n";
    }
    bool threw = false;
    try {
        JsonVocabTokenizer tok(path.string());
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    MINI_LLAMA_ASSERT_TRUE(threw);
    return true;
}

/**
 * BpeTokenizer
 */
static bool TestBpeEncodeDecodeAndSpecialToken() {
    TempBpeFiles files = WriteTempBpeFiles();
    auto tok = CreateBpeTokenizer(files.vocab.string(), files.merges.string(),
                                  files.special.string());
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);
    MINI_LLAMA_ASSERT_EQ(tok->bos_id(), 10);
    MINI_LLAMA_ASSERT_EQ(tok->eos_id(), 11);
    MINI_LLAMA_ASSERT_EQ(tok->unk_id(), 9);

    std::vector<int> hello = tok->Encode("hello");
    MINI_LLAMA_ASSERT_EQ(hello.size(), 1u);
    MINI_LLAMA_ASSERT_EQ(hello[0], 7);
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(hello) == "hello");

    std::vector<int> special = tok->Encode("<|im_start|>");
    MINI_LLAMA_ASSERT_EQ(special.size(), 1u);
    MINI_LLAMA_ASSERT_EQ(special[0], 8);
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(special) == "<|im_start|>");

    std::vector<int> world_chinese = tok->Encode("世界");
    MINI_LLAMA_ASSERT_EQ(world_chinese.size(), 2u);
    MINI_LLAMA_ASSERT_EQ(world_chinese[0], 18);
    MINI_LLAMA_ASSERT_EQ(world_chinese[1], 19);
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(world_chinese) == "世界");

    RemoveTempBpeFiles(files);
    return true;
}

static bool TestBpePreTokenizeRespectsWordBoundary() {
    TempBpeFiles files = WriteTempBpeFiles();
    auto tok = CreateBpeTokenizer(files.vocab.string(), files.merges.string(),
                                  files.special.string());
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);

    // 预切分为 "hello" + " hello", 合并不能跨词, 不应出现 "oĠ"(21)
    std::vector<int> ids = tok->Encode("hello hello");
    MINI_LLAMA_ASSERT_EQ(ids.size(), 3u);
    MINI_LLAMA_ASSERT_EQ(ids[0], 7);
    MINI_LLAMA_ASSERT_EQ(ids[1], 20);
    MINI_LLAMA_ASSERT_EQ(ids[2], 7);
    MINI_LLAMA_ASSERT_TRUE(tok->Decode(ids) == "hello hello");

    RemoveTempBpeFiles(files);
    return true;
}

/**
 * Factory
 */
static bool TestBpePreTokenizeQwen2SplitsDigits() {
    const std::vector<std::string> vocab = {"1", "2", "3", "12", "123"};
    const std::vector<std::string> merges = {"1 2", "12 3"};

    // GPT-2 规则: 连续数字是一个 piece, 可以合并成 "123"(4)
    BpeTokenizer gpt2;
    MINI_LLAMA_ASSERT_TRUE(gpt2.LoadFromData(vocab, merges, {}, -1, -1, -1,
                                             mini_llama::PreTokenizerType::kGpt2));
    std::vector<int> ids = gpt2.Encode("123");
    MINI_LLAMA_ASSERT_EQ(ids.size(), 1u);
    MINI_LLAMA_ASSERT_EQ(ids[0], 4);

    // Qwen2 规则: 数字逐个切分, 不会合并
    BpeTokenizer qwen2;
    MINI_LLAMA_ASSERT_TRUE(qwen2.LoadFromData(vocab, merges, {}, -1, -1, -1,
                                              mini_llama::PreTokenizerType::kQwen2));
    ids = qwen2.Encode("123");
    MINI_LLAMA_ASSERT_EQ(ids.size(), 3u);
    MINI_LLAMA_ASSERT_EQ(ids[0], 0);
    MINI_LLAMA_ASSERT_EQ(ids[1], 1);
    MINI_LLAMA_ASSERT_EQ(ids[2], 2);
    return true;
}

static bool TestFactoryUsesJsonWhenExists() {
    auto tok = CreateTokenizer(TestDataPath("models/tiny/vocab.json"));
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);
    MINI_LLAMA_ASSERT_EQ(tok->vocab_size(), 128);
    return true;
}

static bool TestFactoryFallsBackToAscii() {
    auto tok = CreateTokenizer("");
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);
    MINI_LLAMA_ASSERT_EQ(tok->vocab_size(), 128);  // AsciiTokenizer
    return true;
}

static bool TestFactoryFallsBackWhenMissing() {
    auto tok = CreateTokenizer("models/tiny/does_not_exist.json");
    MINI_LLAMA_ASSERT_TRUE(tok != nullptr);
    MINI_LLAMA_ASSERT_EQ(tok->vocab_size(), 128);  // AsciiTokenizer fallback
    return true;
}

/**
 * Auto-register
 */
static struct TokenizerTestRegistrar {
    TokenizerTestRegistrar() {
        RegisterTest("ascii_encode_basic", 
                    TestAsciiEncodeBasic);
        RegisterTest("ascii_encode_empty", 
                    TestAsciiEncodeEmpty);
        RegisterTest("ascii_decode_token", 
                    TestAsciiDecodeToken);
        RegisterTest("ascii_decode_sequence", 
                    TestAsciiDecodeSequence);
        RegisterTest("ascii_vocab_size", 
                    TestAsciiVocabSize);
        RegisterTest("jsonvocab_loads", 
                    TestJsonVocabLoads);
        RegisterTest("jsonvocab_encode_basic", 
                    TestJsonVocabEncodeBasic);
        RegisterTest("jsonvocab_decode_token", 
                    TestJsonVocabDecodeToken);
        RegisterTest("jsonvocab_decode_sequence", 
                    TestJsonVocabDecodeSequence);
        RegisterTest("jsonvocab_matches_ascii", 
                    TestJsonVocabMatchesAscii);
        RegisterTest("jsonvocab_missing_file", 
                    TestJsonVocabMissingFile);
        RegisterTest("jsonvocab_unicode_escape", TestJsonVocabUnicodeEscape);
        RegisterTest("jsonvocab_rejects_duplicate_id",
                    TestJsonVocabRejectsDuplicateId);
        RegisterTest("bpe_encode_decode_and_special_token",
                    TestBpeEncodeDecodeAndSpecialToken);
        RegisterTest("bpe_pretokenize_respects_word_boundary",
                    TestBpePreTokenizeRespectsWordBoundary);
        RegisterTest("bpe_pretokenize_qwen2_splits_digits",
                    TestBpePreTokenizeQwen2SplitsDigits);
        RegisterTest("factory_uses_json_when_exists",
                    TestFactoryUsesJsonWhenExists);
        RegisterTest("factory_falls_back_to_ascii", 
                    TestFactoryFallsBackToAscii);
        RegisterTest("factory_falls_back_when_missing",
                    TestFactoryFallsBackWhenMissing);
    }
} tokenizer_test_registrar;