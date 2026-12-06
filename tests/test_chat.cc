#include <fstream>
#include <sstream>
#include <string>

#include "test_main.h"
#include "test_names.h"

#ifndef MINI_LLAMA_SOURCE_DIR
#define MINI_LLAMA_SOURCE_DIR "."
#endif

/**
 * 检查ChatMessage的构造
 */
static bool TestChatMessageStoresRoleAndContent() {
    ChatMessage msg{"user", "hello"};
    MINI_LLAMA_ASSERT_TRUE(msg.role == "user");
    MINI_LLAMA_ASSERT_TRUE(msg.content == "hello");
    return true;
}

/**
 * 检查ChatSession的初始状态
 */
static bool TestChatSessionStartsEmpty() {
    ChatSession session;
    MINI_LLAMA_ASSERT_TRUE(session.messages.empty());
    MINI_LLAMA_ASSERT_TRUE(session.token_history.empty());
    MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 0);
    MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 0);
    MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 0.0, 1e-6);
    return true;
}

/**
 * 检查ChatSession添加Message的正确性
 */
static bool TestChatSessionAddMessageAppends() {
    ChatSession session;
    session.AddMessage("system", "You are helpful.");
    session.AddMessage("user", "hi");
    MINI_LLAMA_ASSERT_EQ(session.messages.size(), 2);
    MINI_LLAMA_ASSERT_TRUE(session.messages[0].role == "system");
    MINI_LLAMA_ASSERT_TRUE(session.messages[0].content == "You are helpful.");
    MINI_LLAMA_ASSERT_TRUE(session.messages[1].role == "user");
    MINI_LLAMA_ASSERT_TRUE(session.messages[1].content == "hi");
    return true;
}

/**
 * 检查ChatSession的Clear正确性
 */
static bool TestChatSessionClearResets() {
    ChatSession session;
    session.AddMessage("user", "test");
    session.SetTokenHistory({1, 2, 3});
    session.RecordPrefix({1, 2, 3});
    session.RecordTurn(10, 5, 100.0);
    session.Clear();
    MINI_LLAMA_ASSERT_TRUE(session.messages.empty());
    MINI_LLAMA_ASSERT_TRUE(session.token_history.empty());
    MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 3}), 0);
    MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 0);
    MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 0);
    MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 0.0, 1e-6);
    return true;
}

/**
 * 检查ChatSession的SetTokenHistory正确性
 */
static bool TestChatSessionTracksTokenHistory() {
    ChatSession session;
    session.SetTokenHistory({1, 10, 11});
    session.AppendToken(12);
    MINI_LLAMA_ASSERT_EQ(session.token_history.size(), 4);
    MINI_LLAMA_ASSERT_EQ(session.token_history[0], 1);
    MINI_LLAMA_ASSERT_EQ(session.token_history[3], 12);
    return true;
}

/**
 * 检查ChatSession的RecordPrefix正确性
 */
static bool TestChatSessionRecordsPrefixCache() {
    ChatSession session;
    session.RecordPrefix({1, 2, 3, 4});
    session.RecordPrefix({1, 2, 9});
    MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 3}), 3);
    MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 2, 9, 8}), 3);
    MINI_LLAMA_ASSERT_EQ(session.LongestCachedPrefix({1, 8}), 1);
    return true;
}

/**
 * 检查ChatSession的RecordTurn正确性
 */
static bool TestChatSessionRecordTurnAccumulates() {
    ChatSession session;
    session.RecordTurn(10, 5, 100.0);
    session.RecordTurn(20, 8, 200.0);
    MINI_LLAMA_ASSERT_EQ(session.total_prompt_tokens, 30);
    MINI_LLAMA_ASSERT_EQ(session.total_generated_tokens, 13);
    MINI_LLAMA_ASSERT_NEAR(session.total_time_ms, 300.0, 1e-6);
    return true;
}

/**
 * 检查PromptBuilder对空ChatMessage执行Build的正确性
 */
static bool TestPromptBuilderEmptyHistory() {
    PromptBuilder builder;
    std::vector<ChatMessage> messages;
    std::string prompt = builder.Build(messages);
    MINI_LLAMA_ASSERT_TRUE(prompt == "Assistant:");
    return true;
}

/**
 * 检查PromptBuilder对多条ChatMessage执行Build的正确性
 */
static bool TestPromptBuilderMultiTurn() {
    PromptBuilder builder;
    std::vector<ChatMessage> messages = {{"system", "You are helpful."},
                                        {"user", "hi"},
                                        {"assistant", "Hello!"},
                                        {"user", "bye"}};
    std::string prompt = builder.Build(messages);
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                            "System: You are helpful.\n"
                            "User: hi\n"
                            "Assistant: Hello!\n"
                            "User: bye\n"
                            "Assistant:");
    return true;
}

/**
 * 检查PromptBuilder对存在未知role情况下Build结果的正确性
 */
static bool TestPromptBuilderIgnoresUnknownRoles() {
    PromptBuilder builder;
    std::vector<ChatMessage> messages = {{"unknown", "ignored"},
                                        {"user", "hello"}};
    std::string prompt = builder.Build(messages);
    MINI_LLAMA_ASSERT_TRUE(prompt == "User: hello\nAssistant:");
    return true;
}

/**
 * 检查PromptBuilder对qwen风格prompt生成的正确性 无system
 */
static bool TestPromptBuilderQwen2TemplateInjectsSystemAndPrefix() {
    PromptBuilder builder;
    builder.SetChatTemplate("qwen2");
    std::vector<ChatMessage> messages = {{"user", "你好"}};
    std::string prompt = builder.Build(messages);
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                            "<|im_start|>system\n"
                            "You are a helpful assistant.<|im_end|>\n"
                            "<|im_start|>user\n"
                            "你好<|im_end|>\n"
                            "<|im_start|>assistant\n");
    return true;
}

/**
 * 检查PromptBuilder对qwen风格prompt生成的正确性 有system
 */
static bool TestPromptBuilderQwen2TemplateKeepsExistingSystem() {
    PromptBuilder builder;
    builder.SetChatTemplate("qwen2");
    std::vector<ChatMessage> messages = {{"system", "Be concise."},
                                        {"user", "hi"}};
    std::string prompt = builder.Build(messages);
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                            "<|im_start|>system\n"
                            "Be concise.<|im_end|>\n"
                            "<|im_start|>user\n"
                            "hi<|im_end|>\n"
                            "<|im_start|>assistant\n");
    return true;
}

/**
 * 以下函数仅检查Terminal打印内容的正确性
 */
static bool TestTerminalPrintUserPrompt() {
    Terminal term;
    term.PrintUserPrompt();
    return true;
}

std::string ChatSourcePath(const std::string& relative) {
    return std::string(MINI_LLAMA_SOURCE_DIR) + "/" + relative;
}

/**
 * 读取 gguf 内 tokenizer.chat_template 原文(落盘为fixture)
 * 期望值由 python jinja2 渲染同一份模板得到
 */
std::string LoadQwenFixtureTemplate() {
    std::ifstream f(ChatSourcePath("tests/data/chat/qwen2_chat_template.txt"));
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

/**
 * 单轮 user: 应输出默认system + user + 末尾assistant前缀
 */
static bool TestPromptBuilderGgufTemplateSingleTurn() {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadQwenFixtureTemplate());
    std::string prompt = builder.Build({{"user", "你好"}});
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                           "<|im_start|>system\n"
                           "You are Qwen, created by Alibaba Cloud. You are a "
                           "helpful assistant.<|im_end|>\n"
                           "<|im_start|>user\n"
                           "你好<|im_end|>\n"
                           "<|im_start|>assistant\n");
    return true;
}

/**
 * 显式 system: 应替换默认system 且不重复输出
 */
static bool TestPromptBuilderGgufTemplateWithSystem() {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadQwenFixtureTemplate());
    std::string prompt = builder.Build({{"system", "Be concise."},
                                        {"user", "hi"}});
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                           "<|im_start|>system\n"
                           "Be concise.<|im_end|>\n"
                           "<|im_start|>user\n"
                           "hi<|im_end|>\n"
                           "<|im_start|>assistant\n");
    return true;
}

/**
 * 多轮: 历史system/user/assistant应逐条输出 且末尾带assistant前缀
 */
static bool TestPromptBuilderGgufTemplateMultiTurn() {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadQwenFixtureTemplate());
    std::string prompt = builder.Build({{"user", "hi"},
                                        {"assistant", "Hello!"},
                                        {"user", "bye"}});
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                           "<|im_start|>system\n"
                           "You are Qwen, created by Alibaba Cloud. You are a "
                           "helpful assistant.<|im_end|>\n"
                           "<|im_start|>user\n"
                           "hi<|im_end|>\n"
                           "<|im_start|>assistant\n"
                           "Hello!<|im_end|>\n"
                           "<|im_start|>user\n"
                           "bye<|im_end|>\n"
                           "<|im_start|>assistant\n");
    return true;
}

/**
 * 空历史: messages为空时 for循环不执行 仍应输出默认system与assistant前缀
 */
static bool TestPromptBuilderGgufTemplateEmptyHistory() {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadQwenFixtureTemplate());
    std::string prompt = builder.Build({});
    MINI_LLAMA_ASSERT_TRUE(prompt ==
                           "<|im_start|>system\n"
                           "You are Qwen, created by Alibaba Cloud. You are a "
                           "helpful assistant.<|im_end|>\n"
                           "<|im_start|>assistant\n");
    return true;
}

/**
 * 乱序首条消息: messages[0]非system时走else分支 输出默认system
 */
static bool TestPromptBuilderGgufTemplateElseBranch() {
    PromptBuilder builder;
    builder.SetChatTemplate(LoadQwenFixtureTemplate());
    std::string prompt = builder.Build({{"user", "hi"}});
    MINI_LLAMA_ASSERT_TRUE(prompt.find("You are Qwen, created by Alibaba Cloud.") !=
                           std::string::npos);
    // 不应出现字面反斜杠n
    MINI_LLAMA_ASSERT_TRUE(prompt.find("\\n") == std::string::npos);
    return true;
}

/**
 * Jinja2 空白裁剪标记: {%- -%} 与 {{- -}} 应能正常解析并渲染
 */
static bool TestPromptBuilderJinjaTrimMarkers() {
    PromptBuilder builder;
    builder.SetChatTemplate(
        "{%- for message in messages -%}"
        "{{- '<|im_start|>' + message['role'] + '\n' + message['content'] -}}"
        "{%- endfor -%}"
        "{{- '<|im_start|>assistant\n' -}}");
    std::string prompt = builder.Build({{"user", "Hello"}});
    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>user") != std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("Hello") != std::string::npos);
    MINI_LLAMA_ASSERT_TRUE(prompt.find("<|im_start|>assistant") !=
                           std::string::npos);
    return true;
}

/**
 * 畸形模板: 多余的endif / 未闭合的if、for 不应崩溃
 */
static bool TestPromptBuilderMalformedTemplateIsSafe() {
    PromptBuilder builder;
    builder.SetChatTemplate("{% endif %}{{ 'ok' }}");
    MINI_LLAMA_ASSERT_TRUE(builder.Build({}) == "ok");

    builder.SetChatTemplate("{% if missing %}bad");
    MINI_LLAMA_ASSERT_TRUE(builder.Build({}).empty());

    builder.SetChatTemplate("{% for message in messages %}bad");
    MINI_LLAMA_ASSERT_TRUE(builder.Build({}).empty());
    return true;
}

static bool TestTerminalPrintAssistantPrefix() {
    Terminal term;
    term.PrintAssistantPrefix();
    return true;
}

static bool TestTerminalPrintHelp() {
    Terminal term;
    term.PrintHelp();
    return true;
}

static bool TestTerminalPrintStats() {
    Terminal term;
    ChatSession session;
    session.RecordTurn(10, 5, 250.0);
    term.PrintStats(session);
    return true;
}

static bool TestTerminalPrintParams() {
    Terminal term;
    SamplingParams params;
    params.temperature = 0.7f;
    params.top_k = 40;
    params.seed = 42;
    term.PrintParams(params);
    return true;
}

static bool TestTerminalPrintMessage() {
    Terminal term;
    term.PrintMessage("test message");
    return true;
}

static bool TestTerminalNewLine() {
    Terminal term;
    term.NewLine();
    return true;
}

static struct ChatTestRegistrar {
    ChatTestRegistrar() {
        RegisterTest("chat_message_stores_role_and_content",
                    TestChatMessageStoresRoleAndContent);
        RegisterTest("chat_session_starts_empty", 
                    TestChatSessionStartsEmpty);
        RegisterTest("chat_session_add_message_appends",
                    TestChatSessionAddMessageAppends);
        RegisterTest("chat_session_clear_resets", 
                    TestChatSessionClearResets);
        RegisterTest("chat_session_tracks_token_history",
                    TestChatSessionTracksTokenHistory);
        RegisterTest("chat_session_records_prefix_cache",
                    TestChatSessionRecordsPrefixCache);
        RegisterTest("chat_session_record_turn_accumulates",
                    TestChatSessionRecordTurnAccumulates);
        RegisterTest("prompt_builder_empty_history", 
                    TestPromptBuilderEmptyHistory);
        RegisterTest("prompt_builder_multi_turn", 
                    TestPromptBuilderMultiTurn);
        RegisterTest("prompt_builder_ignores_unknown_roles",
                    TestPromptBuilderIgnoresUnknownRoles);
        RegisterTest("prompt_builder_qwen2_template_injects_system_and_prefix",
                    TestPromptBuilderQwen2TemplateInjectsSystemAndPrefix);
        RegisterTest("prompt_builder_qwen2_template_keeps_existing_system",
                    TestPromptBuilderQwen2TemplateKeepsExistingSystem);
        RegisterTest("prompt_builder_gguf_template_single_turn",
                    TestPromptBuilderGgufTemplateSingleTurn);
        RegisterTest("prompt_builder_gguf_template_with_system",
                    TestPromptBuilderGgufTemplateWithSystem);
        RegisterTest("prompt_builder_gguf_template_multi_turn",
                    TestPromptBuilderGgufTemplateMultiTurn);
        RegisterTest("prompt_builder_gguf_template_empty_history",
                    TestPromptBuilderGgufTemplateEmptyHistory);
        RegisterTest("prompt_builder_gguf_template_else_branch",
                    TestPromptBuilderGgufTemplateElseBranch);
        RegisterTest("prompt_builder_jinja_trim_markers",
                    TestPromptBuilderJinjaTrimMarkers);
        RegisterTest("prompt_builder_malformed_template_is_safe",
                    TestPromptBuilderMalformedTemplateIsSafe);
        RegisterTest("terminal_print_user_prompt", 
                    TestTerminalPrintUserPrompt);
        RegisterTest("terminal_print_assistant_prefix",
                    TestTerminalPrintAssistantPrefix);
        RegisterTest("terminal_print_help", 
                    TestTerminalPrintHelp);
        RegisterTest("terminal_print_stats", 
                    TestTerminalPrintStats);
        RegisterTest("terminal_print_params", 
                    TestTerminalPrintParams);
        RegisterTest("terminal_print_message", 
                    TestTerminalPrintMessage);
        RegisterTest("terminal_new_line", 
                    TestTerminalNewLine);
    }
} chat_test_registrar;