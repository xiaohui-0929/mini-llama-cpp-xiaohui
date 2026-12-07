#ifndef INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_
#define INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_

#include <memory>

#include "mini_llama/tokenizer/tokenizer.h"

namespace mini_llama {

/**
 * 创建 GgufTokenizer 分词器
 */    
std::unique_ptr<ITokenizer> CreateGgufTokenizer(const std::string& gguf_path, std::string& error);

// 前置声明
class GgufReader;
/**
 * 重载CreateGgufTokenizer
 */
std::unique_ptr<ITokenizer> CreateGgufTokenizer(const GgufReader& reader, std::string& error);

}   // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_
