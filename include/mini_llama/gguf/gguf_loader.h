#ifndef INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
#define INCLUDE_MINI_LLAMA_GGUF_LOADER_H_

#include <string>

#include "mini_llama/model/model.h"

namespace mini_llama {
    
/**
 * 将 GgufReader 解析的信息 映射到 MiniLlamaModel 内
 * 失败时 MiniLlamaModel 内的loaded为false
 */
MiniLlamaModel LoadGgufModel(const std::string& gguf_path);

// 前置声明
class GgufReader;
/**
 * 重载LoadGgufModel
 */
MiniLlamaModel LoadGgufModel(GgufReader& reader);

}   // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
