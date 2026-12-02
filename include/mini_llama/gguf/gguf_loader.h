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

}   // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
