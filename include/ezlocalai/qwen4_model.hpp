#pragma once
#include <algorithm>
#include <string>

namespace ezlocalai {
inline constexpr char qwen4_repository[] = "unsloth/Qwen4-35B-A3B-GGUF";
inline constexpr char qwen4_quant[] = "UD-Q4_K_XL";

inline bool qwen4_35b_a3b(const std::string &model) {
    auto name = model.substr(model.find_last_of("/\\") + 1);
    std::transform(name.begin(), name.end(), name.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c;
    });
    return name == "qwen4-35b-a3b"
        || name == "qwen4-35b-a3b-gguf"
        || name.rfind("qwen4-35b-a3b-", 0) == 0;
}

inline bool qwen4_35b_a3b_unsloth(const std::string &model) {
    auto slash = model.find_last_of("/\\");
    auto name = slash == std::string::npos ? model : model.substr(slash + 1);
    std::transform(name.begin(), name.end(), name.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c;
    });
    if (name != "qwen4-35b-a3b" && name != "qwen4-35b-a3b-gguf") {
        return false;
    }
    if (slash == std::string::npos) {
        return true;
    }
    auto owner = model.substr(0, slash);
    std::transform(owner.begin(), owner.end(), owner.begin(), [](char c) {
        return c >= 'A' && c <= 'Z' ? char(c + ('a' - 'A')) : c;
    });
    return owner == "unsloth";
}
}
