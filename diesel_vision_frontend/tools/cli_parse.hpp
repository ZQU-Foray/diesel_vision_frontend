#ifndef DIESEL_VISION_FRONTEND_TOOLS_CLI_PARSE_HPP
#define DIESEL_VISION_FRONTEND_TOOLS_CLI_PARSE_HPP

// 工具的命令行数值解析：**不做部分解析、不抛异常**。
// std::stod/std::stoi 裸调用遇到 "5deg"/""/"abc" 会抛 std::invalid_argument，
// 在 main 里没人接就变成 abort（评审 P2-4）。这里统一返回 bool，调用方打 usage
// 后 return 2。

#include <cmath>
#include <cstdint>
#include <string>

namespace diesel_vision_tools {

/// 完整解析一个浮点参数；仍有残留字符或非有限值时返回 false。
inline bool parse_cli_double(const std::string &text, double &out) {
  if (text.empty()) {
    return false;
  }
  try {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
      return false;
    }
    out = value;
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

/// 完整解析一个整数参数；越界或残留字符返回 false。
inline bool parse_cli_int(const std::string &text, int &out) {
  if (text.empty()) {
    return false;
  }
  try {
    std::size_t consumed = 0;
    const long value = std::stol(text, &consumed);
    if (consumed != text.size() || value < INT32_MIN || value > INT32_MAX) {
      return false;
    }
    out = static_cast<int>(value);
    return true;
  } catch (const std::exception &) {
    return false;
  }
}

} // namespace diesel_vision_tools

#endif // DIESEL_VISION_FRONTEND_TOOLS_CLI_PARSE_HPP
