#include "diesel_vision_frontend/common/calibration_config.hpp"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace diesel_vision_frontend {
namespace {

#ifndef DIESEL_CONFIG_DIR_DEFAULT
#define DIESEL_CONFIG_DIR_DEFAULT "config"
#endif

constexpr const char *kDefaultConfigDir = DIESEL_CONFIG_DIR_DEFAULT;

std::string_view trim(std::string_view text) {
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1);
  }
  while (!text.empty() &&
         std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1);
  }
  return text;
}

std::string resolve_relative(const std::string &value,
                             const std::string &config_path) {
  const std::filesystem::path candidate(value);
  if (candidate.is_absolute()) {
    return candidate.lexically_normal().string();
  }
  const std::filesystem::path base =
      std::filesystem::path(config_path).parent_path();
  return (base / candidate).lexically_normal().string();
}

} // namespace

std::string calibration_config_path() {
  std::vector<std::string> candidates;
  // DIESEL_ 前缀为主，FORAY_ 旧名兼容回退。
  const char *cal_env = std::getenv("DIESEL_CALIBRATION_CONF");
  if (cal_env == nullptr || *cal_env == '\0')
    cal_env = std::getenv("FORAY_CALIBRATION_CONF");
  if (cal_env != nullptr && *cal_env != '\0') {
    candidates.emplace_back(cal_env);
  }
  candidates.emplace_back("config/calibration.conf");
  candidates.emplace_back("../config/calibration.conf");
  candidates.emplace_back(
      (std::filesystem::path(kDefaultConfigDir) / "calibration.conf").string());
  for (const auto &candidate : candidates) {
    if (std::filesystem::is_regular_file(candidate)) {
      return candidate;
    }
  }
  return {};
}

std::optional<CalibrationConfigValue>
calibration_config_value(std::string_view key) {
  const std::string path = calibration_config_path();
  if (path.empty()) {
    return std::nullopt;
  }
  std::ifstream stream(path);
  if (!stream) {
    return std::nullopt;
  }
  std::string line;
  while (std::getline(stream, line)) {
    const auto comment = line.find('#');
    if (comment != std::string::npos) {
      line.erase(comment);
    }
    const std::string_view stripped = trim(line);
    if (stripped.empty()) {
      continue;
    }
    const std::size_t equals = stripped.find('=');
    if (equals == std::string_view::npos) {
      continue;
    }
    const std::string_view entry_key = trim(stripped.substr(0, equals));
    const std::string_view entry_value = trim(stripped.substr(equals + 1));
    if (entry_key != key) {
      continue; // 完整匹配：以前用子串匹配，"intrinsics" 会误命中注释键
    }
    if (entry_value.empty()) {
      return std::nullopt;
    }
    return CalibrationConfigValue{
        resolve_relative(std::string(entry_value), path), path};
  }
  return std::nullopt;
}

} // namespace diesel_vision_frontend
