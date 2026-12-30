#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <dlfcn.h>
#include <opencv2/calib3d.hpp>

namespace diesel_vision_frontend {
namespace {

#ifndef DIESEL_VEHICLE_DIR_DEFAULT
#define DIESEL_VEHICLE_DIR_DEFAULT "config/vehicles"
#endif

constexpr const char *kDefaultVehicleDir = DIESEL_VEHICLE_DIR_DEFAULT;
constexpr double kPi = 3.14159265358979323846;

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

std::string joined(const std::vector<std::string> &items, const char *sep) {
  std::string out;
  for (const auto &item : items) {
    if (!out.empty()) {
      out += sep;
    }
    out += item;
  }
  return out;
}

/// 必填键，顺序与文档/模板一致，报错时按这个顺序列出，便于照着补。
/// 内参/外参不是必填：可以用 intrinsics = path 或内联 intrinsics.fx 等二选一。
const std::vector<std::string> &required_keys() {
  static const std::vector<std::string> keys = {
      "vehicle.name",    "vehicle.display",
      "camera.model",    "camera.interface",
      "camera.width",    "camera.height",
      "camera.pixel_um", "intrinsics_status",
      "model.input_w",   "model.input_h",
      "armor.width_m",   "armor.height_m",
      "exposure.us",     "gain",
  };
  return keys;
}

/// 内联内参：只要出现任意一个，就必须给全
/// fx/fy/cx/cy/image_width/image_height。
const std::vector<std::string> &inline_intrinsics_keys() {
  static const std::vector<std::string> keys = {
      "intrinsics.fx",           "intrinsics.fy",     "intrinsics.cx",
      "intrinsics.cy",           "intrinsics.dist",   "intrinsics.image_width",
      "intrinsics.image_height", "intrinsics.rms_px",
  };
  return keys;
}

const std::vector<std::string> &inline_extrinsics_keys() {
  static const std::vector<std::string> keys = {
      "extrinsics.rvec", "extrinsics.tvec", "extrinsics.matrix"};
  return keys;
}

bool is_known_key(const std::string &key) {
  const auto contains = [&key](const std::vector<std::string> &keys) {
    return std::find(keys.begin(), keys.end(), key) != keys.end();
  };
  if (contains(required_keys()) || contains(inline_intrinsics_keys()) ||
      contains(inline_extrinsics_keys())) {
    return true;
  }
  // 可选来源：外部文件路径；lens.focal_mm 只影响 uncalibrated 下的标称 FOV。
  return key == "intrinsics" || key == "extrinsics" || key == "lens.focal_mm";
}

[[noreturn]] void fail(const std::string &path, std::size_t line,
                       const std::string &what) {
  std::ostringstream out;
  out << "兵种配置 '" << path << "'";
  if (line > 0) {
    out << " 第 " << line << " 行";
  }
  out << ": " << what;
  throw VehicleProfileError(out.str());
}

struct Entry {
  std::string value;
  std::size_t line = 0;
};

using EntryMap = std::map<std::string, Entry>;

EntryMap parse_entries(std::istream &stream, const std::string &path) {
  EntryMap entries;
  std::string line;
  std::size_t line_number = 0;
  while (std::getline(stream, line)) {
    ++line_number;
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
      fail(path, line_number,
           "缺少 '='（格式为 key = value）: " + std::string(stripped));
    }
    const std::string key(trim(stripped.substr(0, equals)));
    const std::string value(trim(stripped.substr(equals + 1)));
    if (key.empty()) {
      fail(path, line_number, "键为空");
    }
    if (!is_known_key(key)) {
      fail(path, line_number, "未知键 '" + key + "'（拼写错误？）");
    }
    if (!entries.emplace(key, Entry{value, line_number}).second) {
      fail(path, line_number, "重复键 '" + key + "'");
    }
  }
  return entries;
}

double parse_double(const std::string &text, const std::string &key,
                    const std::string &path, std::size_t line) {
  if (text.empty()) {
    fail(path, line, "键 '" + key + "' 的值为空");
  }
  std::size_t consumed = 0;
  double value = 0.0;
  try {
    value = std::stod(text, &consumed);
  } catch (const std::exception &) {
    fail(path, line, "键 '" + key + "' 不是数字: " + text);
  }
  if (consumed != text.size() || !std::isfinite(value)) {
    fail(path, line, "键 '" + key + "' 不是有限数字: " + text);
  }
  return value;
}

int parse_int(const std::string &text, const std::string &key,
              const std::string &path, std::size_t line) {
  if (text.empty()) {
    fail(path, line, "键 '" + key + "' 的值为空");
  }
  std::size_t consumed = 0;
  long value = 0;
  try {
    value = std::stol(text, &consumed);
  } catch (const std::exception &) {
    fail(path, line, "键 '" + key + "' 不是整数: " + text);
  }
  if (consumed != text.size() || value < -2147483647L || value > 2147483647L) {
    fail(path, line, "键 '" + key + "' 不是 32 位整数: " + text);
  }
  return static_cast<int>(value);
}

/// 逗号分隔的定长数值列表（dist=5、matrix=16、rvec/tvec=3）。
std::vector<double> parse_number_list(const std::string &text,
                                      const std::string &key,
                                      const std::string &path, std::size_t line,
                                      std::size_t expected) {
  std::vector<std::string> parts;
  std::size_t begin = 0;
  while (true) {
    const std::size_t end = text.find(',', begin);
    const std::string_view part = trim(std::string_view(text).substr(
        begin, end == std::string::npos ? std::string::npos : end - begin));
    if (part.empty()) {
      fail(path, line, "键 '" + key + "' 有空数值");
    }
    parts.emplace_back(part);
    if (end == std::string::npos) {
      break;
    }
    begin = end + 1;
  }
  if (parts.size() != expected) {
    fail(path, line,
         "键 '" + key + "' 需要 " + std::to_string(expected) +
             " 个逗号分隔的数，现在 " + std::to_string(parts.size()) + " 个");
  }
  std::vector<double> values;
  values.reserve(parts.size());
  for (const auto &part : parts) {
    values.push_back(parse_double(part, key, path, line));
  }
  return values;
}

/// 相对路径按 conf 所在目录解析：配置可以整体搬走，不绑死绝对路径。
std::string resolve_relative(const std::string &path,
                             const std::string &base_dir) {
  if (path.empty()) {
    return path;
  }
  const std::filesystem::path candidate(path);
  if (candidate.is_absolute()) {
    return path;
  }
  return (std::filesystem::path(base_dir) / candidate)
      .lexically_normal()
      .string();
}

double radians_to_degrees(double radians) { return radians * 180.0 / kPi; }

bool any_key_present(const EntryMap &entries,
                     const std::vector<std::string> &keys) {
  return std::any_of(keys.begin(), keys.end(),
                     [&entries](const std::string &key) {
                       return entries.find(key) != entries.end();
                     });
}

void load_intrinsics_file(VehicleProfile &profile) {
  cv::FileStorage storage(profile.intrinsics_path, cv::FileStorage::READ);
  if (!storage.isOpened()) {
    throw VehicleProfileError("内参文件打不开: " + profile.intrinsics_path);
  }
  int width = 0;
  int height = 0;
  storage["image_width"] >> width;
  storage["image_height"] >> height;
  cv::Mat camera_matrix;
  storage["camera_matrix"] >> camera_matrix;
  if (width <= 0 || height <= 0) {
    throw VehicleProfileError(
        "内参文件缺少 image_width/image_height（无法校验分辨率）: " +
        profile.intrinsics_path);
  }
  if (camera_matrix.rows != 3 || camera_matrix.cols != 3) {
    throw VehicleProfileError("内参文件缺少 3x3 camera_matrix: " +
                              profile.intrinsics_path);
  }
  if (camera_matrix.type() != CV_64F) {
    camera_matrix.convertTo(camera_matrix, CV_64F);
  }
  if (width != profile.camera_width || height != profile.camera_height) {
    std::ostringstream out;
    out << "内参分辨率与配置不一致: camera.width/height = "
        << profile.camera_width << "x" << profile.camera_height << "，内参 '"
        << profile.intrinsics_path << "' image_width/image_height = " << width
        << "x" << height << "（换相机后要么换标定文件，要么改 camera.*）";
    throw VehicleProfileError(out.str());
  }
  cv::Mat distortion;
  storage["distortion_coefficients"] >> distortion;
  if (distortion.empty()) {
    distortion = cv::Mat::zeros(1, 5, CV_64F);
  } else if (distortion.type() != CV_64F) {
    distortion.convertTo(distortion, CV_64F);
  }
  double rms = 0.0;
  storage["reprojection_error"] >> rms;

  profile.camera_matrix = camera_matrix;
  profile.distortion = distortion;
  profile.intrinsics_width = width;
  profile.intrinsics_height = height;
  profile.intrinsics_origin = IntrinsicsOrigin::File;
  if (std::isfinite(rms) && rms > 0.0) {
    profile.rms_px = rms;
  }
}

/// 内联内参：仓库里只写数值，不依赖本机文件，任一 tag 在干净机器可复现。
void load_inline_intrinsics(VehicleProfile &profile, const EntryMap &entries,
                            const std::string &path) {
  std::vector<std::string> missing;
  for (const char *key :
       {"intrinsics.fx", "intrinsics.fy", "intrinsics.cx", "intrinsics.cy",
        "intrinsics.image_width", "intrinsics.image_height"}) {
    if (entries.find(key) == entries.end()) {
      missing.push_back(key);
    }
  }
  if (!missing.empty()) {
    fail(path, 0,
         "内联内参缺少键 " + std::to_string(missing.size()) +
             " 个: " + joined(missing, ", ") +
             "（补齐，或改用 intrinsics = <相对本文件目录的路径>）");
  }
  const auto value_double = [&](const char *key) {
    const Entry &entry = entries.at(key);
    return parse_double(entry.value, key, path, entry.line);
  };
  const auto value_int = [&](const char *key) {
    const Entry &entry = entries.at(key);
    return parse_int(entry.value, key, path, entry.line);
  };
  const double fx = value_double("intrinsics.fx");
  const double fy = value_double("intrinsics.fy");
  const double cx = value_double("intrinsics.cx");
  const double cy = value_double("intrinsics.cy");
  const int width = value_int("intrinsics.image_width");
  const int height = value_int("intrinsics.image_height");
  if (!(fx > 0.0) || !(fy > 0.0)) {
    fail(path, 0, "内联内参 intrinsics.fx/fy 必须为正");
  }
  if (width != profile.camera_width || height != profile.camera_height) {
    std::ostringstream out;
    out << "内参分辨率与配置不一致: camera.width/height = "
        << profile.camera_width << "x" << profile.camera_height
        << "，内联 intrinsics.image_width/image_height = " << width << "x"
        << height << "（换相机后要么改 camera.*，要么改内联内参）";
    throw VehicleProfileError(out.str());
  }
  cv::Mat distortion = cv::Mat::zeros(1, 5, CV_64F);
  if (entries.find("intrinsics.dist") != entries.end()) {
    const Entry &entry = entries.at("intrinsics.dist");
    const auto values =
        parse_number_list(entry.value, "intrinsics.dist", path, entry.line, 5);
    for (int i = 0; i < 5; ++i) {
      distortion.at<double>(0, i) = values[static_cast<std::size_t>(i)];
    }
  } else {
    profile.warnings.push_back(
        "intrinsics.dist 未填：按全 0 处理（无畸变 assumption 会写进 PnP）");
  }
  profile.camera_matrix =
      (cv::Mat_<double>(3, 3) << fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0);
  profile.distortion = distortion;
  profile.intrinsics_width = width;
  profile.intrinsics_height = height;
  profile.intrinsics_origin = IntrinsicsOrigin::Inline;
  if (entries.find("intrinsics.rms_px") != entries.end()) {
    const double rms = value_double("intrinsics.rms_px");
    if (rms > 0.0) {
      profile.rms_px = rms;
    }
  }
}

void fill_rotation_from_matrix(VehicleProfile &profile, const cv::Mat &R) {
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      profile.extrinsics_R(row, col) = R.at<double>(row, col);
    }
  }
}

void load_extrinsics_file(VehicleProfile &profile) {
  cv::FileStorage storage(profile.extrinsics_path, cv::FileStorage::READ);
  if (!storage.isOpened()) {
    throw VehicleProfileError("外参文件打不开: " + profile.extrinsics_path);
  }
  cv::Mat rotation;
  cv::Mat translation;
  storage["camera2gimbal_R"] >> rotation;
  storage["camera2gimbal_t"] >> translation;
  if (rotation.rows != 3 || rotation.cols != 3 || translation.total() != 3) {
    throw VehicleProfileError(
        "外参文件缺少 3x3 camera2gimbal_R / 3x1 camera2gimbal_t: " +
        profile.extrinsics_path);
  }
  if (rotation.type() != CV_64F) {
    rotation.convertTo(rotation, CV_64F);
  }
  if (translation.type() != CV_64F) {
    translation.convertTo(translation, CV_64F);
  }
  const cv::Mat translation_flat = translation.reshape(1, 1);
  fill_rotation_from_matrix(profile, rotation);
  for (int i = 0; i < 3; ++i) {
    profile.extrinsics_t[i] = translation_flat.at<double>(0, i);
  }
  profile.extrinsics_origin = ExtrinsicsOrigin::File;
}

/// 内联外参：rvec(rad)+tvec(m)，或 4x4 行优先矩阵（R 在左上、t 在最后一列）。
void load_inline_extrinsics(VehicleProfile &profile, const EntryMap &entries,
                            const std::string &path) {
  const bool has_matrix = entries.find("extrinsics.matrix") != entries.end();
  const bool has_rvec = entries.find("extrinsics.rvec") != entries.end();
  const bool has_tvec = entries.find("extrinsics.tvec") != entries.end();
  if (has_matrix && (has_rvec || has_tvec)) {
    fail(path, 0,
         "外参写法冲突：同时给了 extrinsics.matrix 与 extrinsics.rvec/tvec"
         "（只保留一种）");
  }
  if (has_rvec != has_tvec) {
    fail(path, 0, "extrinsics.rvec 与 extrinsics.tvec 必须成对给");
  }
  if (has_matrix) {
    const Entry &entry = entries.at("extrinsics.matrix");
    const auto m = parse_number_list(entry.value, "extrinsics.matrix", path,
                                     entry.line, 16);
    if (std::abs(m[12]) > 1e-6 || std::abs(m[13]) > 1e-6 ||
        std::abs(m[14]) > 1e-6 || std::abs(m[15] - 1.0) > 1e-6) {
      fail(path, entry.line,
           "extrinsics.matrix 第 4 行必须是 0, 0, 0, 1（行优先 4x4）");
    }
    profile.extrinsics_R =
        cv::Matx33d(m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]);
    profile.extrinsics_t = cv::Vec3d(m[3], m[7], m[11]);
  } else {
    const Entry &rvec_entry = entries.at("extrinsics.rvec");
    const auto rvec_values = parse_number_list(
        rvec_entry.value, "extrinsics.rvec", path, rvec_entry.line, 3);
    const cv::Mat rvec = (cv::Mat_<double>(3, 1) << rvec_values[0],
                          rvec_values[1], rvec_values[2]);
    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);
    fill_rotation_from_matrix(profile, rotation);
    const Entry &tvec_entry = entries.at("extrinsics.tvec");
    const auto tvec_values = parse_number_list(
        tvec_entry.value, "extrinsics.tvec", path, tvec_entry.line, 3);
    profile.extrinsics_t =
        cv::Vec3d(tvec_values[0], tvec_values[1], tvec_values[2]);
  }
  const double determinant = cv::determinant(cv::Mat(profile.extrinsics_R));
  if (!std::isfinite(determinant) || std::abs(determinant - 1.0) > 1e-3) {
    fail(path, 0,
         "外参旋转矩阵行列式 = " + std::to_string(determinant) +
             "，不是合法旋转（|det-1| ≤ 1e-3）");
  }
  profile.extrinsics_origin = ExtrinsicsOrigin::Inline;
}

void derive_letterbox(VehicleProfile &profile) {
  const double scale_x =
      static_cast<double>(profile.model_input_w) / profile.camera_width;
  const double scale_y =
      static_cast<double>(profile.model_input_h) / profile.camera_height;
  profile.letterbox_scale = std::min(scale_x, scale_y);
  profile.letterbox_width = static_cast<int>(
      std::lround(profile.camera_width * profile.letterbox_scale));
  profile.letterbox_height = static_cast<int>(
      std::lround(profile.camera_height * profile.letterbox_scale));
  profile.letterbox_pad_x =
      (profile.model_input_w - profile.letterbox_width) / 2;
  profile.letterbox_pad_y =
      (profile.model_input_h - profile.letterbox_height) / 2;
}

void derive_fov(VehicleProfile &profile) {
  profile.sensor_width_mm = profile.camera_width * profile.pixel_um / 1000.0;
  profile.sensor_height_mm = profile.camera_height * profile.pixel_um / 1000.0;
  if (profile.has_intrinsics()) {
    const double fx = profile.camera_matrix.at<double>(0, 0);
    const double fy = profile.camera_matrix.at<double>(1, 1);
    if (fx > 0.0 && fy > 0.0) {
      profile.fov_h_deg = radians_to_degrees(
          2.0 * std::atan(profile.camera_width / (2.0 * fx)));
      profile.fov_v_deg = radians_to_degrees(
          2.0 * std::atan(profile.camera_height / (2.0 * fy)));
    }
    return;
  }
  // 没有内参时用"像元尺寸 + 标称焦距"估 FOV：只是视场角，不参与
  // PnP，也不写进内参。
  if (profile.lens_focal_mm.has_value() && *profile.lens_focal_mm > 0.0 &&
      profile.pixel_um > 0.0) {
    const double focal = *profile.lens_focal_mm;
    profile.fov_h_deg = radians_to_degrees(
        2.0 * std::atan(profile.sensor_width_mm / (2.0 * focal)));
    profile.fov_v_deg = radians_to_degrees(
        2.0 * std::atan(profile.sensor_height_mm / (2.0 * focal)));
    profile.fov_is_nominal = true;
  }
}

void validate_numbers(const VehicleProfile &profile, const std::string &path) {
  if (profile.camera_width <= 0 || profile.camera_height <= 0) {
    fail(path, 0, "camera.width/height 必须为正");
  }
  if (profile.model_input_w <= 0 || profile.model_input_h <= 0) {
    fail(path, 0, "model.input_w/input_h 必须为正");
  }
  if (!(profile.pixel_um > 0.0)) {
    fail(path, 0, "camera.pixel_um 必须为正");
  }
  if (!(profile.armor_width_m > 0.0) || !(profile.armor_height_m > 0.0)) {
    fail(path, 0, "armor.width_m/armor.height_m 必须为正");
  }
  if (profile.exposure_us < 0.0) {
    fail(path, 0, "exposure.us 不能为负");
  }
  if (profile.gain < 0.0) {
    fail(path, 0, "gain 不能为负");
  }
  if (profile.lens_focal_mm.has_value() && *profile.lens_focal_mm <= 0.0) {
    fail(path, 0, "lens.focal_mm 必须为正");
  }
}

std::string format_optional_deg(const std::optional<double> &value) {
  if (!value.has_value()) {
    return "n/a";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << *value << "deg";
  return out.str();
}

} // namespace

std::string VehicleProfile::intrinsics_description() const {
  switch (intrinsics_origin) {
  case IntrinsicsOrigin::Inline:
    return "inline";
  case IntrinsicsOrigin::File:
    return "file=" + intrinsics_path;
  case IntrinsicsOrigin::None:
    break;
  }
  return "未提供";
}

std::string VehicleProfile::extrinsics_description() const {
  switch (extrinsics_origin) {
  case ExtrinsicsOrigin::Inline:
    return "inline";
  case ExtrinsicsOrigin::File:
    return "file=" + extrinsics_path;
  case ExtrinsicsOrigin::None:
    break;
  }
  return "未提供";
}

std::optional<double> VehicleProfile::focal_px() const {
  if (!has_intrinsics()) {
    return std::nullopt;
  }
  const double fx = camera_matrix.at<double>(0, 0);
  if (!std::isfinite(fx) || fx <= 0.0) {
    return std::nullopt;
  }
  return fx;
}

std::optional<double> VehicleProfile::plate_px(double distance_m) const {
  const auto fx = focal_px();
  if (!fx.has_value() || !std::isfinite(distance_m) || distance_m <= 0.0 ||
      !(armor_width_m > 0.0)) {
    return std::nullopt;
  }
  return *fx * armor_width_m / distance_m;
}

std::string VehicleProfile::warning_text() const {
  return joined(warnings, "\n");
}

std::string VehicleProfile::describe() const {
  std::ostringstream out;
  out << std::fixed << std::setprecision(3);
  out << "vehicle: " << name << " (" << display << ")\n";
  out << "  camera: " << camera_model << " [" << camera_interface << "] "
      << camera_width << "x" << camera_height << " pixel=" << pixel_um
      << "um sensor=" << sensor_width_mm << "x" << sensor_height_mm << "mm\n";
  out << "  intrinsics: ";
  if (has_intrinsics()) {
    out << "calibrated " << intrinsics_description();
    if (rms_px.has_value()) {
      out << " rms=" << *rms_px << "px";
    }
    out << "\n    fx=" << camera_matrix.at<double>(0, 0)
        << " fy=" << camera_matrix.at<double>(1, 1)
        << " cx=" << camera_matrix.at<double>(0, 2)
        << " cy=" << camera_matrix.at<double>(1, 2) << " (" << intrinsics_width
        << "x" << intrinsics_height << ")\n";
  } else {
    out << "UNCALIBRATED (intrinsics_status=" << intrinsics_status
        << ")，跳过内参校验；letterbox/FOV 仍可算，plate_px 与 PnP 不可用\n";
  }
  out << "  extrinsics: ";
  if (has_extrinsics()) {
    out << extrinsics_description();
    if (extrinsics_origin == ExtrinsicsOrigin::Inline) {
      out << "（camera->gimbal，t=" << extrinsics_t[0] << "," << extrinsics_t[1]
          << "," << extrinsics_t[2] << "m）";
    }
    out << "\n";
  } else {
    out << "未填 (TODO)\n";
  }
  out << "  letterbox: " << camera_width << "x" << camera_height << " -> "
      << model_input_w << "x" << model_input_h << " scale=" << std::fixed
      << std::setprecision(6) << letterbox_scale << std::setprecision(3)
      << " used=" << letterbox_width << "x" << letterbox_height
      << " pad=" << letterbox_pad_x << "," << letterbox_pad_y << "\n";
  out << "  fov: h=" << format_optional_deg(fov_h_deg)
      << " v=" << format_optional_deg(fov_v_deg);
  if (fov_is_nominal) {
    out << " (标称，由 lens.focal_mm 估算，不是标定值)";
  }
  out << "\n";
  out << "  armor: " << armor_width_m << "x" << armor_height_m << "m ";
  const auto plate_px_at_2m = plate_px(2.0);
  if (plate_px_at_2m.has_value()) {
    out << "plate_px@2m=" << *plate_px_at_2m;
  } else {
    out << "plate_px@2m=n/a（无内参）";
  }
  out << " exposure=" << exposure_us << "us gain=" << gain << "\n";
  return out.str();
}

namespace {

/// 本库（或本可执行文件）的真实路径；取不到时返回空串。
/// 用它的目的：安装期 share 目录由**真实安装位置**推出，而不是把源码绝对
/// 路径编进库（换机器/只读部署才不会指到不存在的源码树）。
std::string current_binary_path() {
  Dl_info info{};
  if (dladdr(reinterpret_cast<void *>(&vehicle_profile_dir), &info) == 0 ||
      info.dli_fname == nullptr) {
    return {};
  }
  std::error_code code;
  const std::filesystem::path resolved =
      std::filesystem::weakly_canonical(info.dli_fname, code);
  return code ? std::string(info.dli_fname) : resolved.string();
}

void warn_source_tree_fallback(const std::string &dir) {
  static bool warned = false;
  if (warned) {
    return;
  }
  warned = true;
  std::cerr
      << "[vehicle_profile] 未命中环境变量与安装期 share 目录，退回源码树"
         "兜底路径："
      << dir
      << "\n（部署环境请设置 DIESEL_VEHICLE_DIR，或用 install/ 目录运行）\n";
}

} // namespace

VehicleDirResolution
choose_vehicle_dir(const std::vector<VehicleDirCandidate> &candidates) {
  VehicleDirResolution resolution;
  for (const VehicleDirCandidate &candidate : candidates) {
    if (candidate.dir.empty()) {
      continue; // 推导失败的空路径不算一次尝试
    }
    resolution.attempts.push_back(candidate.dir);
    std::error_code code;
    if (std::filesystem::is_directory(candidate.dir, code)) {
      resolution.dir = candidate.dir;
      resolution.source = candidate.source;
      return resolution;
    }
  }
  std::ostringstream message;
  message << "找不到兵种档案目录：";
  if (resolution.attempts.empty()) {
    message << "没有可用候选路径（环境变量未设置，且构建时未提供兜底目录）";
  } else {
    message << "以下路径都不存在：";
    for (const std::string &attempt : resolution.attempts) {
      message << "\n  - " << attempt;
    }
  }
  throw VehicleProfileError(message.str());
}

std::string install_vehicle_dir_from_library(const std::string &library_path) {
  if (library_path.empty()) {
    return {};
  }
  const std::filesystem::path lib(library_path);
  const std::filesystem::path lib_dir = lib.parent_path();
  if (lib_dir.empty()) {
    return {};
  }
  // prefix 推导要认两种安装布局（纯字符串判断，不碰文件系统，便于单测）：
  //   ① <prefix>/lib/libx.so —— lib 的父目录就是 prefix；
  //   ② Debian 多架构 <prefix>/lib/<multiarch>/libx.so
  //      （如 lib/x86_64-linux-gnu）—— 这里 lib_dir 是
  //      <prefix>/lib/<multiarch>， lib_dir 的父目录才叫 lib，真正的 prefix
  //      还要再上一级。
  // 只多判一层：lib_dir 自己不是 lib、而它的父目录叫 lib 时，取父目录的父目录。
  std::filesystem::path prefix = lib_dir.parent_path();
  if (lib_dir.filename() != "lib" && prefix.filename() == "lib") {
    prefix = prefix.parent_path();
  }
  if (prefix.empty()) {
    return {};
  }
  return (prefix / "share" / "diesel_vision_frontend" / "config" / "vehicles")
      .lexically_normal()
      .string();
}

std::string vehicle_profile_dir() {
  // ① 环境变量（DIESEL_ 为主，FORAY_ 旧名兼容）：显式覆盖，不检查存在性，
  //    保持既有部署/测试行为（路径写错时由加载阶段报错）。
  const char *from_env = std::getenv("DIESEL_VEHICLE_DIR");
  if (from_env == nullptr || *from_env == '\0')
    from_env = std::getenv("FORAY_VEHICLE_DIR");
  if (from_env != nullptr && *from_env != '\0') {
    return from_env;
  }
  // ② 安装期 share 目录（由本库真实位置推出）→ ③ 源码树兜底（开发机）。
  const std::vector<VehicleDirCandidate> candidates{
      {install_vehicle_dir_from_library(current_binary_path()),
       VehicleDirSource::InstallShare},
      {kDefaultVehicleDir, VehicleDirSource::SourceTree}};
  const VehicleDirResolution resolved = choose_vehicle_dir(candidates);
  if (resolved.source == VehicleDirSource::SourceTree) {
    warn_source_tree_fallback(resolved.dir);
  }
  return resolved.dir;
}

std::string vehicle_profile_path(std::string_view name) {
  const std::string resolved_name =
      name.empty() ? std::string(kDefaultVehicleName) : std::string(name);
  if (resolved_name.find('/') != std::string::npos ||
      resolved_name.find('\\') != std::string::npos || resolved_name == "." ||
      resolved_name == "..") {
    throw VehicleProfileError("非法兵种名 '" + resolved_name +
                              "'：只能是文件名，不含路径分隔符");
  }
  return (std::filesystem::path(vehicle_profile_dir()) /
          (resolved_name + ".conf"))
      .lexically_normal()
      .string();
}

VehicleProfile load_vehicle_profile_from_file(const std::string &path) {
  std::ifstream stream(path);
  if (!stream) {
    throw VehicleProfileError("兵种配置打不开: " + path +
                              "（DIESEL_VEHICLE_DIR=" + vehicle_profile_dir() +
                              "）");
  }
  const EntryMap entries = parse_entries(stream, path);

  std::vector<std::string> missing;
  for (const auto &key : required_keys()) {
    if (entries.find(key) == entries.end()) {
      missing.push_back(key);
    }
  }
  if (!missing.empty()) {
    fail(path, 0,
         "缺少必填键 " + std::to_string(missing.size()) +
             " 个: " + joined(missing, ", "));
  }

  const auto string_of = [&entries](const std::string &key) -> std::string {
    const auto it = entries.find(key);
    return it == entries.end() ? std::string{} : it->second.value;
  };
  const auto line_of = [&entries](const std::string &key) -> std::size_t {
    return entries.at(key).line;
  };

  VehicleProfile profile;
  const std::string base_dir =
      std::filesystem::path(path).parent_path().string();
  profile.name = string_of("vehicle.name");
  profile.display = string_of("vehicle.display");
  profile.camera_model = string_of("camera.model");
  profile.camera_interface = string_of("camera.interface");
  profile.intrinsics_status = string_of("intrinsics_status");
  if (profile.name.empty()) {
    fail(path, line_of("vehicle.name"), "vehicle.name 不能为空");
  }
  if (profile.display.empty()) {
    fail(path, line_of("vehicle.display"), "vehicle.display 不能为空");
  }
  if (profile.camera_model.empty()) {
    fail(path, line_of("camera.model"), "camera.model 不能为空");
  }
  if (profile.camera_interface.empty()) {
    fail(path, line_of("camera.interface"), "camera.interface 不能为空");
  }
  if (profile.intrinsics_status != "calibrated" &&
      profile.intrinsics_status != "uncalibrated") {
    fail(path, line_of("intrinsics_status"),
         "intrinsics_status 只能是 calibrated 或 uncalibrated，现在是 '" +
             profile.intrinsics_status + "'");
  }
  profile.calibrated = profile.intrinsics_status == "calibrated";

  const auto entry_double = [&](const char *key) {
    const Entry &entry = entries.at(key);
    return parse_double(entry.value, key, path, entry.line);
  };
  const auto entry_int = [&](const char *key) {
    const Entry &entry = entries.at(key);
    return parse_int(entry.value, key, path, entry.line);
  };

  profile.camera_width = entry_int("camera.width");
  profile.camera_height = entry_int("camera.height");
  profile.pixel_um = entry_double("camera.pixel_um");
  profile.model_input_w = entry_int("model.input_w");
  profile.model_input_h = entry_int("model.input_h");
  profile.armor_width_m = entry_double("armor.width_m");
  profile.armor_height_m = entry_double("armor.height_m");
  profile.exposure_us = entry_double("exposure.us");
  profile.gain = entry_double("gain");
  if (entries.find("lens.focal_mm") != entries.end()) {
    profile.lens_focal_mm = entry_double("lens.focal_mm");
  }

  validate_numbers(profile, path);

  // ---- 内参来源：外部文件 或 内联，二选一 ----
  const std::string intrinsics_value = string_of("intrinsics");
  profile.intrinsics_path = resolve_relative(intrinsics_value, base_dir);
  const bool inline_intrinsics =
      any_key_present(entries, inline_intrinsics_keys());
  if (!intrinsics_value.empty() && inline_intrinsics) {
    fail(path, 0,
         "内参来源冲突：同时给了 intrinsics='" + intrinsics_value +
             "' 与内联 "
             "intrinsics.fx/fy/cx/cy/*（只保留一种；仓库里建议只写内联）");
  }

  if (profile.calibrated) {
    if (inline_intrinsics) {
      load_inline_intrinsics(profile, entries, path);
    } else if (!profile.intrinsics_path.empty()) {
      load_intrinsics_file(profile);
    } else {
      fail(path, 0,
           "intrinsics_status = calibrated 但没有内参来源：给 intrinsics = "
           "<相对本文件目录的路径>，或内联 intrinsics.fx/fy/cx/cy/"
           "image_width/image_height");
    }
  } else {
    if (inline_intrinsics || !profile.intrinsics_path.empty()) {
      profile.warnings.push_back(
          "intrinsics_status = uncalibrated：忽略已给的内参来源（不参与 PnP）");
    }
    std::ostringstream warning;
    warning
        << "intrinsics_status = uncalibrated：跳过内参校验，"
        << "camera=" << profile.camera_width << "x" << profile.camera_height
        << "，letterbox 与标称 FOV 可用；plate_px 与 PnP 不可用（缺真实内参）";
    profile.warnings.push_back(warning.str());
    if (profile.intrinsics_path.empty() && !inline_intrinsics) {
      profile.warnings.push_back(
          "intrinsics 未填（TODO）：标定完成后写内联 intrinsics.* 或 "
          "intrinsics = <相对路径>，并把 intrinsics_status 改成 calibrated");
    }
    if (!profile.lens_focal_mm.has_value()) {
      profile.warnings.push_back(
          "lens.focal_mm 未填：uncalibrated 下不给 FOV 角度，只给 letterbox");
    }
  }

  // ---- 外参来源：外部文件 或 内联，二选一 ----
  const std::string extrinsics_value = string_of("extrinsics");
  profile.extrinsics_path = resolve_relative(extrinsics_value, base_dir);
  const bool inline_extrinsics =
      any_key_present(entries, inline_extrinsics_keys());
  if (!extrinsics_value.empty() && inline_extrinsics) {
    fail(
        path, 0,
        "外参来源冲突：同时给了 extrinsics='" + extrinsics_value +
            "' 与内联 extrinsics.rvec/tvec 或 extrinsics.matrix（只保留一种）");
  }
  if (inline_extrinsics) {
    load_inline_extrinsics(profile, entries, path);
  } else if (!profile.extrinsics_path.empty()) {
    load_extrinsics_file(profile);
  } else {
    profile.warnings.push_back("extrinsics 未填（TODO）：相机系->云台系按 "
                               "identity 用，PnP 只能给相机系结果");
  }

  const std::string stem = std::filesystem::path(path).stem().string();
  if (!stem.empty() && stem != profile.name) {
    profile.warnings.push_back("vehicle.name='" + profile.name +
                               "' 与文件名 '" + stem + ".conf' 不一致");
  }

  derive_letterbox(profile);
  derive_fov(profile);
  return profile;
}

VehicleProfile load_vehicle_profile(std::string_view name,
                                    bool print_warnings) {
  VehicleProfile profile =
      load_vehicle_profile_from_file(vehicle_profile_path(name));
  if (print_warnings) {
    for (const auto &warning : profile.warnings) {
      std::cerr << "[vehicle][WARN] " << warning << "\n";
    }
  }
  return profile;
}

} // namespace diesel_vision_frontend
