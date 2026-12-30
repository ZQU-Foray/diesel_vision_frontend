// 兵种档案的小工具：把 config/vehicles/*.conf
// 解析后的相机/内参/派生量打印出来。
// 用途：换相机、换内参、标定完成后先在这里看数，再进相机调试入口。
// 不打开相机、不发控制。
#include "diesel_vision_frontend/common/vehicle_profile.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>
#include <vector>

namespace {

void usage() {
  std::cout
      << "用法: diesel_vision_frontend_vehicle_profile [--vehicle NAME ...] "
         "[--dir VEHICLE_DIR] [--distance-m D]\n"
         "  不给 --vehicle 时依次打印 standard3 / hero / sentry。\n"
         "  --dir 覆盖配置目录（等价于环境变量 DIESEL_VEHICLE_DIR）。\n"
         "  只读配置，不打开相机、不发控制。\n";
}

} // namespace

int main(int argc, char **argv) {
  std::vector<std::string> names;
  double distance_m = 2.0;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--help" || arg == "-h") {
        usage();
        return 0;
      }
      if (i + 1 >= argc) {
        std::cerr << "missing value for " << arg << "\n";
        return 2;
      }
      const std::string value = argv[++i];
      if (arg == "--vehicle") {
        names.push_back(value);
      } else if (arg == "--dir") {
        setenv("DIESEL_VEHICLE_DIR", value.c_str(), 1);
      } else if (arg == "--distance-m") {
        distance_m = std::stod(value);
      } else {
        std::cerr << "unknown option " << arg << "\n";
        return 2;
      }
    }
  } catch (const std::exception &error) {
    std::cerr << "参数错误: " << error.what() << "\n";
    return 2;
  }
  if (!(distance_m > 0.0)) {
    std::cerr << "--distance-m 必须为正\n";
    return 2;
  }
  if (names.empty()) {
    names = {"standard3", "hero", "sentry"};
  }

  std::cout << "vehicle dir: " << diesel_vision_frontend::vehicle_profile_dir()
            << "\n";
  int failures = 0;
  for (const auto &name : names) {
    std::cout << "========================================================\n";
    try {
      const auto profile = diesel_vision_frontend::load_vehicle_profile(
          name, /*print_warnings=*/false);
      std::cout << profile.describe();
      if (const auto plate_px = profile.plate_px(distance_m)) {
        std::cout << "  plate_px@" << distance_m << "m=" << *plate_px << "\n";
      } else {
        std::cout << "  plate_px@" << distance_m
                  << "m=n/a（uncalibrated，缺真实内参）\n";
      }
      if (!profile.warnings.empty()) {
        std::cout << "  warnings:\n";
        for (const auto &warning : profile.warnings) {
          std::cout << "    - " << warning << "\n";
        }
      }
    } catch (const std::exception &error) {
      ++failures;
      std::cout << "  ERROR: " << error.what() << "\n";
    }
  }
  return failures == 0 ? 0 : 1;
}
