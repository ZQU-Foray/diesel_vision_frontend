#ifndef DIESEL_VISION_TOOLS_MVS_CAMERA_HPP
#define DIESEL_VISION_TOOLS_MVS_CAMERA_HPP

// 海康 MVS 取图的最小封装，仅供 tools/ 下的可选调试入口使用。
// 刻意不放进库：生产视觉库不依赖 MVS（见 CMakeLists 的注释）。
#include <MvCameraControl.h>
#include <opencv2/core.hpp>

#include <cstdint>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace diesel_vision_tools {

inline void check_mvs(int status, const char *action) {
  if (status != MV_OK) {
    std::ostringstream out;
    out << action << " failed: MVS error 0x" << std::hex
        << static_cast<unsigned int>(status);
    throw std::runtime_error(out.str());
  }
}

/// 相机参数：全部来自兵种档案（config/vehicles/<name>.conf）。
/// 0 = 未填/自动 = 保持相机当前值（Q-14 之前的行为）。
struct CameraSettings {
  int width = 0;
  int height = 0;
  double exposure_us = 0.0;
  double gain = 0.0;
  int binning = 0; ///< 0=关；2=2×2 像素合并（分辨率减半、视场不变、信噪比↑）
};

/// 打开一台海康相机取 BGR 帧。独占访问；默认不改曝光/增益/分辨率/触发模式，
/// 只有显式给了非零 CameraSettings 才下发，失败只警告不中断取流。
class MvsCamera {
public:
  explicit MvsCamera(int index,
                     const CameraSettings &settings = CameraSettings{}) {
    try {
      check_mvs(MV_CC_Initialize(), "SDK initialize");
      initialized_ = true;
      MV_CC_DEVICE_INFO_LIST devices{};
      check_mvs(MV_CC_EnumDevices(MV_GIGE_DEVICE | MV_USB_DEVICE, &devices),
                "camera enumeration");
      if (static_cast<unsigned int>(index) >= devices.nDeviceNum) {
        throw std::runtime_error("camera index out of range; discovered " +
                                 std::to_string(devices.nDeviceNum));
      }
      check_mvs(MV_CC_CreateHandle(&handle_, devices.pDeviceInfo[index]),
                "create camera handle");
      check_mvs(MV_CC_OpenDevice(handle_, MV_ACCESS_Exclusive, 0),
                "open camera (close MVS preview if it owns the camera)");
      opened_ = true;
      // 某些 MVS 设备/SDK 不支持该策略；保持默认取流仍可安全调试。
      const int strategy_status =
          MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly);
      if (strategy_status != MV_OK) {
        std::cerr
            << "Latest-frame strategy unsupported; using camera SDK default\n";
      }
      apply_settings(settings);
      check_mvs(MV_CC_StartGrabbing(handle_),
                "start grabbing (check trigger mode)");
      grabbing_ = true;
    } catch (...) {
      cleanup();
      throw;
    }
  }
  MvsCamera(const MvsCamera &) = delete;
  MvsCamera &operator=(const MvsCamera &) = delete;
  ~MvsCamera() { cleanup(); }

  /// @param timeout_ms 取帧超时；实时控制回路里要传小值，别把发送节奏卡住
  /// @note 返回的 image 是**本对象内部缓冲的视图**，下一次 read() 会覆盖它。
  ///       需要跨帧保留图像请自行 clone()（评审 P2-5：避免每帧分配 + clone）。
  bool read(cv::Mat &image, unsigned int &frame_number,
            unsigned int timeout_ms = 500) {
    MV_FRAME_OUT frame{};
    const int status = MV_CC_GetImageBuffer(handle_, &frame, timeout_ms);
    if (status != MV_OK)
      return false;
    try {
      const auto &info = frame.stFrameInfo;
      if (!frame.pBufAddr || info.nWidth == 0 || info.nHeight == 0 ||
          info.nWidth > 8192 || info.nHeight > 8192) {
        throw std::runtime_error("invalid camera frame size or buffer");
      }
      // 复用成员缓冲：分辨率不变时不再逐帧分配；返回视图而非 clone。
      const std::size_t needed =
          static_cast<std::size_t>(info.nWidth) * info.nHeight * 3;
      if (bgr_buffer_.size() != needed) {
        bgr_buffer_.resize(needed);
      }
      MV_CC_PIXEL_CONVERT_PARAM_EX convert{};
      convert.nWidth = info.nWidth;
      convert.nHeight = info.nHeight;
      convert.enSrcPixelType = info.enPixelType;
      convert.pSrcData = frame.pBufAddr;
      convert.nSrcDataLen = info.nFrameLen;
      convert.enDstPixelType = PixelType_Gvsp_BGR8_Packed;
      convert.pDstBuffer = bgr_buffer_.data();
      convert.nDstBufferSize = static_cast<unsigned int>(bgr_buffer_.size());
      check_mvs(MV_CC_ConvertPixelTypeEx(handle_, &convert),
                "convert camera frame to BGR");
      image =
          cv::Mat(static_cast<int>(info.nHeight), static_cast<int>(info.nWidth),
                  CV_8UC3, bgr_buffer_.data());
      frame_number = info.nFrameNum;
    } catch (...) {
      MV_CC_FreeImageBuffer(handle_, &frame);
      throw;
    }
    check_mvs(MV_CC_FreeImageBuffer(handle_, &frame), "release camera frame");
    return true;
  }

private:
  std::vector<unsigned char> bgr_buffer_; ///< 逐帧复用，避免热路径反复分配

  /// 只下发档案里填了实数的项；0 表示「自动/未定」= 不动相机。
  void apply_settings(const CameraSettings &settings) {
    // binning 必须在 Width/Height 之前设：合并后传感器可用宽高才变成一半。
    // 设了 binning 就不再强写 Width/Height（那是原生尺寸，合并后会超界失败），
    // 让传感器自动输出合并后的分辨率（如 1440×1080 → 720×540，视场不变）。
    // 实测：MV-CS016-10UC 不支持 Binning/Decimation（节点 rc=0x80000109），
    // 此处会下发失败并保持原生采样；本开关只对支持 binning 的机型生效。
    if (settings.binning > 0) {
      const int bh =
          MV_CC_SetIntValueEx(handle_, "BinningHorizontal", settings.binning);
      const int bv =
          MV_CC_SetIntValueEx(handle_, "BinningVertical", settings.binning);
      if (bh != MV_OK || bv != MV_OK) {
        std::cerr << "binning " << settings.binning
                  << " 下发失败（相机可能不支持）；"
                  << "保持当前采样\n";
      }
    } else if (settings.width > 0 && settings.height > 0) {
      // 改 ROI 前先把偏移清零，否则宽高可能超出可用范围。
      const int width_status =
          MV_CC_SetIntValueEx(handle_, "Width", settings.width);
      const int height_status =
          MV_CC_SetIntValueEx(handle_, "Height", settings.height);
      if (width_status != MV_OK || height_status != MV_OK) {
        std::cerr << "相机分辨率 " << settings.width << "x" << settings.height
                  << " 下发失败（SDK 默认值保持不变）；用 MVS 客户端核对 ROI"
                  << "\n";
      }
    }
    if (settings.exposure_us > 0.0) {
      // 先关自动曝光，否则 ExposureTime 会被固件覆盖。
      MV_CC_SetEnumValue(handle_, "ExposureAuto", 0);
      if (MV_CC_SetFloatValue(handle_, "ExposureTime",
                              static_cast<float>(settings.exposure_us)) !=
          MV_OK) {
        std::cerr << "曝光 " << settings.exposure_us
                  << "us 下发失败（保持相机当前值）\n";
      }
    }
    if (settings.gain > 0.0) {
      MV_CC_SetEnumValue(handle_, "GainAuto", 0);
      if (MV_CC_SetFloatValue(handle_, "Gain",
                              static_cast<float>(settings.gain)) != MV_OK) {
        std::cerr << "增益 " << settings.gain
                  << " 下发失败（保持相机当前值）\n";
      }
    }
  }

  void cleanup() {
    if (grabbing_)
      MV_CC_StopGrabbing(handle_);
    if (opened_)
      MV_CC_CloseDevice(handle_);
    if (handle_)
      MV_CC_DestroyHandle(handle_);
    if (initialized_)
      MV_CC_Finalize();
    grabbing_ = false;
    opened_ = false;
    handle_ = nullptr;
    initialized_ = false;
  }
  void *handle_ = nullptr;
  bool initialized_ = false;
  bool opened_ = false;
  bool grabbing_ = false;
};

} // namespace diesel_vision_tools

#endif // DIESEL_VISION_TOOLS_MVS_CAMERA_HPP