/***************************************************************************************
 * Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
 *
 * onnxruntime is licensed under the Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2 at:
 *
 *     http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 *
 * See the Mulan PSL v2 for more details.
 ***************************************************************************************/

#pragma once

#include <array>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "runtime/device_context.h"

namespace dayan {

inline constexpr unsigned kYolov8nFp16MaxPipelineDepth = 8;

void VerifyYolov8nFp16Model(const std::string &path);

class DayanDeviceBuffer;

class Yolov8nFp16Runner final {
public:
  Yolov8nFp16Runner(const std::string &directory, unsigned depth);
  ~Yolov8nFp16Runner();
  uint64_t Run(const uint16_t *image, float *predictions);

private:
  struct Startup;
  struct HostSlot;
  struct DeviceSlot;
  struct DestroyStream {
    void operator()(npu_stream_t *stream) const noexcept;
  };
  unsigned AcquireSlot();
  void ReleaseSlot(unsigned index, bool success);
  uint64_t RunSlot(unsigned index, const uint16_t *image, float *predictions);

  // Host DMA memory must outlive the owned Runtime, including on errors.
  std::unique_ptr<Startup> startup_;
  std::vector<std::unique_ptr<HostSlot>> host_slots_;
  const uint32_t kernel_timeout_ms_;
  DayanRuntime runtime_;
  const unsigned depth_;
  std::unique_ptr<DayanDeviceBuffer> weights_, dfl_, spill_, raw_predictions_;
  std::vector<std::unique_ptr<DeviceSlot>> device_slots_;
  std::unique_ptr<npu_stream_t, DestroyStream> upload_, download_;
  std::mutex slots_mutex_, dma_submit_mutex_;
  std::condition_variable slot_ready_;
  std::array<bool, kYolov8nFp16MaxPipelineDepth> busy_{};
  bool failed_ = false;
};
}
