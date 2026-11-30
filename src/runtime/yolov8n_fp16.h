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

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "runtime/device_context.h"

namespace dayan {

void VerifyYolov8nFp16Model(const std::string &path);

class DayanDeviceBuffer;

class Yolov8nFp16Runner final {
public:
  Yolov8nFp16Runner(DayanRuntime &runtime, const std::string &directory, bool fused);
  ~Yolov8nFp16Runner();
  uint64_t Run(const float *image, float *predictions);

private:
  DayanRuntime &runtime_;
  bool fused_;
  std::unique_ptr<DayanDeviceBuffer> weights_, dfl_, predictions_, metrics_, seq_plan_, image_, spill_;
};
}
