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

#include "runtime/yolov8n_fp16.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include "runtime/device_buffer.h"

#include <utility>

#include "yolov8n_executor.h"
#include "yolov8n_host_wait.h"

#include <openssl/sha.h>

namespace dayan {
namespace {
using namespace dayan_yolo;
constexpr uint32_t kTimeoutMs = 10000;
constexpr uint32_t kWidth = 640U, kPositions = 8400U;

void Require(int status, const char *stage) {
  if (status != 0)
    throw std::runtime_error(std::string("Dayan YOLOv8n FP16: ") + stage +
                             " failed: runtime code=" + std::to_string(status));
}

void Finish(npu_event_t *event, bool poll, const char *stage) {
  if (!event)
    throw std::runtime_error("Dayan YOLOv8n FP16: missing completion event");
  npu_event_info_t info{};
  const int status = poll ? wait_event_for_pipeline(event, kTimeoutMs, info)
                          : npu_event_wait(event, kTimeoutMs, &info);
  const int destroyed = npu_event_destroy(event);
  Require(status, stage);
  Require(destroyed, stage);
  if (info.state != NPU_EVENT_COMPLETE || info.status != 0)
    throw std::runtime_error(std::string("Dayan YOLOv8n FP16: ") + stage +
                             " failed: device status=" + std::to_string(info.status));
}

void Transfer(npu_stream_t *stream, bool poll, bool up, npu_buffer_t *buffer, void *host,
              size_t bytes, const char *stage, std::mutex *submit_mutex = nullptr) {
  npu_event_t *event = nullptr;
  const auto submit = [&] {
    return up ? npu_memcpy_h2d_async(stream, buffer, 0, host, bytes, &event)
              : npu_memcpy_d2h_async(stream, host, buffer, 0, bytes, &event);
  };
  if (submit_mutex) {
    // Keep server stream order and the Runtime's local DMA job order consistent.
    // Do not hold this lock while waiting for completion.
    std::lock_guard lock(*submit_mutex);
    Require(submit(), stage);
  } else {
    Require(submit(), stage);
  }
  Finish(event, poll, stage);
}

std::string Sha256(const std::vector<uint8_t> &data) {
  unsigned char digest[SHA256_DIGEST_LENGTH];
  if (SHA256(data.data(), data.size(), digest) == nullptr)
    throw std::runtime_error("Dayan YOLOv8n FP16: SHA-256 failed");
  constexpr char kHex[] = "0123456789abcdef";
  std::string hex;
  for (auto byte : digest) {
    hex.push_back(kHex[byte >> 4]);
    hex.push_back(kHex[byte & 15]);
  }
  return hex;
}

std::vector<uint8_t> ReadArtifact(const std::string &path, uint64_t limit, const char *expected) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  const auto bytes = file.tellg();
  if (bytes <= 0 || static_cast<uint64_t>(bytes) > limit)
    throw std::runtime_error("Dayan YOLOv8n FP16: invalid artifact size: " + path);
  std::vector<uint8_t> data(static_cast<size_t>(bytes));
  if (!file.seekg(0).read(reinterpret_cast<char *>(data.data()), data.size()) || Sha256(data) != expected)
    throw std::runtime_error("Dayan YOLOv8n FP16: unrecognized artifact: " + path);
  return data;
}

void ReadActiveWeights(const std::string &dir, std::vector<uint8_t> &out) {
  std::ifstream input(dir + "/bt.bin", std::ios::binary);
  std::vector<uint8_t> tiles(kTileBytes);
  if (!input.read(reinterpret_cast<char *>(tiles.data()), tiles.size()) ||
      Sha256(tiles) != "a5c176ef9a13acf3fe0b8b2f86f8edb4c971dd5462f58c4cba849a3951b0bced")
    throw std::runtime_error("Dayan YOLOv8n FP16: unrecognized weight tiles in " + dir);
  std::memcpy(out.data(), tiles.data(), tiles.size());
}

uint16_t HalfOf(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, 4);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
  const int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xffU) - 127;
  const uint32_t mantissa = bits & 0x7fffffU;
  if (exponent == 128)
    return static_cast<uint16_t>(sign | 0x7c00U | (mantissa ? 0x200U : 0U));
  if (exponent > 15)
    return static_cast<uint16_t>(sign | 0x7c00U);

  const auto round = [](uint32_t kept, uint32_t rest, uint32_t half) {
    return kept + ((rest > half || (rest == half && (kept & 1U))) ? 1U : 0U);
  };
  if (exponent >= -14) {
    const uint32_t significand = 0x800000U | mantissa;
    const uint32_t kept = round(significand >> 13, significand & 0x1fffU, 0x1000U);
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(exponent + 14) + (kept >> 10)) << 10) |
                                 (kept & 0x3ffU));
  }
  if (exponent < -25)
    return sign;

  const uint32_t shift = static_cast<uint32_t>(-exponent - 1);
  const uint32_t kept = 0x800000U | mantissa;
  return static_cast<uint16_t>(sign | round(kept >> shift, kept & ((1U << shift) - 1U), 1U << (shift - 1)));
}
}

void VerifyYolov8nFp16Model(const std::string &path) {
  ReadArtifact(path, 16 * 1024 * 1024, "14f117a97ae8ba7465ca55dc9d2838ec51afdb5943e491ac70b56263324f1c34");
}

struct Yolov8nFp16Runner::Startup {
  std::vector<uint8_t> weights, dfl;
  std::unique_ptr<SeqPlan> plan;
};

struct Yolov8nFp16Runner::HostSlot {
  HostSlot() : input(kImageValues), output(kPredictionValues) {}

  std::vector<uint16_t> input;
  std::vector<float> output;
  alignas(64) uint64_t metrics[8]{};
};

struct Yolov8nFp16Runner::DeviceSlot {
  explicit DeviceSlot(DayanRuntime &runtime)
      : image(runtime, kImageValues * sizeof(uint16_t)),
        predictions(runtime, kPredictionValues * sizeof(float)),
        metrics(runtime, kReceiptWords * sizeof(uint64_t)) {}

  DayanDeviceBuffer image, predictions, metrics;
};

void Yolov8nFp16Runner::DestroyStream::operator()(npu_stream_t *stream) const noexcept {
  static_cast<void>(npu_stream_destroy(stream));
}

Yolov8nFp16Runner::Yolov8nFp16Runner(const std::string &directory, bool fused, unsigned depth)
    : startup_(std::make_unique<Startup>()), fused_(fused), depth_(depth) {
  if (depth_ == 0 || depth_ > kYolov8nFp16MaxPipelineDepth || (!fused_ && depth_ != 1))
    throw std::invalid_argument("Dayan YOLOv8n FP16: depth must be 1-8 (seq requires 1)");
  auto &packed = startup_->weights;
  packed.resize(fused_ ? kFusedWeightBytes : kTileBytes + kBiasBytes);
  ReadActiveWeights(directory, packed);
  const auto bias = ReadArtifact(directory + "/bias.bin", kBiasBytes,
                                 "da0c821261df57d726e18e8bdcdba9d5bf710f7f0b8aba44ff27b74454beeb61");
  auto &dfl = startup_->dfl;
  dfl = ReadArtifact(directory + "/dfl.bin", kDflBytes,
                     "61abf6b17cb139a554b2a181fbf40c63fa643b586784f829bd2a2033ecbce890");
  std::memcpy(packed.data() + kTileBytes, bias.data(), bias.size());
  if (fused_ && !yolov8n_pack_fused_weights(packed.data(), packed.size()))
    throw std::runtime_error("Dayan YOLOv8n FP16: fused weight packing failed");

  auto *compute = runtime_.stream();
  if (!fused_) {
    startup_->plan = std::make_unique<SeqPlan>();
    if (!yolov8n_make_plan(startup_->plan.get()))
      throw std::runtime_error("Dayan YOLOv8n FP16: invalid built-in device plan");
    seq_plan_ = std::make_unique<DayanDeviceBuffer>(runtime_, sizeof(SeqPlan));
    Transfer(compute, false, true, seq_plan_->Get(), startup_->plan.get(), sizeof(SeqPlan), "upload plan");
  }
  weights_ = std::make_unique<DayanDeviceBuffer>(runtime_, packed.size());
  dfl_ = std::make_unique<DayanDeviceBuffer>(runtime_, dfl.size());
  spill_ = std::make_unique<DayanDeviceBuffer>(runtime_, fused_ ? kFusedSpillBytes : kSeqSpillBytes);
  Transfer(compute, false, true, weights_->Get(), packed.data(), packed.size(), "upload weights");
  Transfer(compute, false, true, dfl_->Get(), dfl.data(), dfl.size(), "upload constants");
  for (unsigned i = 0; i < depth_; ++i) {
    host_slots_.push_back(std::make_unique<HostSlot>());
    device_slots_.push_back(std::make_unique<DeviceSlot>(runtime_));
    auto &host = *host_slots_.back();
    if (fused_)
      for (size_t pixel = 0; pixel < host.input.size(); pixel += 16)
        host.input[pixel + 3] = host.input[pixel + 4] = 0x3c00U;
    Transfer(compute, false, true, device_slots_.back()->predictions.Get(), host.output.data(),
             host.output.size() * sizeof(float), "clear output");
  }
  if (depth_ > 1) {
    npu_stream_t *stream = nullptr;
    Require(npu_stream_create(runtime_.context(), nullptr, &stream), "create upload stream");
    upload_.reset(stream);
    Require(npu_stream_create(runtime_.context(), nullptr, &stream), "create download stream");
    download_.reset(stream);
  }
  startup_.reset();
}

Yolov8nFp16Runner::~Yolov8nFp16Runner() = default;

unsigned Yolov8nFp16Runner::AcquireSlot() {
  std::unique_lock lock(slots_mutex_);
  const auto end = busy_.begin() + depth_;
  slot_ready_.wait(lock, [&] { return failed_ || std::find(busy_.begin(), end, false) != end; });
  if (failed_)
    throw std::runtime_error("Dayan YOLOv8n FP16: prior execution failed; recreate the session");
  auto slot = std::find(busy_.begin(), end, false);
  *slot = true;
  return static_cast<unsigned>(slot - busy_.begin());
}

void Yolov8nFp16Runner::ReleaseSlot(unsigned index, bool success) {
  {
    std::lock_guard lock(slots_mutex_);
    // A timeout may leave DMA in flight. Never reuse the failed slot.
    if (success)
      busy_[index] = false;
    else
      failed_ = true;
  }
  if (success)
    slot_ready_.notify_one();
  else
    slot_ready_.notify_all();
}

uint64_t Yolov8nFp16Runner::Run(const float *image, float *predictions) {
  const unsigned index = AcquireSlot();
  try {
    const auto cycles = RunSlot(index, image, predictions);
    ReleaseSlot(index, true);
    return cycles;
  } catch (...) {
    ReleaseSlot(index, false);
    throw;
  }
}

uint64_t Yolov8nFp16Runner::RunSlot(unsigned index, const float *image, float *predictions) {
  auto &host = *host_slots_[index];
  auto &device = *device_slots_[index];
  constexpr uint32_t pixels = kWidth * kWidth;
  for (uint32_t i = 0; i < pixels; ++i)
    for (uint32_t c = 0; c < 3U; ++c)
      host.input[16U * i + c] = HalfOf(image[c * pixels + i]);

  auto *compute = runtime_.stream();
  const bool pipeline = depth_ > 1;
  Transfer(pipeline ? upload_.get() : compute, pipeline, true, device.image.Get(), host.input.data(),
           host.input.size() * sizeof(uint16_t), "upload image", &dma_submit_mutex_);
  npu_event_t *event = nullptr;
  npu_kernel_launch_attrs_t attrs{};
  npu_kernel_launch_attrs_init(&attrs, runtime_.context(), compute, fused_ ? "yolov8n_fused" : "yolov8n_seq");
  attrs.config.task_dim = NPUTaskDim3{1, 1, 1};
  attrs.config.task_mode = NPUTaskMode::kSingleCore;
  attrs.timeout_ms = kTimeoutMs;
  if (pipeline) {
    attrs.flags = NPU_KERNEL_LAUNCH_ASYNC;
    attrs.event_out = &event;
  }
  // One compute stream serializes kernels so all slots can share one spill arena.
  const int status = fused_
      ? yolov8n_fused(device.image.Get(), weights_->Get(), dfl_->Get(), spill_->Get(),
                      device.predictions.Get(), device.metrics.Get(), &attrs)
      : yolov8n_seq(seq_plan_->Get(), device.image.Get(), weights_->Get(), dfl_->Get(), spill_->Get(),
                    device.predictions.Get(), device.metrics.Get(), &attrs);
  Require(status, "launch network");
  if (pipeline)
    Finish(event, true, "wait for network");

  auto *download = pipeline ? download_.get() : compute;
  Transfer(download, pipeline, false, device.metrics.Get(), host.metrics, sizeof(host.metrics),
           "read completion", &dma_submit_mutex_);
  if (host.metrics[0] != 1U)
    throw std::runtime_error("Dayan YOLOv8n FP16: executor refused graph, diagnostic=" +
                             std::to_string(host.metrics[2]) + "/" + std::to_string(host.metrics[4]));
  Transfer(download, pipeline, false, device.predictions.Get(), host.output.data(),
           host.output.size() * sizeof(float), "download predictions", &dma_submit_mutex_);
  const float *row = host.output.data() + 96;

  for (uint32_t i = 0; i < kPositions; ++i) {
    const float *p = row + i * 96;
    const float x = p[0], y = p[1], half_w = 0.5f * p[2], half_h = 0.5f * p[3];
    predictions[i] = x - half_w;
    predictions[kPositions + i] = y - half_h;
    predictions[2 * kPositions + i] = x + half_w;
    predictions[3 * kPositions + i] = y + half_h;
  }
  for (uint32_t c = 4; c < 84; ++c)
    for (uint32_t i = 0; i < kPositions; ++i)
      predictions[c * kPositions + i] = row[i * 96 + c + 12];
  return host.metrics[1];
}

uint64_t DeviceContext::RunYolov8nFp16(const float *image, float *predictions, const std::string &directory,
                                       bool fused, unsigned pipeline_depth) {
  std::shared_ptr<Yolov8nFp16Runner> runner;
  {
    std::lock_guard lock(mutex_);
    if (!yolov8n_fp16_ || yolov8n_directory_ != directory || yolov8n_fused_ != fused ||
        yolov8n_pipeline_depth_ != pipeline_depth) {
      yolov8n_fp16_ = std::make_shared<Yolov8nFp16Runner>(directory, fused, pipeline_depth);
      yolov8n_directory_ = directory;
      yolov8n_fused_ = fused;
      yolov8n_pipeline_depth_ = pipeline_depth;
    }
    runner = yolov8n_fp16_;
  }
  return runner->Run(image, predictions);
}
} // namespace dayan
