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
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "device/postprocess.h"
#include "runtime/device_buffer.h"

#include <openssl/sha.h>

int yolov8n_fp16(npu_buffer_t *image, npu_buffer_t *packed, npu_buffer_t *dfl, npu_buffer_t *spill,
                 npu_buffer_t *predictions, npu_buffer_t *metrics, npu_buffer_t *detections,
                 const npu_kernel_launch_attrs_t *attrs);
bool yolov8n_pack_fp16_weights(void *packed, uint64_t bytes);

namespace dayan {
namespace {
constexpr uint32_t kImageValues = 640U * 640U * 16U;
constexpr uint32_t kPredictionValues = (8400U + 2U) * 96U;
constexpr uint32_t kTileBytes = 7979008U;
constexpr uint32_t kBiasBytes = 26368U;
constexpr uint32_t kDflBytes = 9152U;
constexpr uint32_t kReceiptWords = 70U * 8U;
constexpr uint32_t kSpillBytes = 41344000U;
constexpr uint32_t kPackedWeightBytes = kTileBytes + kBiasBytes + 163840U;
constexpr uint32_t kTimeoutMs = 10000;

uint32_t KernelTimeoutMs() {
  const char *value = std::getenv("DAYAN_YOLOV8N_TIMEOUT_MS");
  if (!value)
    return kTimeoutMs;
  uint32_t timeout = 0;
  const char *end = value + std::strlen(value);
  const auto parsed = std::from_chars(value, end, timeout);
  if (parsed.ec != std::errc{} || parsed.ptr != end || timeout == 0 || timeout > 86400000U)
    throw std::invalid_argument("DAYAN_YOLOV8N_TIMEOUT_MS must be 1..86400000");
  return timeout;
}

void Require(int status, const char *stage) {
  if (status != 0)
    throw std::runtime_error(std::string("Dayan YOLOv8n FP16: ") + stage +
                             " failed: runtime code=" + std::to_string(status));
}

// The socket Runtime's blocking wait holds its control connection during
// each RPC. Short queries leave the connection available for other streams.
// Like npu_event_wait, return the command status separately in info.status.
int WaitForPipelineEvent(npu_event_t *event, uint32_t timeout_ms, npu_event_info_t &info) {
  using Clock = std::chrono::steady_clock;
  constexpr auto poll_period = std::chrono::microseconds(200);
  const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
  for (;;) {
    const int status = npu_event_query(event, &info);
    if (status != 0)
      return status;
    switch (info.state) {
    case NPU_EVENT_COMPLETE:
    case NPU_EVENT_FAILED:
    case NPU_EVENT_CANCELLED:
      return 0;
    case NPU_EVENT_QUEUED:
    case NPU_EVENT_RUNNING:
      break;
    default:
      return -EIO;
    }
    auto next = Clock::now() + poll_period;
    if (timeout_ms != NPU_TIMEOUT_INFINITE) {
      if (Clock::now() >= deadline)
        return -ETIMEDOUT;
      if (next > deadline)
        next = deadline;
    }
    std::this_thread::sleep_until(next);
  }
}

void Finish(npu_event_t *event, bool poll, const char *stage, uint32_t timeout = kTimeoutMs) {
  if (!event)
    throw std::runtime_error("Dayan YOLOv8n FP16: missing completion event");
  npu_event_info_t info{};
  const int status = poll ? WaitForPipelineEvent(event, timeout, info)
                          : npu_event_wait(event, timeout, &info);
  const int destroyed = npu_event_destroy(event);
  Require(status, stage);
  Require(destroyed, stage);
  if (info.state != NPU_EVENT_COMPLETE || info.status != 0)
    throw std::runtime_error(std::string("Dayan YOLOv8n FP16: ") + stage +
                             " failed: device status=" + std::to_string(info.status));
}

// Leave the padding/constant lanes initialized by the caller untouched.
void PackYolov8nC16(const uint16_t *rgb, uint16_t *c16) {
  constexpr size_t kC16 = 16, kRgb = 3, kPixels = kImageValues / kC16;
  for (size_t i = 0; i < kPixels; ++i) {
    c16[kC16 * i] = rgb[kRgb * i];
    c16[kC16 * i + 1] = rgb[kRgb * i + 1];
    c16[kC16 * i + 2] = rgb[kRgb * i + 2];
  }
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


}

void VerifyYolov8nFp16Model(const std::string &path) {
  ReadArtifact(path, 16 * 1024 * 1024, "8ca623f44b3de0e5a5d612343c04e77f186715f4661bdfc3b92782ac40a3c3eb");
}

struct Yolov8nFp16Runner::Startup {
  std::vector<uint8_t> weights, dfl, zero_predictions;
};

struct Yolov8nFp16Runner::HostSlot {
  HostSlot() : input(kImageValues) {}

  std::vector<uint16_t> input;
  dayan_yolo_post::Result output{};
  alignas(64) uint64_t metrics[8]{};
};

struct Yolov8nFp16Runner::DeviceSlot {
  explicit DeviceSlot(DayanRuntime &runtime)
      : image(runtime, kImageValues * sizeof(uint16_t)),
        detections(runtime, sizeof(dayan_yolo_post::Result)),
        metrics(runtime, kReceiptWords * sizeof(uint64_t)) {}

  DayanDeviceBuffer image, detections, metrics;
};

void Yolov8nFp16Runner::DestroyStream::operator()(npu_stream_t *stream) const noexcept {
  static_cast<void>(npu_stream_destroy(stream));
}

Yolov8nFp16Runner::Yolov8nFp16Runner(const std::string &directory, unsigned depth)
    : startup_(std::make_unique<Startup>()), kernel_timeout_ms_(KernelTimeoutMs()),
      depth_(depth) {
  if (depth_ == 0 || depth_ > kYolov8nFp16MaxPipelineDepth)
    throw std::invalid_argument("Dayan YOLOv8n FP16: depth must be 1-8");
  auto &packed = startup_->weights;
  packed.resize(kPackedWeightBytes);
  ReadActiveWeights(directory, packed);
  const auto bias = ReadArtifact(directory + "/bias.bin", kBiasBytes,
                                 "da0c821261df57d726e18e8bdcdba9d5bf710f7f0b8aba44ff27b74454beeb61");
  auto &dfl = startup_->dfl;
  dfl = ReadArtifact(directory + "/dfl.bin", kDflBytes,
                     "61abf6b17cb139a554b2a181fbf40c63fa643b586784f829bd2a2033ecbce890");
  std::memcpy(packed.data() + kTileBytes, bias.data(), bias.size());
  if (!yolov8n_pack_fp16_weights(packed.data(), packed.size()))
    throw std::runtime_error("Dayan YOLOv8n FP16: weight packing failed");

  auto *compute = runtime_.stream();
  weights_ = std::make_unique<DayanDeviceBuffer>(runtime_, packed.size());
  dfl_ = std::make_unique<DayanDeviceBuffer>(runtime_, dfl.size());
  spill_ = std::make_unique<DayanDeviceBuffer>(runtime_, kSpillBytes);
  Transfer(compute, false, true, weights_->Get(), packed.data(), packed.size(), "upload weights");
  Transfer(compute, false, true, dfl_->Get(), dfl.data(), dfl.size(), "upload constants");
  // The single compute stream owns the raw predictions; they are never downloaded.
  startup_->zero_predictions.resize(kPredictionValues * sizeof(float));
  raw_predictions_ = std::make_unique<DayanDeviceBuffer>(runtime_, startup_->zero_predictions.size());
  Transfer(compute, false, true, raw_predictions_->Get(), startup_->zero_predictions.data(),
           startup_->zero_predictions.size(), "clear prediction scratch");
  for (unsigned i = 0; i < depth_; ++i) {
    host_slots_.push_back(std::make_unique<HostSlot>());
    device_slots_.push_back(std::make_unique<DeviceSlot>(runtime_));
    auto &host = *host_slots_.back();
    for (size_t pixel = 0; pixel < host.input.size(); pixel += 16)
      host.input[pixel + 3] = host.input[pixel + 4] = 0x3c00U;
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

uint64_t Yolov8nFp16Runner::Run(const uint16_t *image, float *predictions) {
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

uint64_t Yolov8nFp16Runner::RunSlot(unsigned index, const uint16_t *image, float *predictions) {
  auto &host = *host_slots_[index];
  auto &device = *device_slots_[index];
  PackYolov8nC16(image, host.input.data());

  auto *compute = runtime_.stream();
  const bool pipeline = depth_ > 1;
  Transfer(pipeline ? upload_.get() : compute, pipeline, true, device.image.Get(), host.input.data(),
           host.input.size() * sizeof(uint16_t), "upload image", &dma_submit_mutex_);
  npu_event_t *event = nullptr;
  npu_kernel_launch_attrs_t attrs{};
  npu_kernel_launch_attrs_init(&attrs, runtime_.context(), compute, "yolov8n_fp16");
  attrs.config.task_dim = NPUTaskDim3{1, 1, 1};
  attrs.config.task_mode = NPUTaskMode::kSingleCore;
  attrs.timeout_ms = kernel_timeout_ms_;
  if (pipeline) {
    attrs.flags = NPU_KERNEL_LAUNCH_ASYNC;
    attrs.event_out = &event;
  }
  // One compute stream serializes kernels so all slots can share one spill arena.
  const int status =
      yolov8n_fp16(device.image.Get(), weights_->Get(), dfl_->Get(), spill_->Get(),
                   raw_predictions_->Get(), device.metrics.Get(), device.detections.Get(), &attrs);
  Require(status, "launch network");
  if (pipeline)
    Finish(event, true, "wait for network", kernel_timeout_ms_);

  auto *download = pipeline ? download_.get() : compute;
  Transfer(download, pipeline, false, device.metrics.Get(), host.metrics, sizeof(host.metrics),
           "read completion", &dma_submit_mutex_);
  if (host.metrics[0] != 1U)
    throw std::runtime_error("Dayan YOLOv8n FP16: executor refused graph, diagnostic=" +
                             std::to_string(host.metrics[2]) + "/" + std::to_string(host.metrics[4]));
  Transfer(download, pipeline, false, device.detections.Get(), &host.output,
           sizeof(host.output), "download detections", &dma_submit_mutex_);
  if (!dayan_yolo_post::copy_detections(host.output, predictions))
    throw std::runtime_error("Dayan YOLOv8n FP16: invalid device detections");
  return host.metrics[1];
}

uint64_t DeviceContext::RunYolov8nFp16(const uint16_t *image, float *predictions, const std::string &directory,
                                       unsigned pipeline_depth) {
  std::shared_ptr<Yolov8nFp16Runner> runner;
  {
    std::lock_guard lock(mutex_);
    if (!yolov8n_fp16_ || yolov8n_directory_ != directory ||
        yolov8n_pipeline_depth_ != pipeline_depth) {
      yolov8n_fp16_ = std::make_shared<Yolov8nFp16Runner>(directory, pipeline_depth);
      yolov8n_directory_ = directory;
      yolov8n_pipeline_depth_ = pipeline_depth;
    }
    runner = yolov8n_fp16_;
  }
  return runner->Run(image, predictions);
}
} // namespace dayan
