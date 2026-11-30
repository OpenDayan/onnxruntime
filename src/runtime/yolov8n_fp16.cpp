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

void Transfer(DayanRuntime &runtime, bool up, npu_buffer_t *buffer, void *host, size_t bytes,
              const char *stage) {
  npu_event_t *event = nullptr;
  if (up)
    Require(npu_memcpy_h2d_async(runtime.stream(), buffer, 0, host, bytes, &event), stage);
  else
    Require(npu_memcpy_d2h_async(runtime.stream(), host, buffer, 0, bytes, &event), stage);
  npu_event_info_t info{};

  const int status = npu_event_wait(event, kTimeoutMs, &info);

  const int destroyed = npu_event_destroy(event);
  Require(status, stage);
  Require(destroyed, stage);
  if (info.status < 0)
    throw std::runtime_error(std::string("Dayan YOLOv8n FP16: ") + stage +
                             " failed: device status=" + std::to_string(info.status));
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

Yolov8nFp16Runner::Yolov8nFp16Runner(DayanRuntime &runtime, const std::string &directory, bool fused)
    : runtime_(runtime), fused_(fused) {
  const auto make = [&](size_t bytes) { return std::make_unique<DayanDeviceBuffer>(runtime_, bytes); };
  std::vector<uint8_t> packed(fused_ ? kFusedWeightBytes : kTileBytes + kBiasBytes);
  ReadActiveWeights(directory, packed);
  const auto bias = ReadArtifact(directory + "/bias.bin", kBiasBytes,
                                 "da0c821261df57d726e18e8bdcdba9d5bf710f7f0b8aba44ff27b74454beeb61");
  auto dfl = ReadArtifact(directory + "/dfl.bin", kDflBytes,
                          "61abf6b17cb139a554b2a181fbf40c63fa643b586784f829bd2a2033ecbce890");
  std::memcpy(packed.data() + kTileBytes, bias.data(), bias.size());
  if (fused_ && !yolov8n_pack_fused_weights(packed.data(), packed.size()))
    throw std::runtime_error("Dayan YOLOv8n FP16: fused weight packing failed");
  if (!fused_) {
    auto plan = std::make_unique<SeqPlan>();
    if (!yolov8n_make_plan(plan.get()))
      throw std::runtime_error("Dayan YOLOv8n FP16: invalid built-in device plan");
    seq_plan_ = make(sizeof(SeqPlan));
    Transfer(runtime_, true, seq_plan_->Get(), plan.get(), sizeof(SeqPlan), "upload plan");
  }

  weights_ = make(packed.size());
  dfl_ = make(dfl.size());
  predictions_ = make(kPredictionValues * sizeof(float));
  metrics_ = make(kReceiptWords * sizeof(uint64_t));
  image_ = make(kImageValues * sizeof(uint16_t));
  spill_ = make(fused_ ? kFusedSpillBytes : kSeqSpillBytes);
  Transfer(runtime_, true, weights_->Get(), packed.data(), packed.size(), "upload weights");
  Transfer(runtime_, true, dfl_->Get(), dfl.data(), dfl.size(), "upload constants");
  std::vector<float> zero(kPredictionValues);
  Transfer(runtime_, true, predictions_->Get(), zero.data(), zero.size() * sizeof(float), "clear output");
}

Yolov8nFp16Runner::~Yolov8nFp16Runner() = default;

uint64_t Yolov8nFp16Runner::Run(const float *image, float *predictions) {
  std::vector<uint16_t> rows(kImageValues, 0);
  constexpr uint32_t pixels = kWidth * kWidth;
  for (uint32_t i = 0; i < pixels; ++i) {
    for (uint32_t c = 0; c < 3U; ++c)
      rows[16U * i + c] = HalfOf(image[c * pixels + i]);
    if (fused_)
      rows[16U * i + 3U] = rows[16U * i + 4U] = 0x3c00U;
  }
  Transfer(runtime_, true, image_->Get(), rows.data(), rows.size() * sizeof(uint16_t), "upload image");
  npu_kernel_launch_attrs_t attrs{};
  npu_kernel_launch_attrs_init(&attrs, runtime_.context(), runtime_.stream(),
                               fused_ ? "yolov8n_fused" : "yolov8n_seq");
  attrs.config.task_dim = NPUTaskDim3{1, 1, 1};
  attrs.config.task_mode = NPUTaskMode::kSingleCore;
  attrs.timeout_ms = kTimeoutMs;
  const int status =
      fused_ ? yolov8n_fused(image_->Get(), weights_->Get(), dfl_->Get(), spill_->Get(), predictions_->Get(),
                            metrics_->Get(), &attrs)
             : yolov8n_seq(seq_plan_->Get(), image_->Get(), weights_->Get(), dfl_->Get(), spill_->Get(),
                          predictions_->Get(), metrics_->Get(), &attrs);
  Require(status, "launch network");

  alignas(64) uint64_t metrics[8]{};
  Transfer(runtime_, false, metrics_->Get(), metrics, sizeof(metrics), "read completion");
  if (metrics[0] != 1U)
    throw std::runtime_error("Dayan YOLOv8n FP16: executor refused graph, diagnostic=" +
                             std::to_string(metrics[2]) + "/" + std::to_string(metrics[4]));

  std::vector<float> rows_back(kPredictionValues);
  Transfer(runtime_, false, predictions_->Get(), rows_back.data(), rows_back.size() * sizeof(float),
           "the predictions' download");
  const float *row = rows_back.data() + 96;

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
  return metrics[1];
}

uint64_t DeviceContext::RunYolov8nFp16(const float *image, float *predictions, const std::string &directory,
                                       bool fused) {
  std::lock_guard lock(mutex_);
  if (!yolov8n_fp16_ || yolov8n_directory_ != directory || yolov8n_fused_ != fused) {
    yolov8n_fp16_.reset();
    yolov8n_fp16_ = std::make_unique<Yolov8nFp16Runner>(runtime_, directory, fused);
    yolov8n_directory_ = directory;
    yolov8n_fused_ = fused;
  }
  return yolov8n_fp16_->Run(image, predictions);
}
}
