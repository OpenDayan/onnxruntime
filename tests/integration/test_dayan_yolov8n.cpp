/***************************************************************************************
 * Copyright (c) 2026 Institute of Computing Technology, Chinese Academy of Sciences
 *
 * onnxruntime is licensed under the Mulan PSL v2.
 * You can use this software according to the terms and conditions of the Mulan PSL v2.
 * You may obtain a copy of Mulan PSL v2 at:
 *
 *     http://license.coscl.org.cn/MulanPSL2
 *
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
 * EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
 * MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 *
 * See the Mulan PSL v2 for more details.
***************************************************************************************/

#include "onnxruntime_cxx_api.h"

#include <gdk-pixbuf/gdk-pixbuf.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace {

constexpr const char *kRegistrationName = "DayanExecutionProvider.virtual";
constexpr const char *kEpName = "DayanExecutionProvider";

struct Options {
  std::string model;
  std::string plugin;

  std::string yolov8n_fp16_dir;
  size_t yolov8n_pipeline_depth = 1;
  std::optional<size_t> frames;
  bool pipeline_check = false;
  bool verify = false;
  std::optional<float> verify_iou;
  std::filesystem::path image;
  std::filesystem::path image_dir;
  std::filesystem::path results_json;
  std::filesystem::path metadata_json;
  bool cpu_only = false;
};

size_t ParsePositive(const std::string &value, const std::string &option) {
  size_t number = 0;
  const char *end = value.data() + value.size();
  const auto result = std::from_chars(value.data(), end, number);
  if (result.ec != std::errc{} || result.ptr != end || number == 0)
    throw std::invalid_argument(option + " requires a positive integer");
  return number;
}

Options Parse(int argc, char **argv) {
  Options result;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--model" && index + 1 < argc)
      result.model = argv[++index];
    else if (argument == "--plugin" && index + 1 < argc)
      result.plugin = argv[++index];
    else if (argument == "--yolov8n-fp16-dir" && index + 1 < argc)
      result.yolov8n_fp16_dir = argv[++index];
    else if (argument == "--yolov8n-pipeline-depth" && index + 1 < argc)
      result.yolov8n_pipeline_depth = ParsePositive(argv[++index], argument);
    else if (argument == "--frames" && index + 1 < argc)
      result.frames = ParsePositive(argv[++index], argument);
    else if (argument == "--pipeline-check")
      result.pipeline_check = true;
    else if (argument == "--verify")
      result.verify = true;
    else if (argument == "--verify-iou" && index + 1 < argc) {
      const std::string value = argv[++index];
      size_t read = 0;
      const float iou = std::stof(value, &read);
      if (read != value.size() || !(iou > 0.0f && iou <= 1.0f))
        throw std::invalid_argument("--verify-iou must be in (0,1]");
      result.verify_iou = iou;
    }
    else if (argument == "--image" && index + 1 < argc)
      result.image = argv[++index];
    else if (argument == "--image-dir" && index + 1 < argc)
      result.image_dir = argv[++index];
    else if (argument == "--metadata-json" && index + 1 < argc)
      result.metadata_json = argv[++index];
    else if (argument == "--results-json" && index + 1 < argc)
      result.results_json = argv[++index];
    else if (argument == "--cpu-only")
      result.cpu_only = true;
    else
      throw std::invalid_argument("unknown or incomplete argument: " +
                                  argument);
  }
  if (result.model.empty() || result.image.empty() == result.image_dir.empty())
    throw std::invalid_argument("--model and exactly one of --image or --image-dir are required");
  if (!result.image_dir.empty() && (result.frames || result.pipeline_check))
    throw std::invalid_argument("--image-dir runs each image once; do not use --frames or --pipeline-check");
  if (result.yolov8n_pipeline_depth > 8)
    throw std::invalid_argument("--yolov8n-pipeline-depth must be 1-8");
  if (!result.cpu_only && result.yolov8n_fp16_dir.empty())
    throw std::invalid_argument("--yolov8n-fp16-dir is required for Dayan YOLOv8n");
  if (!result.cpu_only && result.plugin.empty())
    throw std::invalid_argument("--plugin is required for Dayan execution");
  if (result.verify_iou && !result.verify)
    throw std::invalid_argument("--verify-iou requires --verify");
  if (result.verify && result.cpu_only)
    throw std::invalid_argument("--verify requires Dayan execution");
  if (result.pipeline_check &&
      (result.cpu_only || result.yolov8n_pipeline_depth == 1 || result.frames.value_or(1) != 1))
    throw std::invalid_argument("--pipeline-check requires Dayan, one input frame and depth > 1");
  return result;
}

std::vector<std::filesystem::path> InputPaths(const Options &options) {
  if (options.image_dir.empty())
    return {options.image};
  std::vector<std::filesystem::path> paths;
  for (const auto &entry : std::filesystem::directory_iterator(options.image_dir)) {
    if (!entry.is_regular_file())
      continue;
    auto ext = entry.path().extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    if (ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".bmp")
      paths.push_back(entry.path());
  }
  if (paths.empty())
    throw std::runtime_error("no JPEG, PNG or BMP images in " + options.image_dir.string());
  std::sort(paths.begin(), paths.end());
  return paths;
}

// Host input: decode and letterbox the source image directly into ONNX RGB FP16.
constexpr size_t kYoloImageWidth = 640;
constexpr size_t kYoloRgb = 3;
constexpr size_t kYoloPixels = kYoloImageWidth * kYoloImageWidth;

// Exactly round pixel/255 to binary16. The odd denominator rules out halfway ties.
constexpr uint16_t PixelToFp16(unsigned pixel) {
  if (pixel == 0)
    return 0;
  unsigned shift = 0;
  while (pixel < 255U) {
    pixel <<= 1U;
    ++shift;
  }
  const unsigned significand = (pixel * 1024U + 127U) / 255U;
  return static_cast<uint16_t>(((15U - shift) << 10U) + significand - 1024U);
}

constexpr auto kYoloPixelToFp16 = [] {
  std::array<uint16_t, 256> table{};
  for (unsigned pixel = 0; pixel < table.size(); ++pixel)
    table[pixel] = PixelToFp16(pixel);
  return table;
}();

struct YoloImage {
  std::vector<uint16_t> rgb_fp16;
  int width, height, resized_width, resized_height, left, top;
};

struct UnrefPixbuf {
  void operator()(GdkPixbuf *image) const { g_object_unref(image); }
};
using Pixbuf = std::unique_ptr<GdkPixbuf, UnrefPixbuf>;

void WriteJsonString(std::ostream &out, const std::string &text) {
  out << '"';
  constexpr char digits[] = "0123456789abcdef";
  for (unsigned char ch : text) {
    if (ch == '"' || ch == '\\')
      out << '\\' << ch;
    else if (ch < 32)
      out << "\\u00" << digits[ch >> 4] << digits[ch & 15];
    else
      out << ch;
  }
  out << '"';
}

YoloImage LoadYoloImage(const std::filesystem::path &path) {
  GError *decode_error = nullptr;
  Pixbuf decoded(gdk_pixbuf_new_from_file(path.c_str(), &decode_error));
  std::unique_ptr<GError, decltype(&g_error_free)> error(decode_error, g_error_free);
  if (!decoded)
    throw std::runtime_error("cannot decode " + path.string() + ": " +
                             (error ? error->message : "unknown image error"));
  Pixbuf oriented(gdk_pixbuf_apply_embedded_orientation(decoded.get()));
  if (!oriented)
    throw std::runtime_error("cannot orient " + path.string());

  constexpr int size = kYoloImageWidth;
  const int width = gdk_pixbuf_get_width(oriented.get());
  const int height = gdk_pixbuf_get_height(oriented.get());
  const double scale = static_cast<double>(size) / std::max(width, height);
  const int resized_width = std::clamp(static_cast<int>(std::lround(width * scale)), 1, size);
  const int resized_height = std::clamp(static_cast<int>(std::lround(height * scale)), 1, size);
  const int left = (size - resized_width) / 2, top = (size - resized_height) / 2;
  Pixbuf resized(gdk_pixbuf_scale_simple(oriented.get(), resized_width, resized_height,
                                         GDK_INTERP_BILINEAR));
  if (!resized)
    throw std::runtime_error("cannot resize " + path.string());
  const int stride = gdk_pixbuf_get_rowstride(resized.get());
  const int channels = gdk_pixbuf_get_n_channels(resized.get());
  const auto *pixels = gdk_pixbuf_read_pixels(resized.get());
  YoloImage result{std::vector<uint16_t>(kYoloPixels * kYoloRgb, kYoloPixelToFp16[114]),
                   width, height, resized_width, resized_height, left, top};
  for (int y = 0; y < resized_height; ++y) {
    const auto *source = pixels + static_cast<size_t>(y) * stride;
    auto *rgb = result.rgb_fp16.data() + ((top + y) * size + left) * kYoloRgb;
    // JPEG and RGB bitmaps use a constant three-byte stride; keep RGBA support.
    const auto convert = [&](int step) {
      for (int x = 0; x < resized_width; ++x, source += step, rgb += kYoloRgb) {
        rgb[0] = kYoloPixelToFp16[source[0]];
        rgb[1] = kYoloPixelToFp16[source[1]];
        rgb[2] = kYoloPixelToFp16[source[2]];
      }
    };
    if (channels == 3)
      convert(3);
    else
      convert(channels);
  }
  return result;
}

void WriteYoloImageMetadata(const std::filesystem::path &file,
                            const std::filesystem::path &image, const YoloImage &data) {
  std::ofstream out(file);
  out << std::setprecision(17) << "{\"image_path\":";
  WriteJsonString(out, std::filesystem::absolute(image).string());
  out << ",\"original_width\":" << data.width << ",\"original_height\":" << data.height
      << ",\"scale_x\":" << static_cast<double>(data.resized_width) / data.width
      << ",\"scale_y\":" << static_cast<double>(data.resized_height) / data.height
      << ",\"pad_x\":" << data.left << ",\"pad_y\":" << data.top << "}\n";
  if (!out)
    throw std::runtime_error("cannot write " + file.string());
}

// ONNX Runtime inference and verification.
struct Detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int64_t class_id;
};

std::vector<Detection> Run(Ort::Session &session, std::vector<uint16_t> &input) {
  if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
    throw std::runtime_error("YOLOv8n must have one input and output");
  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name = session.GetInputNameAllocated(0, allocator);
  const auto input_type = session.GetInputTypeInfo(0);
  const auto input_info = input_type.GetTensorTypeAndShapeInfo();
  const auto input_shape = input_info.GetShape();
  if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16 ||
      input_shape != std::vector<int64_t>{1, kYoloImageWidth, kYoloImageWidth, kYoloRgb} ||
      input.size() != kYoloPixels * kYoloRgb)
    throw std::runtime_error("YOLOv8n input must be FP16 RGB [1,640,640,3]");

  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_value = Ort::Value::CreateTensor(
      memory, input.data(), input.size() * sizeof(input[0]), input_shape.data(), input_shape.size(),
      ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16);
  const auto output_name = session.GetOutputNameAllocated(0, allocator);
  const char *input_names[] = {input_name.get()};
  const char *output_names[] = {output_name.get()};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_value,
                             1, output_names, 1);
  const auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
  if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetShape() != std::vector<int64_t>{1, 300, 6}) {
    throw std::runtime_error("YOLOv8n output must be FP32 [1,300,6]");
  }

  const float *data = outputs[0].GetTensorData<float>();
  std::vector<Detection> result;
  for (size_t row = 0; row < 300; ++row) {
    const float *values = data + row * 6;
    if (!std::all_of(values, values + 6,
                     [](float value) { return std::isfinite(value); })) {
      throw std::runtime_error("YOLOv8n produced a non-finite value");
    }
    if (values[4] <= 0.0f)
      continue;
    const float rounded_class = std::round(values[5]);
    if (std::abs(values[5] - rounded_class) > 1e-4f || rounded_class < 0.0f ||
        rounded_class > 79.0f) {
      throw std::runtime_error("YOLOv8n produced an invalid class");
    }
    if (values[2] < values[0] || values[3] < values[1])
      throw std::runtime_error("YOLOv8n produced an invalid xyxy box");
    result.push_back({values[0], values[1], values[2], values[3], values[4],
                      static_cast<int64_t>(rounded_class)});
  }
  return result;
}

struct FrameResult {
  YoloImage image;
  std::vector<Detection> detections;
};

FrameResult RunFrames(Ort::Session &session, const std::vector<std::filesystem::path> &inputs,
                      size_t frames, size_t depth, bool warmup,
                      std::vector<std::vector<Detection>> *for_verification = nullptr) {
  using Clock = std::chrono::steady_clock;
  using Milliseconds = std::chrono::duration<double, std::milli>;
  if (warmup && frames > 1) {
    auto pixels = LoadYoloImage(inputs.front());
    Run(session, pixels.rgb_fp16);
  }
  const size_t workers = std::min(frames, depth);
  std::vector<double> preprocess_ms(workers);
  FrameResult first{};
  const auto run_worker = [&](size_t worker) {
    const size_t count = frames / workers + (worker < frames % workers);
    for (size_t job = 0; job < count; ++job) {
      const size_t index = worker + job * workers;
      const auto started = Clock::now();
      auto image = LoadYoloImage(inputs[index % inputs.size()]);
      preprocess_ms[worker] += Milliseconds(Clock::now() - started).count();
      auto detections = Run(session, image.rgb_fp16);
      if (index == 0)
        first = {std::move(image), std::move(detections)};
      else if (for_verification)
        (*for_verification)[index] = std::move(detections);
    }
  };
  const auto start = Clock::now();
  if (workers == 1) {
    run_worker(0);
  } else {
    std::vector<std::future<void>> requests;
    requests.reserve(workers);
    for (size_t worker = 0; worker < workers; ++worker)
      requests.push_back(std::async(std::launch::async, run_worker, worker));
    for (auto &request : requests)
      request.get();
  }
  const auto ms = Milliseconds(Clock::now() - start).count();
  const double preprocess_mean = std::accumulate(preprocess_ms.begin(), preprocess_ms.end(), 0.0) / frames;
  std::cout << "frames=" << frames << " inputs=" << inputs.size() << " workers=" << workers
            << " preprocess_mean_ms=" << preprocess_mean;
  if (frames == 1)
    std::cout << " image_to_detections_ms=" << ms;
  else
    std::cout << " batch_wall_ms=" << ms << " fps=" << 1000.0 * frames / ms;
  std::cout << std::endl;
  return first;
}

float IoU(const Detection &left, const Detection &right) {
  const float width =
      std::max(0.0f, std::min(left.x2, right.x2) - std::max(left.x1, right.x1));
  const float height =
      std::max(0.0f, std::min(left.y2, right.y2) - std::max(left.y1, right.y1));
  const float intersection = width * height;
  const float left_area =
      std::max(0.0f, left.x2 - left.x1) * std::max(0.0f, left.y2 - left.y1);
  const float right_area = std::max(0.0f, right.x2 - right.x1) *
                           std::max(0.0f, right.y2 - right.y1);
  const float union_area = left_area + right_area - intersection;
  return union_area > 0.0f ? intersection / union_area : 0.0f;
}

bool ExactDetections(const std::vector<Detection> &a, const std::vector<Detection> &b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const auto &x, const auto &y) {
    return std::tie(x.x1, x.y1, x.x2, x.y2, x.score, x.class_id) ==
           std::tie(y.x1, y.y1, y.x2, y.y2, y.score, y.class_id);
  });
}

void CheckPipeline(Ort::Session &session, const std::vector<uint16_t> &input,
                   const std::vector<Detection> &reference, unsigned depth) {
  auto flipped = input;
  constexpr size_t width = kYoloImageWidth;
  constexpr size_t channels = kYoloRgb;
  for (size_t row = 0; row < flipped.size(); row += width * channels)
    for (size_t x = 0; x < width / 2; ++x)
      for (size_t c = 0; c < channels; ++c)
        std::swap(flipped[row + x * channels + c], flipped[row + (width - 1 - x) * channels + c]);
  const auto flipped_reference = Run(session, flipped);
  if (ExactDetections(reference, flipped_reference))
    throw std::runtime_error("pipeline regression needs distinguishable input frames");
  std::vector<std::future<std::vector<Detection>>> requests;
  for (unsigned i = 0; i < depth + 2; ++i)
    requests.push_back(std::async(std::launch::async, [&session, &input, &flipped, i] {
      auto frame = i % 2 ? flipped : input;
      return Run(session, frame);
    }));
  for (unsigned i = 0; i < requests.size(); ++i)
    if (!ExactDetections(requests[i].get(), i % 2 ? flipped_reference : reference))
      throw std::runtime_error("concurrent Session.Run returned a different frame or detections");
  std::cout << "pipeline_exact=" << requests.size() << '/' << requests.size() << std::endl;
}

struct Comparison {
  size_t matched = 0;
  float mean_iou = 0.0f;
  float min_iou = 1.0f;
  float max_score_diff = 0.0f;
};

// Maximize the number of same-class one-to-one matches at the requested IoU.
Comparison Compare(const std::vector<Detection> &cpu,
                   const std::vector<Detection> &dayan, float min_iou) {
  std::vector<std::vector<std::pair<size_t, float>>> edges(cpu.size());
  for (size_t i = 0; i < cpu.size(); ++i) {
    for (size_t j = 0; j < dayan.size(); ++j) {
      if (cpu[i].class_id != dayan[j].class_id)
        continue;
      const float iou = IoU(cpu[i], dayan[j]);
      if (iou >= min_iou)
        edges[i].emplace_back(j, iou);
    }
    std::stable_sort(edges[i].begin(), edges[i].end(),
                     [](const auto &a, const auto &b) { return a.second > b.second; });
  }
  const size_t unmatched = cpu.size();
  std::vector<size_t> owners(dayan.size(), unmatched);
  for (size_t i = 0; i < cpu.size(); ++i) {
    std::vector<bool> visited(dayan.size(), false);
    const auto match = [&](const auto &self, size_t ref) -> bool {
      for (const auto &[j, iou] : edges[ref]) {
        if (visited[j])
          continue;
        visited[j] = true;
        if (owners[j] == unmatched || self(self, owners[j])) {
          owners[j] = ref;
          return true;
        }
      }
      return false;
    };
    match(match, i);
  }

  Comparison result;
  for (size_t j = 0; j < dayan.size(); ++j) {
    const size_t i = owners[j];
    if (i == unmatched)
      continue;
    ++result.matched;
    const float iou = IoU(cpu[i], dayan[j]);
    result.mean_iou += iou;
    result.min_iou = std::min(result.min_iou, iou);
    result.max_score_diff = std::max(result.max_score_diff, std::abs(cpu[i].score - dayan[j].score));
  }
  if (result.matched)
    result.mean_iou /= result.matched;
  return result;
}

void WriteDetections(std::ostream &stream,
                     const std::vector<Detection> &detections) {
  stream << "[\n";
  for (size_t index = 0; index < detections.size(); ++index) {
    const auto &item = detections[index];
    stream << "    {\"class_id\": " << item.class_id
           << ", \"score\": " << item.score << ", \"box\": [" << item.x1
           << ", " << item.y1 << ", " << item.x2 << ", " << item.y2
           << "]}";
    if (index + 1 != detections.size())
      stream << ',';
    stream << '\n';
  }
  stream << "  ]";
}

void WriteJson(const std::filesystem::path &path,
               const std::vector<Detection> *cpu, const std::vector<Detection> *dayan) {
  if (path.empty())
    return;
  if (!path.parent_path().empty())
    std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);
  if (!stream)
    throw std::runtime_error("cannot write " + path.string());
  stream << std::setprecision(9) << "{\n  \"box_format\": \"xyxy\"";
  if (cpu) {
    stream << ",\n  \"cpu\": ";
    WriteDetections(stream, *cpu);
  }
  if (dayan) {
    stream << ",\n  \"dayan\": ";
    WriteDetections(stream, *dayan);
  }
  stream << "\n}\n";
}

std::unordered_map<std::string, std::string> EpOptions(const Options &options) {
  return {{"kernel_elf", "unused"},
          {"yolov8n_fp16_dir", options.yolov8n_fp16_dir},
          {"yolov8n_fp16_pipeline_depth", std::to_string(options.yolov8n_pipeline_depth)}};
}

size_t CheckAssignment(const Ort::Session &session) {
  std::unordered_map<std::string, size_t> counts;
  size_t total = 0;
  size_t dayan_execution_units = 0;
  for (const auto &subgraph : session.GetEpGraphAssignmentInfo()) {
    if (std::string(subgraph.GetEpName()) != kEpName)
      continue;
    ++dayan_execution_units;
    for (const auto &node : subgraph.GetNodes()) {
      ++counts[node.GetOperatorType()];
      ++total;
    }
  }
  if (dayan_execution_units != 1 || total != 260 || counts["Conv"] != 64 || counts["NonMaxSuppression"] != 1) {
    throw std::runtime_error("YOLOv8n FP16 requires one Dayan execution unit covering all 260 nodes (including NMS)");
  }
  std::vector<std::pair<std::string, size_t>> sorted(counts.begin(), counts.end());
  std::sort(sorted.begin(), sorted.end());
  std::cout << "assignment";
  for (const auto &[name, count] : sorted)
    std::cout << ' ' << name << '=' << count;
  std::cout << " ExecutionUnits=" << dayan_execution_units << std::endl;
  return total;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = Parse(argc, argv);
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "test-dayan-yolov8n");
    const auto reference_model = std::filesystem::path(options.model).parent_path() /
                                 "yolov8n_fp16_reference.onnx";
    if ((options.verify || options.cpu_only) && !std::filesystem::is_regular_file(reference_model))
      throw std::runtime_error("missing FP16 CPU reference model; run YOLOv8n prepare.sh again");
    const auto make_reference_session = [&] {
      Ort::SessionOptions settings;
      settings.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
      return Ort::Session(env, reference_model.c_str(), settings);
    };
    const auto inputs = InputPaths(options);
    const size_t frames = options.frames.value_or(inputs.size());
    const bool warmup = options.image_dir.empty();
    const auto write_metadata = [&](const auto &image) {
      if (!options.metadata_json.empty()) {
        if (!options.metadata_json.parent_path().empty())
          std::filesystem::create_directories(options.metadata_json.parent_path());
        WriteYoloImageMetadata(options.metadata_json, inputs.front(), image);
      }
    };
    if (options.cpu_only) {
      auto cpu_session = make_reference_session();
      auto first = RunFrames(cpu_session, inputs, frames, options.yolov8n_pipeline_depth, warmup);
      WriteJson(options.results_json, &first.detections, nullptr);
      write_metadata(first.image);
      std::cout << "cpu_detections=" << first.detections.size() << std::endl;
      std::cout << "PASS" << std::endl;
      return 0;
    }

    env.RegisterExecutionProviderLibrary(kRegistrationName, options.plugin);
    FrameResult first{};
    std::vector<std::vector<Detection>> device_results(options.verify ? frames : 0);
    size_t dayan_nodes = 0;
    {
      std::vector<Ort::ConstEpDevice> devices;
      for (const auto &device : env.GetEpDevices())
        if (std::string(device.EpName()) == kEpName)
          devices.push_back(device);
      if (devices.size() != 1)
        throw std::runtime_error("expected exactly one Dayan EP device");
      Ort::SessionOptions options_with_ep;
      options_with_ep.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_DISABLE_ALL);
      options_with_ep.AddConfigEntry("session.record_ep_graph_assignment_info",
                                     "1");
      options_with_ep.AppendExecutionProvider_V2(env, devices, EpOptions(options));
      Ort::Session session(env, options.model.c_str(), options_with_ep);
      dayan_nodes = CheckAssignment(session);
      first = RunFrames(session, inputs, frames, options.yolov8n_pipeline_depth, warmup,
                        options.verify ? &device_results : nullptr);
      if (options.pipeline_check)
        CheckPipeline(session, first.image.rgb_fp16, first.detections,
                      static_cast<unsigned>(options.yolov8n_pipeline_depth));
    }
    env.UnregisterExecutionProviderLibrary(kRegistrationName);

    bool verified = true;
    std::vector<Detection> first_cpu;
    if (options.verify) {
      auto cpu_session = make_reference_session();
      const auto started = std::chrono::steady_clock::now();
      std::vector<std::vector<Detection>> reference(inputs.size());
      reference.front() = Run(cpu_session, first.image.rgb_fp16);
      for (size_t i = 1; i < inputs.size(); ++i) {
        auto frame = LoadYoloImage(inputs[i]);
        reference[i] = Run(cpu_session, frame.rgb_fp16);
      }
      const double cpu_ms = std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - started).count();
      const float iou_limit = options.verify_iou.value_or(0.95f);
      size_t total = 0, missed = 0, extra = 0;
      double iou_sum = 0.0;
      float min_iou = 1.0f, max_score_diff = 0.0f;
      for (size_t i = 0; i < frames; ++i) {
        const auto &cpu = reference[i % inputs.size()];
        const auto &device = i == 0 ? first.detections : device_results[i];
        const auto cmp = Compare(cpu, device, iou_limit);
        total += cmp.matched;
        missed += cpu.size() - cmp.matched;
        extra += device.size() - cmp.matched;
        iou_sum += cmp.mean_iou * cmp.matched;
        if (cmp.matched)
          min_iou = std::min(min_iou, cmp.min_iou);
        max_score_diff = std::max(max_score_diff, cmp.max_score_diff);
        if (cmp.matched != cpu.size() || cmp.matched != device.size()) {
          std::cout << "verify_mismatch frame=" << i << " image=" << inputs[i % inputs.size()]
                    << " cpu=" << cpu.size() << " dayan=" << device.size()
                    << " matched=" << cmp.matched << std::endl;
        }
      }
      std::cout << "verify_iou=" << iou_limit << " frames=" << frames << " matched=" << total
                << " missed=" << missed << " extra=" << extra
                << " mean_iou=" << (total ? iou_sum / total : 0.0)
                << " min_iou=" << (total ? min_iou : 0.0f)
                << " max_score_abs_diff=" << max_score_diff << std::endl;
      std::cout << "cpu_reference_images=" << inputs.size() << " cpu_reference_ms=" << cpu_ms
                << " (separate from Dayan timing)" << std::endl;
      verified = missed == 0 && extra == 0;
      first_cpu = std::move(reference.front());
    }
    WriteJson(options.results_json, options.verify ? &first_cpu : nullptr, &first.detections);
    write_metadata(first.image);
    std::cout << "dayan_detections=" << first.detections.size() << " dayan_nodes=" << dayan_nodes << std::endl;
    if (!verified)
      throw std::runtime_error("CPU reference check failed at the requested IoU");
    std::cout << "PASS" << std::endl;
    return 0;
  } catch (const std::exception &exception) {
    std::cerr << "FAIL: " << exception.what() << std::endl;
    return 1;
  }
}
