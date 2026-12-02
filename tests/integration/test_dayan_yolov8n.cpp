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
#include "runtime/cpu_reference.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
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
  std::string cpu_conv_reference{"fp32"};
  std::string plugin;
  std::string kernel_elf;

  std::string yolov8n_fp16_dir;
  std::string yolov8n_mode = "fused";
  std::string yolov8n_pipeline_depth = "1";
  bool pipeline_check = false;
  std::filesystem::path data_dir;
  std::filesystem::path results_json;
  bool cpu_only = false;
  bool assignment_only = false;
  bool smoke = false;
};

Options Parse(int argc, char **argv) {
  Options result;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--model" && index + 1 < argc)
      result.model = argv[++index];
    else if (argument == "--plugin" && index + 1 < argc)
      result.plugin = argv[++index];
    else if (argument == "--kernel-elf" && index + 1 < argc)
      result.kernel_elf = argv[++index];
    else if (argument == "--yolov8n-fp16-dir" && index + 1 < argc)
      result.yolov8n_fp16_dir = argv[++index];
    else if (argument == "--yolov8n-mode" && index + 1 < argc)
      result.yolov8n_mode = argv[++index];
    else if (argument == "--yolov8n-pipeline-depth" && index + 1 < argc)
      result.yolov8n_pipeline_depth = argv[++index];
    else if (argument == "--pipeline-check")
      result.pipeline_check = true;
    else if (argument == "--data-dir" && index + 1 < argc)
      result.data_dir = argv[++index];
    else if (argument == "--results-json" && index + 1 < argc)
      result.results_json = argv[++index];
    else if (argument == "--cpu-only")
      result.cpu_only = true;
    else if (argument == "--assignment-only")
      result.assignment_only = true;
    else if (argument == "--smoke")
      result.smoke = true;
    else
      throw std::invalid_argument("unknown or incomplete argument: " +
                                  argument);
  }
  if (result.model.empty() ||
      (!result.assignment_only && result.data_dir.empty()))
    throw std::invalid_argument(
        "--model and --data-dir are required unless --assignment-only is used");
  if (result.cpu_only && result.assignment_only)
    throw std::invalid_argument("CPU-only and assignment-only are exclusive");
  if (!result.cpu_only && (result.plugin.empty() || result.kernel_elf.empty()))
    throw std::invalid_argument(
        "--plugin and  for Dayan execution");
  const char *cpu_reference = std::getenv("DAYAN_CONV_REFERENCE");
  if (cpu_reference != nullptr && std::string(cpu_reference) != "")
    result.cpu_conv_reference = cpu_reference;
  if (result.cpu_conv_reference != "fp32" &&
      result.cpu_conv_reference != "bf16") {
    throw std::invalid_argument(
        "DAYAN_CONV_REFERENCE must be fp32 or bf16");
  }
  if (result.pipeline_check && (result.cpu_only || result.assignment_only ||
      result.yolov8n_fp16_dir.empty() || result.yolov8n_mode != "fused" || result.yolov8n_pipeline_depth == "1")) {
    throw std::invalid_argument("--pipeline-check requires Dayan fused FP16 and pipeline depth > 1");
  }
  return result;
}

std::vector<float> ReadFloats(const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open " + path.string());
  const auto bytes = stream.tellg();
  if (bytes < 0 || bytes % static_cast<std::streamoff>(sizeof(float)) != 0)
    throw std::runtime_error("invalid FP32 input " + path.string());
  std::vector<float> result(static_cast<size_t>(bytes) / sizeof(float));
  stream.seekg(0, std::ios::beg);
  if (!stream.read(reinterpret_cast<char *>(result.data()), bytes))
    throw std::runtime_error("cannot read " + path.string());
  return result;
}

size_t Elements(const std::vector<int64_t> &shape) {
  size_t result = 1;
  for (const int64_t dimension : shape) {
    if (dimension <= 0)
      throw std::runtime_error("YOLOv8n input must have a static shape");
    result *= static_cast<size_t>(dimension);
  }
  return result;
}

template <typename T>
T KernelAttribute(const OrtKernelInfo *info, const char *name,
                  T default_value) {
  try {
    return Ort::ConstKernelInfo{info}.GetAttribute<T>(name);
  } catch (const Ort::Exception &) {
    return default_value;
  }
}

template <typename T>
std::vector<T> KernelAttributeArray(const OrtKernelInfo *info,
                                    const char *name,
                                    std::vector<T> default_value) {
  try {
    return Ort::ConstKernelInfo{info}.GetAttributes<T>(name);
  } catch (const Ort::Exception &) {
    return default_value;
  }
}

dayan::ConvAttributes ReadBf16ConvAttributes(const OrtKernelInfo *info) {
  dayan::ConvAttributes result;
  result.dilations =
      KernelAttributeArray<int64_t>(info, "dilations", {1, 1});
  result.kernel_shape =
      KernelAttributeArray<int64_t>(info, "kernel_shape", {});
  result.pads = KernelAttributeArray<int64_t>(info, "pads", {0, 0, 0, 0});
  result.strides = KernelAttributeArray<int64_t>(info, "strides", {1, 1});
  result.group = KernelAttribute<int64_t>(info, "group", 1);
  result.auto_pad =
      KernelAttribute<std::string>(info, "auto_pad", "NOTSET");
  return result;
}

class Bf16ConvKernel {
 public:
  explicit Bf16ConvKernel(const OrtKernelInfo *info)
      : attributes_(ReadBf16ConvAttributes(info)) {}

  void Compute(OrtKernelContext *context) {
    Ort::KernelContext kernel_context(context);
    const Ort::ConstValue input = kernel_context.GetInput(0);
    const Ort::ConstValue weight = kernel_context.GetInput(1);
    const Ort::ConstValue bias = kernel_context.GetInputCount() == 3
                                     ? kernel_context.GetInput(2)
                                     : Ort::ConstValue{nullptr};
    const auto input_shape = input.GetTensorTypeAndShapeInfo().GetShape();
    const auto weight_shape = weight.GetTensorTypeAndShapeInfo().GetShape();
    std::vector<int64_t> bias_shape;
    if (bias != nullptr)
      bias_shape = bias.GetTensorTypeAndShapeInfo().GetShape();
    const auto shape = dayan::ValidateConvShapes(
        input_shape, weight_shape,
        bias == nullptr ? nullptr : &bias_shape, attributes_);
    const float *input_data = input.GetTensorData<float>();
    const float *weight_data = weight.GetTensorData<float>();
    const float *bias_data =
        bias == nullptr ? nullptr : bias.GetTensorData<float>();
    std::vector<float> input_vector(input_data,
                                    input_data + shape.input_elements);
    std::vector<float> weight_vector(weight_data,
                                     weight_data + shape.weight_elements);
    std::vector<float> bias_vector;
    if (bias_data != nullptr)
      bias_vector.assign(bias_data, bias_data + shape.bias_elements);
    std::vector<float> output_vector(shape.output_elements);
    dayan::ConvBf16Reference(
        input_vector, weight_vector,
        bias_vector.empty() ? nullptr : &bias_vector, output_vector, shape);
    Ort::UnownedValue output =
        kernel_context.GetOutput(0, shape.output_shape);
    std::copy(output_vector.begin(), output_vector.end(),
              output.GetTensorMutableData<float>());
  }

 private:
  dayan::ConvAttributes attributes_;
};

class Bf16ConvOp
    : public Ort::CustomOpBase<Bf16ConvOp, Bf16ConvKernel> {
 public:
  Bf16ConvOp() {
    start_ver_ = 11;
    end_ver_ = 21;
  }

  const char *GetName() const { return "Conv"; }
  void *CreateKernel(const OrtApi &, const OrtKernelInfo *info) const {
    return new Bf16ConvKernel(info);
  }
  size_t GetInputTypeCount() const { return 3; }
  ONNXTensorElementDataType GetInputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
  OrtCustomOpInputOutputCharacteristic GetInputCharacteristic(
      size_t index) const {
    return index == 2
               ? OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_OPTIONAL
               : OrtCustomOpInputOutputCharacteristic::INPUT_OUTPUT_REQUIRED;
  }
  size_t GetOutputTypeCount() const { return 1; }
  ONNXTensorElementDataType GetOutputType(size_t) const {
    return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
  }
};

struct Detection {
  float x1;
  float y1;
  float x2;
  float y2;
  float score;
  int64_t class_id;
};

std::vector<Detection> Run(Ort::Session &session, std::vector<float> &input) {
  if (session.GetInputCount() != 1 || session.GetOutputCount() != 1)
    throw std::runtime_error("official YOLOv8n must have one input and output");
  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name = session.GetInputNameAllocated(0, allocator);
  const auto input_type = session.GetInputTypeInfo(0);
  const auto input_info = input_type.GetTensorTypeAndShapeInfo();
  const auto input_shape = input_info.GetShape();
  const bool static_bchw = input_shape.size() == 4 && input_shape[0] == 1 &&
                           input_shape[1] == 3 && input_shape[2] > 0 &&
                           input_shape[3] > 0;
  const bool stride_aligned = static_bchw && input_shape[2] % 32 == 0 &&
                              input_shape[3] % 32 == 0;
  if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      !stride_aligned || Elements(input_shape) != input.size()) {
    std::string shape_text;
    for (const int64_t dimension : input_shape)
      shape_text += (shape_text.empty() ? "" : ",") +
                    std::to_string(dimension);
    throw std::runtime_error(
        "official YOLOv8n input must be static FP32 [1,3,H,W] with H/W "
        "divisible by 32, got type=" +
        std::to_string(input_info.GetElementType()) + " shape=[" + shape_text +
        "] elements=" + std::to_string(input.size()));
  }

  Ort::MemoryInfo memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_value = Ort::Value::CreateTensor<float>(
      memory, input.data(), input.size(), input_shape.data(), input_shape.size());
  const auto output_name = session.GetOutputNameAllocated(0, allocator);
  const char *input_names[] = {input_name.get()};
  const char *output_names[] = {output_name.get()};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_value,
                             1, output_names, 1);
  const auto output_info = outputs[0].GetTensorTypeAndShapeInfo();
  if (output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
      output_info.GetShape() != std::vector<int64_t>{1, 300, 6}) {
    throw std::runtime_error("official YOLOv8n output must be FP32 [1,300,6]");
  }

  const float *data = outputs[0].GetTensorData<float>();
  std::vector<Detection> result;
  for (size_t row = 0; row < 300; ++row) {
    const float *values = data + row * 6;
    if (!std::all_of(values, values + 6,
                     [](float value) { return std::isfinite(value); })) {
      throw std::runtime_error("official YOLOv8n produced a non-finite value");
    }
    if (values[4] <= 0.0f)
      continue;
    const float rounded_class = std::round(values[5]);
    if (std::abs(values[5] - rounded_class) > 1e-4f || rounded_class < 0.0f ||
        rounded_class > 79.0f) {
      throw std::runtime_error("official YOLOv8n produced an invalid class");
    }
    if (values[2] < values[0] || values[3] < values[1])
      throw std::runtime_error("official YOLOv8n produced an invalid xyxy box");
    result.push_back({values[0], values[1], values[2], values[3], values[4],
                      static_cast<int64_t>(rounded_class)});
  }
  return result;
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

void CheckPipeline(Ort::Session &session, const std::vector<float> &input,
                   const std::vector<Detection> &reference, unsigned depth) {
  auto flipped = input;
  for (size_t row = 0; row < flipped.size(); row += 640)
    std::reverse(flipped.begin() + row, flipped.begin() + row + 640);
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

Comparison Compare(const std::vector<Detection> &cpu,
                   const std::vector<Detection> &dayan) {
  std::vector<bool> used(dayan.size(), false);
  Comparison result;
  float iou_sum = 0.0f;
  for (const auto &expected : cpu) {
    float best_iou = -1.0f;
    size_t best_index = dayan.size();
    for (size_t index = 0; index < dayan.size(); ++index) {
      if (used[index] || dayan[index].class_id != expected.class_id)
        continue;
      const float iou = IoU(expected, dayan[index]);
      if (iou > best_iou) {
        best_iou = iou;
        best_index = index;
      }
    }
    if (best_index == dayan.size() || best_iou < 0.5f)
      continue;
    used[best_index] = true;
    ++result.matched;
    iou_sum += best_iou;
    result.min_iou = std::min(result.min_iou, best_iou);
    result.max_score_diff =
        std::max(result.max_score_diff,
                 std::abs(expected.score - dayan[best_index].score));
  }
  if (result.matched != 0)
    result.mean_iou = iou_sum / static_cast<float>(result.matched);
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
               const std::vector<Detection> &cpu,
               const std::optional<std::vector<Detection>> &dayan) {
  if (path.empty())
    return;
  if (!path.parent_path().empty())
    std::filesystem::create_directories(path.parent_path());
  std::ofstream stream(path);
  if (!stream)
    throw std::runtime_error("cannot write " + path.string());
  stream << std::setprecision(9)
         << "{\n  \"box_format\": \"xyxy\",\n  \"cpu\": ";
  WriteDetections(stream, cpu);
  if (dayan) {
    stream << ",\n  \"dayan\": ";
    WriteDetections(stream, *dayan);
  }
  stream << "\n}\n";
}

size_t CheckAssignment(const Ort::Session &session) {
  std::unordered_map<std::string, size_t> counts;
  size_t silu_fusions = 0;
  size_t dayan_execution_units = 0;
  for (const auto &subgraph : session.GetEpGraphAssignmentInfo()) {
    if (std::string(subgraph.GetEpName()) != kEpName)
      continue;
    ++dayan_execution_units;
    const auto nodes = subgraph.GetNodes();
    bool has_sigmoid = false;
    bool has_mul = false;
    for (const auto &node : nodes) {
      ++counts[node.GetOperatorType()];
      has_sigmoid = has_sigmoid || node.GetOperatorType() == "Sigmoid";
      has_mul = has_mul || node.GetOperatorType() == "Mul";
    }
    if (nodes.size() == 2 && has_sigmoid && has_mul)
      ++silu_fusions;
  }
  if (counts["Conv"] != 64) {
    throw std::runtime_error(
        "official YOLOv8n must assign 64 Conv nodes to Dayan");
  }
  std::vector<std::pair<std::string, size_t>> sorted(counts.begin(), counts.end());
  std::sort(sorted.begin(), sorted.end());
  size_t total = 0;
  std::cout << "assignment";
  for (const auto &[name, count] : sorted) {
    total += count;
    std::cout << ' ' << name << '=' << count;
  }
  std::cout << " SiluFusion=" << silu_fusions
            << " ExecutionUnits=" << dayan_execution_units << std::endl;
  return total;
}

} // namespace

int main(int argc, char **argv) {
  try {
    const Options options = Parse(argc, argv);
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "test-dayan-yolov8n");
    if (options.assignment_only) {
      env.RegisterExecutionProviderLibrary(kRegistrationName, options.plugin);
      std::vector<Ort::ConstEpDevice> devices;
      for (const auto &device : env.GetEpDevices())
        if (std::string(device.EpName()) == kEpName)
          devices.push_back(device);
      if (devices.size() != 1)
        throw std::runtime_error("expected exactly one Dayan EP device");
      Ort::SessionOptions session_options;
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_DISABLE_ALL);
      session_options.AddConfigEntry("session.record_ep_graph_assignment_info",
                                     "1");
      std::unordered_map<std::string, std::string> ep_options{{"kernel_elf", options.kernel_elf}};
      if (!options.yolov8n_fp16_dir.empty()) {
        ep_options.emplace("yolov8n_fp16_dir", options.yolov8n_fp16_dir);
        ep_options.emplace("yolov8n_mode", options.yolov8n_mode);
        ep_options.emplace("yolov8n_fp16_pipeline_depth", options.yolov8n_pipeline_depth);
      }
      session_options.AppendExecutionProvider_V2(env, devices, ep_options);
      size_t dayan_nodes;
      {
        Ort::Session session(env, options.model.c_str(), session_options);
        dayan_nodes = CheckAssignment(session);
      }
      env.UnregisterExecutionProviderLibrary(kRegistrationName);
      std::cout << "dayan_nodes=" << dayan_nodes << std::endl;
      std::cout << "PASS" << std::endl;
      return 0;
    }
    Ort::SessionOptions cpu_options;
    cpu_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
    Bf16ConvOp bf16_conv_op;
    Ort::CustomOpDomain cpu_conv_domain("");
    if (options.cpu_conv_reference == "bf16") {
      cpu_conv_domain.Add(&bf16_conv_op);
      cpu_options.Add(cpu_conv_domain);
    }
    std::cout << "cpu_conv_reference=" << options.cpu_conv_reference
              << std::endl;
    Ort::Session cpu_session(env, options.model.c_str(), cpu_options);
    Ort::AllocatorWithDefaultOptions allocator;
    const auto input_name = cpu_session.GetInputNameAllocated(0, allocator);
    std::vector<float> input =
        ReadFloats(options.data_dir / (std::string(input_name.get()) + ".bin"));
    const auto cpu = Run(cpu_session, input);
    if (options.cpu_only) {
      WriteJson(options.results_json, cpu, std::nullopt);
      std::cout << "cpu_detections=" << cpu.size() << std::endl;
      std::cout << "PASS" << std::endl;
      return 0;
    }

    env.RegisterExecutionProviderLibrary(kRegistrationName, options.plugin);
    std::vector<Detection> dayan;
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
      std::unordered_map<std::string, std::string> ep_options{{"kernel_elf", options.kernel_elf}};
      if (!options.yolov8n_fp16_dir.empty()) {
        ep_options.emplace("yolov8n_fp16_dir", options.yolov8n_fp16_dir);
        ep_options.emplace("yolov8n_mode", options.yolov8n_mode);
        ep_options.emplace("yolov8n_fp16_pipeline_depth", options.yolov8n_pipeline_depth);
      }
      options_with_ep.AppendExecutionProvider_V2(env, devices, ep_options);
      Ort::Session session(env, options.model.c_str(), options_with_ep);
      dayan_nodes = CheckAssignment(session);
      dayan = Run(session, input);
      if (options.pipeline_check)
        CheckPipeline(session, input, dayan, static_cast<unsigned>(std::stoul(options.yolov8n_pipeline_depth)));
    }
    env.UnregisterExecutionProviderLibrary(kRegistrationName);

    const Comparison comparison = Compare(cpu, dayan);
    WriteJson(options.results_json, cpu, dayan);
    std::cout << "cpu_detections=" << cpu.size()
              << " dayan_detections=" << dayan.size()
              << " matched=" << comparison.matched
              << " mean_iou=" << comparison.mean_iou
              << " min_iou=" << comparison.min_iou
              << " max_score_abs_diff=" << comparison.max_score_diff
              << " dayan_nodes=" << dayan_nodes << std::endl;
    if (!options.smoke &&
        (cpu.size() != dayan.size() || comparison.matched != cpu.size() ||
         comparison.min_iou < 0.99f || comparison.max_score_diff > 1e-3f)) {
      throw std::runtime_error("CPU/Dayan official YOLOv8n outputs mismatch");
    }
    std::cout << "PASS" << std::endl;
    return 0;
  } catch (const std::exception &exception) {
    std::cerr << "FAIL: " << exception.what() << std::endl;
    return 1;
  }
}
