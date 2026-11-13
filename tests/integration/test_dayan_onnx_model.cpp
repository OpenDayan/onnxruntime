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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr const char *kRegistrationName = "DayanExecutionProvider.virtual";
constexpr const char *kEpName = "DayanExecutionProvider";

struct Options {
  std::string model;
  std::string plugin;
  std::string kernel_elf;
  std::string data_dir;
  std::string expected_operator;
  std::string enabled_ops;
  std::unordered_map<std::string, size_t> expected_dayan_counts;
  float absolute = 1e-4f;
  float relative = 1e-4f;
  bool report_max_error_percent = false;
  int warmup = 0;
  int iterations = 1;
};

std::unordered_map<std::string, size_t> ParseCounts(const std::string &text) {
  std::unordered_map<std::string, size_t> counts;
  size_t begin = 0;
  while (begin < text.size()) {
    const size_t end = text.find(',', begin);
    const std::string item = text.substr(begin, end - begin);
    const size_t equals = item.find('=');
    if (equals == std::string::npos || equals == 0 ||
        equals + 1 == item.size()) {
      throw std::invalid_argument("invalid assignment count: " + item);
    }
    const std::string name = item.substr(0, equals);
    const size_t count = std::stoull(item.substr(equals + 1));
    if (!counts.emplace(name, count).second)
      throw std::invalid_argument("duplicate assignment count: " + name);
    if (end == std::string::npos)
      break;
    begin = end + 1;
  }
  return counts;
}

Options Parse(int argc, char **argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    if (argument == "--model" && index + 1 < argc)
      options.model = argv[++index];
    else if (argument == "--plugin" && index + 1 < argc)
      options.plugin = argv[++index];
    else if (argument == "--kernel-elf" && index + 1 < argc)
      options.kernel_elf = argv[++index];
    else if (argument == "--data-dir" && index + 1 < argc)
      options.data_dir = argv[++index];
    else if (argument == "--enabled-ops" && index + 1 < argc)
      options.enabled_ops = argv[++index];
    else if (argument == "--expect-dayan" && index + 1 < argc) {
      options.expected_operator = argv[++index];
    } else if (argument == "--expect-dayan-counts" && index + 1 < argc) {
      options.expected_dayan_counts = ParseCounts(argv[++index]);
    } else if (argument == "--atol" && index + 1 < argc)
      options.absolute = std::stof(argv[++index]);
    else if (argument == "--rtol" && index + 1 < argc)
      options.relative = std::stof(argv[++index]);
    else if (argument == "--warmup" && index + 1 < argc)
      options.warmup = std::stoi(argv[++index]);
    else if (argument == "--iterations" && index + 1 < argc)
      options.iterations = std::stoi(argv[++index]);
    else if (argument == "--report-max-error-percent")
      options.report_max_error_percent = true;
    else
      throw std::invalid_argument("unknown or incomplete argument: " +
                                  argument);
  }
  if (options.model.empty() || options.plugin.empty() ||
      options.data_dir.empty() ||
      (options.expected_operator.empty() &&
       options.expected_dayan_counts.empty())) {
    throw std::invalid_argument(
        "--model, --plugin, --data-dir and assignment "
        "expectations are required");
  }
  if (options.warmup < 0 || options.iterations <= 0)
    throw std::invalid_argument("warmup must be >= 0 and iterations > 0");
  if (options.absolute < 0.0f || options.relative < 0.0f)
    throw std::invalid_argument("invalid tolerance");
  return options;
}

std::vector<uint8_t> ReadBinary(const std::filesystem::path &path,
                                size_t expected_bytes) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream)
    throw std::runtime_error("cannot open data file: " + path.string());
  const auto bytes = stream.tellg();
  if (bytes < 0 || static_cast<size_t>(bytes) != expected_bytes)
    throw std::runtime_error("unexpected byte count: " + path.string());
  std::vector<uint8_t> values(expected_bytes);
  stream.seekg(0, std::ios::beg);
  if (bytes != 0 &&
      !stream.read(reinterpret_cast<char *>(values.data()), bytes))
    throw std::runtime_error("cannot read data file: " + path.string());
  return values;
}

size_t Elements(const std::vector<int64_t> &shape) {
  size_t result = 1;
  for (const int64_t dimension : shape) {
    if (dimension <= 0)
      throw std::runtime_error("runner requires static positive input shapes");
    result *= static_cast<size_t>(dimension);
  }
  return result;
}

size_t ElementSize(ONNXTensorElementDataType type) {
  switch (type) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return sizeof(float);
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return sizeof(int64_t);
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    return sizeof(bool);
  default:
    throw std::runtime_error("operator runner supports only FP32, INT64 and "
                             "BOOL tensors");
  }
}

struct Tensor {
  std::string name;
  std::vector<int64_t> shape;
  ONNXTensorElementDataType type;
  std::vector<uint8_t> data;
};

std::vector<Tensor> LoadInputs(const Ort::Session &session,
                               const std::filesystem::path &directory) {
  Ort::AllocatorWithDefaultOptions allocator;
  std::vector<Tensor> inputs;
  for (size_t index = 0; index < session.GetInputCount(); ++index) {
    const auto name = session.GetInputNameAllocated(index, allocator);
    const auto type_info = session.GetInputTypeInfo(index);
    const auto info = type_info.GetTensorTypeAndShapeInfo();
    Tensor input;
    input.name = name.get();
    input.shape = info.GetShape();
    input.type = info.GetElementType();
    const size_t bytes = Elements(input.shape) * ElementSize(input.type);
    input.data = ReadBinary(directory / (input.name + ".bin"), bytes);
    inputs.push_back(std::move(input));
  }
  return inputs;
}

Tensor Run(Ort::Session &session, std::vector<Tensor> &inputs) {
  Ort::MemoryInfo memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  std::vector<const char *> input_names;
  std::vector<Ort::Value> input_values;
  input_names.reserve(inputs.size());
  input_values.reserve(inputs.size());
  for (auto &input : inputs) {
    input_names.push_back(input.name.c_str());
    input_values.push_back(Ort::Value::CreateTensor(
        memory, input.data.data(), input.data.size(), input.shape.data(),
        input.shape.size(), input.type));
  }

  Ort::AllocatorWithDefaultOptions allocator;
  const auto output_name = session.GetOutputNameAllocated(0, allocator);
  const char *output_names[] = {output_name.get()};
  auto outputs = session.Run(Ort::RunOptions{nullptr}, input_names.data(),
                             input_values.data(), input_values.size(),
                             output_names, 1);
  if (outputs.size() != 1)
    throw std::runtime_error("operator model must have exactly one output");
  const auto info = outputs[0].GetTensorTypeAndShapeInfo();
  Tensor result;
  result.name = output_name.get();
  result.shape = info.GetShape();
  result.type = info.GetElementType();
  const size_t bytes = info.GetElementCount() * ElementSize(result.type);
  const auto *data = static_cast<const uint8_t *>(outputs[0].GetTensorRawData());
  if (bytes != 0)
    result.data.assign(data, data + bytes);
  return result;
}

struct Comparison {
  float max_abs_diff;
  float max_error_percent;
};

Comparison Compare(const Tensor &actual, const Tensor &expected, float absolute,
                   float relative, const std::string &label,
                   bool report_max_error_percent) {
  if (actual.type != expected.type)
    throw std::runtime_error(label + " output type mismatch");
  if (actual.shape != expected.shape)
    throw std::runtime_error(label + " output shape mismatch");
  if (actual.data.size() != expected.data.size())
    throw std::runtime_error(label + " output byte size mismatch");
  if (actual.type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    const auto mismatch = std::mismatch(actual.data.begin(), actual.data.end(),
                                        expected.data.begin());
    if (mismatch.first != actual.data.end()) {
      throw std::runtime_error(
          label + " exact output mismatch at byte " +
          std::to_string(std::distance(actual.data.begin(), mismatch.first)));
    }
    return {0.0f, 0.0f};
  }

  const size_t elements = actual.data.size() / sizeof(float);
  const auto *actual_data = reinterpret_cast<const float *>(actual.data.data());
  const auto *expected_data =
      reinterpret_cast<const float *>(expected.data.data());
  float maximum = 0.0f;
  float maximum_reference = 0.0f;
  size_t first_mismatch = elements;
  for (size_t index = 0; index < elements; ++index) {
    if (!std::isfinite(actual_data[index]))
      throw std::runtime_error(label + " has non-finite output");
    const float difference =
        std::abs(actual_data[index] - expected_data[index]);
    maximum = std::max(maximum, difference);
    maximum_reference =
        std::max(maximum_reference, std::abs(expected_data[index]));
    if (first_mismatch == elements &&
        difference > absolute + relative * std::abs(expected_data[index])) {
      first_mismatch = index;
    }
  }
  const float maximum_error_percent =
      maximum_reference == 0.0f
          ? (maximum == 0.0f ? 0.0f
                             : std::numeric_limits<float>::infinity())
          : maximum / maximum_reference * 100.0f;
  if (first_mismatch != elements) {
    std::string message =
        label + " mismatch at element " + std::to_string(first_mismatch) +
        ": got=" + std::to_string(actual_data[first_mismatch]) +
        " reference=" + std::to_string(expected_data[first_mismatch]) +
        " max_abs_diff=" + std::to_string(maximum);
    if (report_max_error_percent) {
      message +=
          " max_error_percent=" + std::to_string(maximum_error_percent) + "%";
    }
    throw std::runtime_error(message);
  }
  return {maximum, maximum_error_percent};
}

void CheckAssignment(const Ort::Session &session, const Options &options) {
  std::unordered_map<std::string, size_t> dayan_counts;
  for (const auto &subgraph : session.GetEpGraphAssignmentInfo()) {
    const std::string ep_name = subgraph.GetEpName();
    for (const auto &node : subgraph.GetNodes()) {
      const std::string op = node.GetOperatorType();
      if (ep_name == kEpName)
        ++dayan_counts[op];
    }
  }

  if (!options.expected_operator.empty()) {
    const size_t actual = dayan_counts[options.expected_operator];
    if (actual == 0)
      throw std::runtime_error(options.expected_operator +
                               " was not assigned to Dayan EP");
  }

  for (const auto &[name, expected] : options.expected_dayan_counts) {
    const size_t actual = dayan_counts[name];
    if (actual != expected) {
      throw std::runtime_error("Dayan assignment count for " + name +
                               " is " + std::to_string(actual) +
                               ", expected " + std::to_string(expected));
    }
  }
  for (const auto &[name, count] : dayan_counts) {
    const bool allowed_by_single =
        !options.expected_operator.empty() && name == options.expected_operator;
    if (!allowed_by_single && options.expected_dayan_counts.count(name) == 0) {
      throw std::runtime_error("Dayan EP claimed unexpected operator " + name);
    }
  }
}

} // namespace

template <typename Inputs>
auto Benchmark(Ort::Session &session, Inputs &inputs, const Options &options,
               const char *label) {
  for (int i = 0; i < options.warmup; ++i)
    static_cast<void>(Run(session, inputs));
  std::vector<double> samples;
  Tensor output;
  for (int i = 0; i < options.iterations; ++i) {
    const auto start = std::chrono::steady_clock::now();
    output = Run(session, inputs);
    samples.push_back(std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count());
  }
  std::sort(samples.begin(), samples.end());
  double sum = 0;
  for (double value : samples) sum += value;
  std::cout << "PERF " << label << " warmup=" << options.warmup
            << " iterations=" << options.iterations
            << " mean_ms=" << sum / samples.size()
            << " median_ms=" << (samples[(samples.size()-1)/2] +
                                    samples[samples.size()/2]) / 2
            << " min_ms=" << samples.front() << " max_ms=" << samples.back()
            << std::endl;
  return output;
}

int main(int argc, char **argv) {
  try {
    const Options options = Parse(argc, argv);
    Ort::Env env(ORT_LOGGING_LEVEL_ERROR, "test-dayan-onnx-model");

    Ort::SessionOptions cpu_options;
    cpu_options.SetGraphOptimizationLevel(
        GraphOptimizationLevel::ORT_DISABLE_ALL);
    Ort::Session cpu_session(env, options.model.c_str(), cpu_options);
    auto inputs = LoadInputs(cpu_session, options.data_dir);
    const auto cpu = (options.iterations > 1 || options.warmup > 0)
        ? Benchmark(cpu_session, inputs, options, "CPU")
        : Run(cpu_session, inputs);

    env.RegisterExecutionProviderLibrary(kRegistrationName, options.plugin);
    {
      std::vector<Ort::ConstEpDevice> selected;
      for (const auto &device : env.GetEpDevices()) {
        if (std::string(device.EpName()) == kEpName)
          selected.push_back(device);
      }
      if (selected.size() != 1)
        throw std::runtime_error("expected exactly one Dayan EP device");

      Ort::SessionOptions session_options;
      session_options.SetGraphOptimizationLevel(
          GraphOptimizationLevel::ORT_DISABLE_ALL);
      session_options.AddConfigEntry("session.record_ep_graph_assignment_info",
                                     "1");
      std::unordered_map<std::string, std::string> ep_options{
          {"kernel_elf", options.kernel_elf}};
      if (!options.enabled_ops.empty())
        ep_options.emplace("enabled_ops", options.enabled_ops);
      session_options.AppendExecutionProvider_V2(env, selected, ep_options);
      Ort::Session session(env, options.model.c_str(), session_options);
      CheckAssignment(session, options);

      const auto output = (options.iterations > 1 || options.warmup > 0)
          ? Benchmark(session, inputs, options, "Dayan")
          : Run(session, inputs);
      const Comparison comparison =
          Compare(output, cpu, options.absolute, options.relative,
                  "CPU/Dayan", options.report_max_error_percent);
      std::cout << "CPU vs Dayan max_abs_diff=" << comparison.max_abs_diff;
      if (options.report_max_error_percent) {
        std::cout << " max_error_percent=" << comparison.max_error_percent
                  << "%";
      }
      std::cout << std::endl;
    }

    env.UnregisterExecutionProviderLibrary(kRegistrationName);
    std::cout << "PASS" << std::endl;
    return 0;
  } catch (const std::exception &exception) {
    std::cerr << "FAIL: " << exception.what() << std::endl;
    return 1;
  }
}
