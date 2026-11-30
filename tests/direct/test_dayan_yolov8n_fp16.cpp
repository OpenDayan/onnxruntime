#include "runtime/device_context.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
template <typename T> std::vector<T> Read(const char *path, size_t count) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  std::vector<T> data(count);
  if (file.tellg() != static_cast<std::streamoff>(count * sizeof(T)) ||
      !file.seekg(0).read(reinterpret_cast<char *>(data.data()), count * sizeof(T)))
    throw std::runtime_error(std::string("invalid fixture: ") + path);
  return data;
}
}

int main(int argc, char **argv) {
  if ((argc != 4 && argc != 5) ||
      (argc == 5 && std::string(argv[4]) != "seq" && std::string(argv[4]) != "fused")) {
    std::fprintf(stderr, "usage: %s FIXTURE INPUT_NCHW_F32 OPS_SAVE_XYWH_F32 [seq|fused]\n", argv[0]);
    return 2;
  }
  constexpr size_t positions = 8400;
  try {
    const auto input = Read<float>(argv[2], 3 * 640 * 640);
    const auto reference = Read<float>(argv[3], positions * 96);
    std::vector<float> output(positions * 84);
    dayan::DeviceContext context("");
    for (int run = 0; run < 3; ++run) {
      const auto start = std::chrono::steady_clock::now();
      const auto cycles = context.RunYolov8nFp16(input.data(), output.data(), argv[1],
                                                 argc == 5 && std::string(argv[4]) == "fused");
      const auto wall =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      size_t differences = 0;
      for (size_t i = 0; i < positions; ++i) {
        const float *p = reference.data() + i * 96;
        const float corners[] = {p[0] - 0.5f * p[2], p[1] - 0.5f * p[3], p[0] + 0.5f * p[2],
                                 p[1] + 0.5f * p[3]};
        for (size_t c = 0; c < 84; ++c) {
          const float actual = output[c * positions + i];
          differences += !std::isfinite(actual) || actual != (c < 4 ? corners[c] : p[c + 12]);
        }
      }
      std::printf("run=%d cycles=%llu wall_ms=%.3f unequal=%zu\n", run, static_cast<unsigned long long>(cycles),
                  wall, differences);
      if (differences != 0)
        return 1;
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}
