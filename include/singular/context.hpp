#pragma once
// Run context: device selection, threads, seed, logging and per-step timings.
//
// Device::Auto uses the GPU when SINGULAR was built with CUDA and a device is present,
// otherwise the CPU. Device::CUDA on a machine without a usable GPU falls back to the
// CPU with a warning. If a GPU step throws (out of memory, driver error), the step is
// re-run on the CPU unless gpu_fallback is false.
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <vector>

#include "singular/types.hpp"

namespace singular {

enum class Device { Auto, CPU, CUDA };

struct GpuInfo {
  bool compiled = false;  // built with CUDA
  int device_count = 0;
  std::string name;
  size_t total_memory = 0;
  std::string error;  // why no GPU is usable, if any
};

GpuInfo gpu_info();  // cached after the first call

struct StepTiming {
  std::string step;
  std::string backend;  // "cpu" or "cuda"
  double seconds = 0;
};

struct Context {
  Device device = Device::Auto;
  int threads = 0;       // 0 = OpenMP default
  uint64_t seed = 0;
  int verbose = 1;       // 0 silent, 1 steps, 2 detail
  bool gpu_fallback = true;
  std::vector<StepTiming> timings;

  Context();
  bool gpu_available() const;
  bool use_gpu() const;  // resolved choice for the next GPU-capable step
  void apply_threads() const;

  void log(const std::string& msg) const;
  void detail(const std::string& msg) const;
  void warn(const std::string& msg) const;

  // Run `gpu` when the GPU is selected, else `cpu`. Falls back to `cpu` if `gpu` throws.
  void dispatch(const std::string& step, const std::function<void()>& gpu, const std::function<void()>& cpu);
  // CPU-only step, timed.
  void run_cpu(const std::string& step, const std::function<void()>& cpu);

 private:
  mutable bool warned_no_gpu_ = false;
};

const char* device_name(Device d);
Device parse_device(const std::string& s);

}  // namespace singular
