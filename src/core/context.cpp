#include "singular/context.hpp"

#include <cstdio>
#include <iostream>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace singular {

Context::Context() {}

bool Context::gpu_available() const {
  const GpuInfo& g = gpu_info();
  return g.compiled && g.device_count > 0;
}

bool Context::use_gpu() const {
  if (device == Device::CPU) return false;
  bool ok = gpu_available();
  if (device == Device::CUDA && !ok && !warned_no_gpu_) {
    const GpuInfo& g = gpu_info();
    warn(std::string("CUDA requested but unavailable (") + (g.compiled ? g.error : "built without CUDA") +
         "); using CPU");
    warned_no_gpu_ = true;
  }
  return ok;
}

void Context::apply_threads() const {
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#endif
}

void Context::log(const std::string& msg) const {
  if (verbose >= 1) std::cerr << "[singular] " << msg << std::endl;
}
void Context::detail(const std::string& msg) const {
  if (verbose >= 2) std::cerr << "[singular]   " << msg << std::endl;
}
void Context::warn(const std::string& msg) const { std::cerr << "[singular] WARNING: " << msg << std::endl; }

void Context::dispatch(const std::string& step, const std::function<void()>& gpu,
                       const std::function<void()>& cpu) {
  using clk = std::chrono::steady_clock;
  if (use_gpu()) {
    auto t0 = clk::now();
    try {
      gpu();
      double s = std::chrono::duration<double>(clk::now() - t0).count();
      timings.push_back({step, "cuda", s});
      detail(step + " on cuda: " + std::to_string(s) + " s");
      return;
    } catch (const std::exception& e) {
      if (!gpu_fallback) throw;
      warn(step + " failed on GPU (" + e.what() + "); falling back to CPU");
    }
  }
  run_cpu(step, cpu);
}

void Context::run_cpu(const std::string& step, const std::function<void()>& cpu) {
  using clk = std::chrono::steady_clock;
  auto t0 = clk::now();
  cpu();
  double s = std::chrono::duration<double>(clk::now() - t0).count();
  timings.push_back({step, "cpu", s});
  detail(step + " on cpu: " + std::to_string(s) + " s");
}

const char* device_name(Device d) {
  switch (d) {
    case Device::Auto: return "auto";
    case Device::CPU: return "cpu";
    case Device::CUDA: return "cuda";
  }
  return "?";
}

Device parse_device(const std::string& s) {
  if (s == "auto") return Device::Auto;
  if (s == "cpu") return Device::CPU;
  if (s == "cuda" || s == "gpu") return Device::CUDA;
  throw Error("unknown device '" + s + "' (use auto, cpu or cuda)");
}

}  // namespace singular
