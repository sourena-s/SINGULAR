// Used when SINGULAR is built without CUDA: GPU entry points report that they are
// unavailable, so Context::dispatch always takes the CPU path.
#include "backend.hpp"
#include "singular/context.hpp"

namespace singular {

GpuInfo gpu_info() {
  static GpuInfo info = [] {
    GpuInfo g;
    g.compiled = false;
    g.error = "built without CUDA";
    return g;
  }();
  return info;
}

namespace backend {
namespace cuda {

[[noreturn]] static void unavailable() { throw Error("SINGULAR was built without CUDA support"); }

void pca(const float*, int64_t, int64_t, const PcaParams&, PcaOutput&) { unavailable(); }
void knn(const float*, int64_t, int64_t, int, bool, int32_t*, float*) { unavailable(); }
void umap_layout(const UmapLayoutInput&, float*) { unavailable(); }
void harmony(const float*, const HarmonyInput&, const HarmonyParams&, float*, HarmonyStats*) { unavailable(); }
void regress_scale(float*, int64_t, int64_t, const float*, int, const ScaleParams&, float*, float*) { unavailable(); }
void pearson_residual_var(const CsrMatrix&, const double*, const double*, double, double, double, double*) {
  unavailable();
}
void pearson_residuals(const CsrMatrix&, const std::vector<int64_t>&, const double*, const double*, double, double,
                       double, float*) {
  unavailable();
}

}  // namespace cuda
}  // namespace backend
}  // namespace singular
