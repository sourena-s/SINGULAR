// CUDA instantiation of the shared kernels (same templates as src/backend_cpu.cpp).
#include <cuda_runtime.h>

#include "backend.hpp"
#include "exec/cuda_exec.cuh"
#include "kernels/dense_impl.hpp"
#include "kernels/harmony_impl.hpp"
#include "kernels/knn_impl.hpp"
#include "kernels/pca_impl.hpp"
#include "kernels/umap_impl.hpp"
#include "singular/context.hpp"

namespace singular {

GpuInfo gpu_info() {
  static GpuInfo info = [] {
    GpuInfo g;
    g.compiled = true;
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess) {
      g.device_count = 0;
      g.error = cudaGetErrorString(e);
      cudaGetLastError();  // clear
      return g;
    }
    g.device_count = n;
    if (n > 0) {
      cudaDeviceProp p;
      if (cudaGetDeviceProperties(&p, 0) == cudaSuccess) {
        g.name = p.name;
        g.total_memory = p.totalGlobalMem;
      }
    } else {
      g.error = "no CUDA device found";
    }
    return g;
  }();
  return info;
}

namespace backend {
namespace cuda {

void pca(const float* A, int64_t n, int64_t p, const PcaParams& prm, PcaOutput& out) {
  CudaExec ex;
  kern::pca_any(ex, A, n, p, prm, out);
}

void knn(const float* X, int64_t n, int64_t d, int k, bool cosine, int32_t* idx, float* dist) {
  CudaExec ex;
  kern::knn_bruteforce(ex, X, n, d, k, cosine, idx, dist);
}

void umap_layout(const UmapLayoutInput& in, float* embedding) {
  CudaExec ex;
  kern::umap_optimize(ex, in, embedding);
}

void harmony(const float* Z, const HarmonyInput& in, const HarmonyParams& prm, float* Zcorr, HarmonyStats* stats) {
  CudaExec ex;
  kern::harmony_run(ex, Z, in, prm, Zcorr, stats);
}

void regress_scale(float* Y, int64_t n, int64_t g, const float* design, int p, const ScaleParams& sp,
                   float* mean_out, float* sd_out) {
  CudaExec ex;
  kern::regress_scale(ex, Y, n, g, design, p, sp, mean_out, sd_out);
}

void pearson_residual_var(const CsrMatrix& gc, const double* cell_tot, const double* gene_tot, double total,
                          double theta, double clip, double* var_out) {
  CudaExec ex;
  kern::pearson_residual_var(ex, gc, cell_tot, gene_tot, total, theta, clip, var_out);
}

void pearson_residuals(const CsrMatrix& gc, const std::vector<int64_t>& genes, const double* cell_tot,
                       const double* gene_tot, double total, double theta, double clip, float* out) {
  CudaExec ex;
  kern::pearson_residuals(ex, gc, genes, cell_tot, gene_tot, total, theta, clip, out);
}

}  // namespace cuda
}  // namespace backend
}  // namespace singular
