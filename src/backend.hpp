#pragma once
// Compute backends. Every function exists twice with the same signature:
//   singular::backend::cpu::*   (OpenMP, always built)
//   singular::backend::cuda::*  (CUDA + cuBLAS; throws when built without CUDA)
// Both are instantiations of the same templated kernels in src/kernels/*.hpp, so the
// GPU code path runs exactly the arithmetic that the CPU tests exercise.
// All pointers here are host pointers; the CUDA versions move data to and from the GPU.
#include <cstdint>
#include <vector>

#include "singular/types.hpp"

namespace singular {
namespace backend {

struct PcaParams {
  int n_comps = 50;
  int oversample = 20;
  int n_iter = 7;     // power iterations
  bool center = true;
  uint64_t seed = 0;
  int solver = 0;     // 0 auto, 1 exact (Gram matrix + Lanczos, like ARPACK), 2 randomized
};

struct PcaOutput {
  std::vector<float> scores;     // n x k
  std::vector<float> loadings;   // p x k
  std::vector<double> variance;  // k
  std::vector<double> variance_ratio;
  std::vector<double> mean;      // p (column means removed)
  int k = 0;
};

struct UmapLayoutInput {
  int64_t n = 0;
  int dim = 2;
  std::vector<int32_t> head, tail;
  std::vector<float> epochs_per_sample;
  int n_epochs = 200;
  float a = 1.577f, b = 0.895f;
  float gamma = 1.f;            // repulsion strength
  float initial_alpha = 1.f;    // learning rate
  int negative_sample_rate = 5;
  uint64_t seed = 0;
  bool move_other = true;
};

struct HarmonyInput {
  int64_t n = 0;
  int d = 0;
  int n_cov = 1;                  // number of batch covariates
  std::vector<int32_t> level;     // n x n_cov, global level index of each cell per covariate
  int n_levels = 0;               // total levels over all covariates
  std::vector<int32_t> level_cov; // covariate of each level
};

struct HarmonyParams {
  int nclust = 0;                 // 0 = min(round(n/30), 100)
  std::vector<double> theta;      // per covariate (default 2)
  std::vector<double> lambda;     // per covariate (default 1)
  double sigma = 0.1;
  int max_iter_harmony = 10;
  int max_iter_kmeans = 20;
  double eps_cluster = 1e-5;
  double eps_harmony = 1e-4;
  double block_size = 0.05;
  int kmeans_n_init = 5;
  int kmeans_max_iter = 25;
  uint64_t seed = 0;
};

struct HarmonyStats {
  int iterations = 0;
  bool converged = false;
  std::vector<double> objective;
};

struct ScaleParams {
  bool center = true;
  bool scale = true;
  float max_value = 10.f;  // <= 0: no clipping
  bool clip_lower = false; // also clip at -max_value
};

#define SINGULAR_BACKEND_DECLS                                                                                  \
  void pca(const float* A, int64_t n, int64_t p, const PcaParams& prm, PcaOutput& out);                        \
  void knn(const float* X, int64_t n, int64_t d, int k, bool cosine, int32_t* idx, float* dist);              \
  void umap_layout(const UmapLayoutInput& in, float* embedding);                                              \
  void harmony(const float* Z, const HarmonyInput& in, const HarmonyParams& prm, float* Zcorr,                \
               HarmonyStats* stats);                                                                          \
  void regress_scale(float* Y, int64_t n, int64_t g, const float* design, int p, const ScaleParams& sp,       \
                     float* mean_out, float* sd_out);                                                         \
  void pearson_residual_var(const CsrMatrix& genes_by_cells, const double* cell_tot, const double* gene_tot,  \
                            double total, double theta, double clip, double* var_out);                        \
  void pearson_residuals(const CsrMatrix& genes_by_cells, const std::vector<int64_t>& genes,                  \
                         const double* cell_tot, const double* gene_tot, double total, double theta,          \
                         double clip, float* out);

namespace cpu {
SINGULAR_BACKEND_DECLS
}
namespace cuda {
SINGULAR_BACKEND_DECLS
}

}  // namespace backend
}  // namespace singular
