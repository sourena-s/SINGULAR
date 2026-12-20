#pragma once
// PCA solvers.
//  exact:      Gram matrix (one GEMM: A^T A or A A^T) + Lanczos with full
//              reorthogonalisation for the top k eigenpairs. Same answer as scanpy's
//              svd_solver='arpack' and Seurat's irlba, to solver tolerance.
//  randomized: Halko, Martinsson & Tropp (2011) with power iterations; for very large
//              inputs where the Gram matrix would not fit.
// Both are GEMM-bound and map directly onto cuBLAS.
#include <algorithm>
#include <cmath>

#include "backend.hpp"
#include "kernels/common.hpp"

namespace singular {
namespace kern {

// Centre the columns of the device matrix A (n x p); returns the total variance.
template <class Exec>
double center_columns(Exec& ex, float* Ad, int64_t n, int64_t p, bool center, backend::PcaOutput& out) {
  out.mean.assign((size_t)p, 0.0);
  if (center) {
    DBuf<float, Exec> ones(ex, (size_t)n), mu(ex, (size_t)p);
    fill(ex, ones.get(), n, 1.f);
    ex.gemm(false, false, 1, p, n, 1.f / (float)n, ones.get(), n, Ad, p, 0.f, mu.get(), p);
    float* m = mu.get();
    ex.for_each(n * p, [=] SG_HD(int64_t i) { Ad[i] -= m[i % p]; });
    std::vector<float> mh = mu.to_host();
    for (int64_t j = 0; j < p; ++j) out.mean[(size_t)j] = mh[(size_t)j];
  }
  return ex.sum(n * p, [=] SG_HD(int64_t i) { return (double)Ad[i] * (double)Ad[i]; }) /
         (double)std::max<int64_t>(n - 1, 1);
}

// Variances and deterministic signs (largest-magnitude loading of each component positive).
inline void finish_pca(int64_t n, int64_t p, int k, const std::vector<double>& s, double total_var,
                       backend::PcaOutput& out) {
  out.k = k;
  out.variance.resize((size_t)k);
  out.variance_ratio.resize((size_t)k);
  for (int j = 0; j < k; ++j) {
    out.variance[(size_t)j] = s[(size_t)j] * s[(size_t)j] / (double)std::max<int64_t>(n - 1, 1);
    out.variance_ratio[(size_t)j] = total_var > 0 ? out.variance[(size_t)j] / total_var : 0.0;
  }
  for (int j = 0; j < k; ++j) {
    int64_t best = 0;
    float bv = 0.f;
    for (int64_t r = 0; r < p; ++r) {
      float v = std::fabs(out.loadings[(size_t)(r * k + j)]);
      if (v > bv) {
        bv = v;
        best = r;
      }
    }
    if (out.loadings[(size_t)(best * k + j)] < 0) {
      for (int64_t r = 0; r < p; ++r) out.loadings[(size_t)(r * k + j)] *= -1.f;
      for (int64_t i = 0; i < n; ++i) out.scores[(size_t)(i * k + j)] *= -1.f;
    }
  }
}

template <class Exec>
void exact_pca(Exec& ex, const float* A_host, int64_t n, int64_t p, const backend::PcaParams& prm,
               backend::PcaOutput& out) {
  const int k = (int)std::min<int64_t>(prm.n_comps, std::min(n, p));
  if (k <= 0) throw Error("PCA: empty input");
  DBuf<float, Exec> A(ex, A_host, (size_t)(n * p));
  float* Ad = A.get();
  const double total_var = center_columns(ex, Ad, n, p, prm.center, out);
  const bool by_feature = p <= n;  // eigen-decompose the smaller Gram matrix
  const int64_t N = by_feature ? p : n;
  std::vector<double> Gd((size_t)(N * N));
  {
    DBuf<float, Exec> G(ex, (size_t)(N * N));
    if (by_feature)
      ex.gemm(true, false, p, p, n, 1.f, Ad, p, Ad, p, 0.f, G.get(), p);
    else
      ex.gemm(false, true, n, n, p, 1.f, Ad, p, Ad, p, 0.f, G.get(), n);
    std::vector<float> Gh = G.to_host();
    for (int64_t i = 0; i < N; ++i)
      for (int64_t j = 0; j < N; ++j)
        Gd[(size_t)(i * N + j)] = 0.5 * ((double)Gh[(size_t)(i * N + j)] + Gh[(size_t)(j * N + i)]);
  }
  std::vector<double> w, U;
  linalg::lanczos_topk(
      N, k,
      [&](const double* x, double* y) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < N; ++i) {
          const double* g = Gd.data() + i * N;
          double s = 0;
          for (int64_t j = 0; j < N; ++j) s += g[j] * x[j];
          y[i] = s;
        }
      },
      prm.seed, w, U);
  std::vector<double> s((size_t)k);
  for (int j = 0; j < k; ++j) s[(size_t)j] = std::sqrt(std::max(w[(size_t)j], 0.0));
  DBuf<float, Exec> S(ex, (size_t)(n * k)), L(ex, (size_t)(p * k));
  std::vector<float> M((size_t)(N * k));
  if (by_feature) {
    for (size_t t = 0; t < M.size(); ++t) M[t] = (float)U[t];
    L.upload(M);
    ex.gemm(false, false, n, k, p, 1.f, Ad, p, L.get(), k, 0.f, S.get(), k);
  } else {
    for (int64_t i = 0; i < N; ++i)
      for (int j = 0; j < k; ++j)
        M[(size_t)(i * k + j)] = (float)(s[(size_t)j] > 0 ? U[(size_t)(i * k + j)] / s[(size_t)j] : 0.0);
    DBuf<float, Exec> Md(ex, M);
    ex.gemm(true, false, p, k, n, 1.f, Ad, p, Md.get(), k, 0.f, L.get(), k);
    for (int64_t i = 0; i < N; ++i)
      for (int j = 0; j < k; ++j) M[(size_t)(i * k + j)] = (float)(U[(size_t)(i * k + j)] * s[(size_t)j]);
    S.upload(M);
  }
  out.scores = S.to_host();
  out.loadings = L.to_host();
  finish_pca(n, p, k, s, total_var, out);
}

template <class Exec>
void randomized_pca(Exec& ex, const float* A_host, int64_t n, int64_t p, const backend::PcaParams& prm,
                    backend::PcaOutput& out) {
  const int64_t mn = std::min(n, p);
  const int k = (int)std::min<int64_t>(prm.n_comps, mn);
  const int l = (int)std::min<int64_t>(k + prm.oversample, mn);
  if (k <= 0) throw Error("PCA: empty input");

  DBuf<float, Exec> A(ex, A_host, (size_t)(n * p));
  float* Ad = A.get();
  const double total_var = center_columns(ex, Ad, n, p, prm.center, out);

  DBuf<float, Exec> Om(ex, gaussian_matrix(p, l, prm.seed ^ 0x5ca1ab1eull));
  DBuf<float, Exec> Y(ex, (size_t)(n * l)), Z(ex, (size_t)(p * l));
  DBuf<float, Exec> tmp(ex, (size_t)(std::max(n, p) * l)), G(ex, (size_t)l * l), M(ex, (size_t)l * l);

  ex.gemm(false, false, n, l, p, 1.f, Ad, p, Om.get(), l, 0.f, Y.get(), l);
  orthonormalize(ex, Y.get(), n, l, tmp.get(), G.get(), M.get());
  for (int it = 0; it < prm.n_iter; ++it) {
    ex.gemm(true, false, p, l, n, 1.f, Ad, p, Y.get(), l, 0.f, Z.get(), l);
    orthonormalize(ex, Z.get(), p, l, tmp.get(), G.get(), M.get());
    ex.gemm(false, false, n, l, p, 1.f, Ad, p, Z.get(), l, 0.f, Y.get(), l);
    orthonormalize(ex, Y.get(), n, l, tmp.get(), G.get(), M.get());
  }
  // B^T = A^T Y (p x l);  B B^T = Ub S^2 Ub^T.
  ex.gemm(true, false, p, l, n, 1.f, Ad, p, Y.get(), l, 0.f, Z.get(), l);
  ex.gemm(true, false, l, l, p, 1.f, Z.get(), l, Z.get(), l, 0.f, G.get(), l);
  std::vector<float> Gh = G.to_host();
  std::vector<double> Gd((size_t)l * l);
  for (int i = 0; i < l; ++i)
    for (int j = 0; j < l; ++j) Gd[(size_t)i * l + j] = 0.5 * ((double)Gh[(size_t)i * l + j] + Gh[(size_t)j * l + i]);
  std::vector<double> w, Ub;
  linalg::sym_eig(Gd, l, w, Ub);

  std::vector<double> s((size_t)k);
  for (int j = 0; j < k; ++j) s[(size_t)j] = std::sqrt(std::max(w[(size_t)j], 0.0));
  std::vector<float> M1((size_t)l * k), M2((size_t)l * k);
  for (int i = 0; i < l; ++i)
    for (int j = 0; j < k; ++j) {
      double u = Ub[(size_t)i * l + j];
      M1[(size_t)i * k + j] = (float)(u * s[(size_t)j]);
      M2[(size_t)i * k + j] = (float)(s[(size_t)j] > 0 ? u / s[(size_t)j] : 0.0);
    }
  DBuf<float, Exec> M1d(ex, M1), M2d(ex, M2), S(ex, (size_t)(n * k)), L(ex, (size_t)(p * k));
  ex.gemm(false, false, n, k, l, 1.f, Y.get(), l, M1d.get(), k, 0.f, S.get(), k);
  ex.gemm(false, false, p, k, l, 1.f, Z.get(), l, M2d.get(), k, 0.f, L.get(), k);
  out.scores = S.to_host();
  out.loadings = L.to_host();
  finish_pca(n, p, k, s, total_var, out);
}

template <class Exec>
void pca_any(Exec& ex, const float* A, int64_t n, int64_t p, const backend::PcaParams& prm, backend::PcaOutput& out) {
  const bool exact = prm.solver == 1 || (prm.solver == 0 && std::min(n, p) <= 10000);
  if (exact)
    exact_pca(ex, A, n, p, prm, out);
  else
    randomized_pca(ex, A, n, p, prm, out);
}

}  // namespace kern
}  // namespace singular
