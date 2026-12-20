#pragma once
// Building blocks shared by the templated kernels.
#include <cmath>
#include <random>
#include <vector>

#include "exec/buffer.hpp"
#include "exec/hd.hpp"
#include "linalg/small.hpp"
#include "singular/types.hpp"

namespace singular {
namespace kern {

template <class Exec>
void fill(Exec& ex, float* p, int64_t n, float v) {
  ex.for_each(n, [=] SG_HD(int64_t i) { p[i] = v; });
}

// L2-normalise each row of an n x d row-major matrix (zero rows stay zero).
template <class Exec>
void normalize_rows(Exec& ex, const float* src, float* dst, int64_t n, int64_t d) {
  ex.for_each(n, [=] SG_HD(int64_t i) {
    const float* s = src + i * d;
    float* o = dst + i * d;
    float acc = 0.f;
    for (int64_t j = 0; j < d; ++j) acc += s[j] * s[j];
    float inv = acc > 0.f ? 1.f / sqrtf(acc) : 0.f;
    for (int64_t j = 0; j < d; ++j) o[j] = s[j] * inv;
  });
}

// Column means and standard deviations (ddof = 1) of an n x g row-major matrix.
template <class Exec>
void column_moments(Exec& ex, const float* Y, int64_t n, int64_t g, float* mean, float* sd) {
  if constexpr (Exec::is_gpu) {
    // One thread per column: neighbouring threads read neighbouring addresses.
    ex.for_each(g, [=] SG_HD(int64_t j) {
      double s = 0;
      for (int64_t i = 0; i < n; ++i) s += Y[i * g + j];
      double m = n > 0 ? s / (double)n : 0.0;
      double ss = 0;
      for (int64_t i = 0; i < n; ++i) {
        double t = Y[i * g + j] - m;
        ss += t * t;
      }
      mean[j] = (float)m;
      sd[j] = (float)(n > 1 ? sqrt(ss / (double)(n - 1)) : 0.0);
    });
  } else {
    // Blocks of 64 columns per thread: rows are read contiguously.
    const int64_t BW = 64;
    const int64_t nb = (g + BW - 1) / BW;
    ex.for_each(nb, [=](int64_t b) {
      const int64_t j0 = b * BW, j1 = j0 + BW < g ? j0 + BW : g, w = j1 - j0;
      double s[64] = {0}, ss[64] = {0};
      for (int64_t i = 0; i < n; ++i) {
        const float* r = Y + i * g + j0;
        for (int64_t t = 0; t < w; ++t) s[t] += r[t];
      }
      double m[64];
      for (int64_t t = 0; t < w; ++t) m[t] = n > 0 ? s[t] / (double)n : 0.0;
      for (int64_t i = 0; i < n; ++i) {
        const float* r = Y + i * g + j0;
        for (int64_t t = 0; t < w; ++t) {
          double d = r[t] - m[t];
          ss[t] += d * d;
        }
      }
      for (int64_t t = 0; t < w; ++t) {
        mean[j0 + t] = (float)m[t];
        sd[j0 + t] = (float)(n > 1 ? std::sqrt(ss[t] / (double)(n - 1)) : 0.0);
      }
    });
  }
}

// Orthonormalise the columns of Y (n x l) in place: CholeskyQR2, with an eigen-based
// fallback when the Gram matrix is numerically singular.
template <class Exec>
void orthonormalize(Exec& ex, float* Y, int64_t n, int l, float* tmp, float* G, float* M) {
  std::vector<float> Gh((size_t)l * l), Mh((size_t)l * l);
  for (int pass = 0; pass < 2; ++pass) {
    ex.gemm(true, false, l, l, n, 1.f, Y, l, Y, l, 0.f, G, l);
    ex.d2h(Gh.data(), G, Gh.size() * sizeof(float));
    std::vector<double> A((size_t)l * l);
    for (int i = 0; i < l; ++i)
      for (int j = 0; j < l; ++j) A[(size_t)i * l + j] = 0.5 * ((double)Gh[(size_t)i * l + j] + Gh[(size_t)j * l + i]);
    std::vector<double> L = A;
    if (linalg::cholesky(L, l)) {
      linalg::lower_inverse(L, l);  // L^-1; R^-1 = (L^-1)^T
      for (int i = 0; i < l; ++i)
        for (int j = 0; j < l; ++j) Mh[(size_t)i * l + j] = (float)L[(size_t)j * l + i];
    } else {
      std::vector<double> w, V;
      linalg::sym_eig(A, l, w, V);
      double wmax = w.empty() ? 0 : w[0];
      for (int i = 0; i < l; ++i)
        for (int j = 0; j < l; ++j) {
          double lam = w[(size_t)j];
          double s = lam > wmax * 1e-10 && lam > 0 ? 1.0 / std::sqrt(lam) : 0.0;
          Mh[(size_t)i * l + j] = (float)(V[(size_t)i * l + j] * s);
        }
    }
    ex.h2d(M, Mh.data(), Mh.size() * sizeof(float));
    ex.gemm(false, false, n, l, l, 1.f, Y, l, M, l, 0.f, tmp, l);
    ex.d2d(Y, tmp, (size_t)n * l * sizeof(float));
  }
}

inline std::vector<float> gaussian_matrix(int64_t rows, int64_t cols, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<float> m((size_t)(rows * cols));
  for (auto& x : m) x = nd(rng);
  return m;
}

}  // namespace kern
}  // namespace singular
