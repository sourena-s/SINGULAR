#include "linalg/gemm.hpp"

#include <algorithm>
#include <climits>
#include <vector>

#ifdef SINGULAR_HAVE_BLAS
extern "C" void sgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
                       const float* alpha, const float* a, const int* lda, const float* b, const int* ldb,
                       const float* beta, float* c, const int* ldc);
#endif

namespace singular {
namespace linalg {

namespace {

constexpr int MR = 4;     // micro-tile rows
constexpr int NR = 16;    // micro-tile cols (2 AVX2 / 1 AVX-512 register)
constexpr int64_t KC = 256;
constexpr int64_t NC = 1024;
constexpr int64_t MC = 128;
constexpr int64_t SMALL_M = 4096;

inline float opA(const float* A, int64_t lda, bool ta, int64_t i, int64_t p) {
  return ta ? A[p * lda + i] : A[i * lda + p];
}
inline float opB(const float* B, int64_t ldb, bool tb, int64_t p, int64_t j) {
  return tb ? B[j * ldb + p] : B[p * ldb + j];
}

// Pack rows [i0, i0+MR) x cols [p0, p0+kc) of alpha*op(A) into an MR-interleaved panel.
inline void pack_a_panel(float* dst, const float* A, int64_t lda, bool ta, int64_t m, int64_t i0, int64_t p0,
                         int64_t kc, float alpha) {
  const int64_t rows = std::min<int64_t>(MR, m - i0);
  if (!ta) {
    for (int r = 0; r < MR; ++r) {
      if (r < rows) {
        const float* src = A + (i0 + r) * lda + p0;
        for (int64_t p = 0; p < kc; ++p) dst[p * MR + r] = alpha * src[p];
      } else {
        for (int64_t p = 0; p < kc; ++p) dst[p * MR + r] = 0.f;
      }
    }
  } else {
    for (int64_t p = 0; p < kc; ++p) {
      const float* src = A + (p0 + p) * lda + i0;
      for (int r = 0; r < MR; ++r) dst[p * MR + r] = r < rows ? alpha * src[r] : 0.f;
    }
  }
}

inline void pack_b_panel(float* dst, const float* B, int64_t ldb, bool tb, int64_t n, int64_t j0, int64_t p0,
                         int64_t kc) {
  const int64_t cols = std::min<int64_t>(NR, n - j0);
  if (!tb) {
    for (int64_t p = 0; p < kc; ++p) {
      const float* src = B + (p0 + p) * ldb + j0;
      float* d = dst + p * NR;
      for (int c = 0; c < NR; ++c) d[c] = c < cols ? src[c] : 0.f;
    }
  } else {
    for (int c = 0; c < NR; ++c) {
      if (c < cols) {
        const float* src = B + (j0 + c) * ldb + p0;
        for (int64_t p = 0; p < kc; ++p) dst[p * NR + c] = src[p];
      } else {
        for (int64_t p = 0; p < kc; ++p) dst[p * NR + c] = 0.f;
      }
    }
  }
}

inline void micro_kernel(int64_t kc, const float* __restrict__ a, const float* __restrict__ b, float* C, int64_t ldc,
                         int64_t rows, int64_t cols) {
  float acc[MR][NR];
  for (int r = 0; r < MR; ++r)
    for (int c = 0; c < NR; ++c) acc[r][c] = 0.f;
  for (int64_t p = 0; p < kc; ++p) {
    const float* bp = b + p * NR;
    const float* ap = a + p * MR;
#pragma GCC unroll 4
    for (int r = 0; r < MR; ++r) {
      const float av = ap[r];
#pragma GCC unroll 16
      for (int c = 0; c < NR; ++c) acc[r][c] += av * bp[c];
    }
  }
  if (rows == MR && cols == NR) {
    for (int r = 0; r < MR; ++r) {
      float* crow = C + r * ldc;
      for (int c = 0; c < NR; ++c) crow[c] += acc[r][c];
    }
  } else {
    for (int64_t r = 0; r < rows; ++r) {
      float* crow = C + r * ldc;
      for (int64_t c = 0; c < cols; ++c) crow[c] += acc[r][c];
    }
  }
}

void scale_c(int64_t m, int64_t n, float beta, float* C, int64_t ldc) {
  if (beta == 1.f) return;
#pragma omp parallel for schedule(static) if (m * n > 65536)
  for (int64_t i = 0; i < m; ++i) {
    float* row = C + i * ldc;
    if (beta == 0.f)
      for (int64_t j = 0; j < n; ++j) row[j] = 0.f;
    else
      for (int64_t j = 0; j < n; ++j) row[j] *= beta;
  }
}

void blocked_sgemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
                   const float* B, int64_t ldb, float* C, int64_t ldc) {
  std::vector<float> bpack((size_t)(((NC + NR - 1) / NR) * NR * KC));
  std::vector<float> apack_all;
  const bool small_m = m <= SMALL_M;
  if (small_m) apack_all.resize((size_t)(((m + MR - 1) / MR) * MR * KC));

  for (int64_t jc = 0; jc < n; jc += NC) {
    const int64_t nc = std::min(NC, n - jc);
    const int64_t np = (nc + NR - 1) / NR;
    for (int64_t pc = 0; pc < k; pc += KC) {
      const int64_t kc = std::min(KC, k - pc);
      float* bp = bpack.data();
#pragma omp parallel for schedule(static) if (np * kc > 4096)
      for (int64_t jp = 0; jp < np; ++jp) pack_b_panel(bp + jp * kc * NR, B, ldb, tb, n, jc + jp * NR, pc, kc);

      if (small_m) {
        const int64_t mp = (m + MR - 1) / MR;
        float* ap = apack_all.data();
#pragma omp parallel for schedule(static) if (mp * kc > 4096)
        for (int64_t ip = 0; ip < mp; ++ip) pack_a_panel(ap + ip * kc * MR, A, lda, ta, m, ip * MR, pc, kc, alpha);
        const int64_t tasks = mp * np;
#pragma omp parallel for schedule(static) if (tasks * kc > 32768)
        for (int64_t t = 0; t < tasks; ++t) {
          const int64_t ip = t % mp, jp = t / mp;
          const int64_t i0 = ip * MR, j0 = jc + jp * NR;
          micro_kernel(kc, ap + ip * kc * MR, bp + jp * kc * NR, C + i0 * ldc + j0, ldc,
                       std::min<int64_t>(MR, m - i0), std::min<int64_t>(NR, n - j0));
        }
      } else {
        const int64_t nblocks = (m + MC - 1) / MC;
#pragma omp parallel
        {
          std::vector<float> apack((size_t)(MC * KC));
#pragma omp for schedule(dynamic, 1)
          for (int64_t ib = 0; ib < nblocks; ++ib) {
            const int64_t ic = ib * MC;
            const int64_t mc = std::min(MC, m - ic);
            const int64_t mp = (mc + MR - 1) / MR;
            for (int64_t ip = 0; ip < mp; ++ip)
              pack_a_panel(apack.data() + ip * kc * MR, A, lda, ta, m, ic + ip * MR, pc, kc, alpha);
            for (int64_t jp = 0; jp < np; ++jp) {
              const int64_t j0 = jc + jp * NR;
              for (int64_t ip = 0; ip < mp; ++ip) {
                const int64_t i0 = ic + ip * MR;
                micro_kernel(kc, apack.data() + ip * kc * MR, bp + jp * kc * NR, C + i0 * ldc + j0, ldc,
                             std::min<int64_t>(MR, m - i0), std::min<int64_t>(NR, n - j0));
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace

bool using_system_blas() {
#ifdef SINGULAR_HAVE_BLAS
  return true;
#else
  return false;
#endif
}

void sgemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
           const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
  if (m <= 0 || n <= 0) return;
#ifdef SINGULAR_HAVE_BLAS
  if (m < INT_MAX && n < INT_MAX && k < INT_MAX && lda < INT_MAX && ldb < INT_MAX && ldc < INT_MAX) {
    // Column-major view: C^T = op(B)^T op(A)^T.
    const int M = (int)n, N = (int)m, K = (int)k, LDA = (int)ldb, LDB = (int)lda, LDC = (int)ldc;
    const char TA = tb ? 'T' : 'N', TB = ta ? 'T' : 'N';
    if (k == 0) {
      scale_c(m, n, beta, C, ldc);
      return;
    }
    sgemm_(&TA, &TB, &M, &N, &K, &alpha, B, &LDA, A, &LDB, &beta, C, &LDC);
    return;
  }
#endif
  scale_c(m, n, beta, C, ldc);
  if (k <= 0 || alpha == 0.f) return;
  blocked_sgemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, C, ldc);
}

void sgemm_reference(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
                     const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
  for (int64_t i = 0; i < m; ++i)
    for (int64_t j = 0; j < n; ++j) {
      double s = 0;
      for (int64_t p = 0; p < k; ++p) s += (double)opA(A, lda, ta, i, p) * opB(B, ldb, tb, p, j);
      float prev = beta == 0.f ? 0.f : beta * C[i * ldc + j];
      C[i * ldc + j] = prev + alpha * (float)s;
    }
}

}  // namespace linalg
}  // namespace singular
