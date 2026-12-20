#pragma once
// CPU execution policy: OpenMP loops + blocked SGEMM (or system BLAS when available).
#include <cstdlib>
#include <cstring>
#include <new>

#include "exec/hd.hpp"
#include "linalg/gemm.hpp"

namespace singular {

struct CpuExec {
  static constexpr bool is_gpu = false;
  static constexpr const char* name = "cpu";

  void* alloc_bytes(size_t b) {
    void* p = std::malloc(b ? b : 1);
    if (!p) throw std::bad_alloc();
    return p;
  }
  void free_bytes(void* p) { std::free(p); }
  void h2d(void* d, const void* h, size_t b) {
    if (b) std::memcpy(d, h, b);
  }
  void d2h(void* h, const void* d, size_t b) {
    if (b) std::memcpy(h, d, b);
  }
  void d2d(void* dst, const void* src, size_t b) {
    if (b) std::memcpy(dst, src, b);
  }
  void zero(void* d, size_t b) {
    if (b) std::memset(d, 0, b);
  }

  template <class F>
  void for_each(int64_t n, F f) {
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < n; ++i) f(i);
  }

  // For loops with very uneven work per index.
  template <class F>
  void for_each_dyn(int64_t n, F f) {
#pragma omp parallel for schedule(dynamic, 16)
    for (int64_t i = 0; i < n; ++i) f(i);
  }

  template <class F>
  double sum(int64_t n, F f) {
    double s = 0;
#pragma omp parallel for schedule(static) reduction(+ : s)
    for (int64_t i = 0; i < n; ++i) s += (double)f(i);
    return s;
  }

  // Row-major C[m x n] = alpha * op(A) * op(B) + beta * C.
  void gemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
            const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    linalg::sgemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc);
  }

  void sync() {}
};

}  // namespace singular
