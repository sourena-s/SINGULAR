#pragma once
#include <cstdint>

namespace singular {
namespace linalg {

// Row-major single-precision GEMM: C[m x n] = alpha * op(A) * op(B) + beta * C.
// op(A) is m x k; A is stored m x k (lda >= k) or, when ta, k x m (lda >= m).
// Uses the system BLAS when SINGULAR_HAVE_BLAS is defined, else a cache-blocked,
// OpenMP-parallel kernel.
void sgemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
           const float* B, int64_t ldb, float beta, float* C, int64_t ldc);

// Straightforward reference implementation (used by tests).
void sgemm_reference(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
                     const float* B, int64_t ldb, float beta, float* C, int64_t ldc);

bool using_system_blas();

}  // namespace linalg
}  // namespace singular
