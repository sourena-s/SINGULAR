#pragma once
// CUDA execution policy: grid-stride kernels for the shared lambdas, cuBLAS for GEMM.
// Only included from .cu files.
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <string>

#include "exec/hd.hpp"
#include "singular/types.hpp"

#define SG_CUDA_CHECK(x)                                                                                    \
  do {                                                                                                      \
    cudaError_t e_ = (x);                                                                                   \
    if (e_ != cudaSuccess)                                                                                  \
      throw ::singular::Error(std::string("CUDA error: ") + cudaGetErrorString(e_) + " (" + __FILE__ + ":" + \
                              std::to_string(__LINE__) + ")");                                              \
  } while (0)

#define SG_CUBLAS_CHECK(x)                                                                                   \
  do {                                                                                                       \
    cublasStatus_t s_ = (x);                                                                                 \
    if (s_ != CUBLAS_STATUS_SUCCESS)                                                                         \
      throw ::singular::Error(std::string("cuBLAS error ") + std::to_string((int)s_) + " (" + __FILE__ + ":" + \
                              std::to_string(__LINE__) + ")");                                               \
  } while (0)

namespace singular {

template <class F>
__global__ void sg_for_each_kernel(int64_t n, F f) {
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)blockDim.x * gridDim.x) f(i);
}

template <class F>
__global__ void sg_sum_kernel(int64_t n, F f, double* out) {
  __shared__ double sh[256];
  double s = 0;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t)blockDim.x * gridDim.x)
    s += (double)f(i);
  sh[threadIdx.x] = s;
  __syncthreads();
  for (int o = blockDim.x / 2; o > 0; o >>= 1) {
    if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(out, sh[0]);
}

struct CudaExec {
  static constexpr bool is_gpu = true;
  static constexpr const char* name = "cuda";
  static constexpr int kBlock = 256;

  cublasHandle_t blas = nullptr;
  double* d_acc = nullptr;

  CudaExec() {
    SG_CUBLAS_CHECK(cublasCreate(&blas));
    SG_CUDA_CHECK(cudaMalloc(&d_acc, sizeof(double)));
  }
  ~CudaExec() {
    if (blas) cublasDestroy(blas);
    if (d_acc) cudaFree(d_acc);
  }
  CudaExec(const CudaExec&) = delete;
  CudaExec& operator=(const CudaExec&) = delete;

  void* alloc_bytes(size_t b) {
    void* p = nullptr;
    SG_CUDA_CHECK(cudaMalloc(&p, b ? b : 1));
    return p;
  }
  void free_bytes(void* p) { cudaFree(p); }
  void h2d(void* d, const void* h, size_t b) {
    if (b) SG_CUDA_CHECK(cudaMemcpy(d, h, b, cudaMemcpyHostToDevice));
  }
  void d2h(void* h, const void* d, size_t b) {
    if (b) SG_CUDA_CHECK(cudaMemcpy(h, d, b, cudaMemcpyDeviceToHost));
  }
  void d2d(void* dst, const void* src, size_t b) {
    if (b) SG_CUDA_CHECK(cudaMemcpy(dst, src, b, cudaMemcpyDeviceToDevice));
  }
  void zero(void* d, size_t b) {
    if (b) SG_CUDA_CHECK(cudaMemset(d, 0, b));
  }

  static unsigned grid_for(int64_t n) {
    int64_t g = (n + kBlock - 1) / kBlock;
    if (g > (1 << 20)) g = 1 << 20;
    return (unsigned)(g < 1 ? 1 : g);
  }

  template <class F>
  void for_each(int64_t n, F f) {
    if (n <= 0) return;
    sg_for_each_kernel<<<grid_for(n), kBlock>>>(n, f);
    SG_CUDA_CHECK(cudaGetLastError());
  }
  template <class F>
  void for_each_dyn(int64_t n, F f) {
    for_each(n, f);
  }

  template <class F>
  double sum(int64_t n, F f) {
    if (n <= 0) return 0.0;
    SG_CUDA_CHECK(cudaMemset(d_acc, 0, sizeof(double)));
    unsigned g = grid_for(n);
    if (g > 2048) g = 2048;
    sg_sum_kernel<<<g, kBlock>>>(n, f, d_acc);
    SG_CUDA_CHECK(cudaGetLastError());
    double h = 0;
    SG_CUDA_CHECK(cudaMemcpy(&h, d_acc, sizeof(double), cudaMemcpyDeviceToHost));
    return h;
  }

  // Row-major C[m x n] = alpha op(A) op(B) + beta C  ==  column-major C^T = op(B)^T op(A)^T.
  void gemm(bool ta, bool tb, int64_t m, int64_t n, int64_t k, float alpha, const float* A, int64_t lda,
            const float* B, int64_t ldb, float beta, float* C, int64_t ldc) {
    if (m <= 0 || n <= 0) return;
    SG_CUBLAS_CHECK(cublasSgemm(blas, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, (int)n, (int)m,
                                (int)k, &alpha, B, (int)ldb, A, (int)lda, &beta, C, (int)ldc));
  }

  void sync() { SG_CUDA_CHECK(cudaDeviceSynchronize()); }
};

}  // namespace singular
