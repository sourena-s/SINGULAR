#pragma once
// Helpers usable from both host code and CUDA device code. Kernels in src/kernels are
// written once as lambdas marked SG_HD and executed by CpuExec (OpenMP) or CudaExec.
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define SG_HD __host__ __device__
#else
#define SG_HD
#endif

namespace singular {
namespace kern {

SG_HD inline uint64_t splitmix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

SG_HD inline uint64_t hash3(uint64_t a, uint64_t b, uint64_t c) {
  return splitmix64(a ^ splitmix64(b + 0x632BE59BD9B4E019ull * splitmix64(c)));
}

// Uniform in [0, 1).
SG_HD inline float u01(uint64_t h) { return (float)((double)(h >> 11) * (1.0 / 9007199254740992.0)); }

SG_HD inline float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

// Insert (d, j) into a sorted (ascending) top-k list stored in dist[0..k), idx[0..k).
SG_HD inline void topk_insert(float* dist, int32_t* idx, int k, float d, int32_t j) {
  if (!(d < dist[k - 1])) return;
  for (int t = 0; t < k; ++t)
    if (idx[t] == j) return;  // already present
  int p = k - 1;
  while (p > 0 && dist[p - 1] > d) {
    dist[p] = dist[p - 1];
    idx[p] = idx[p - 1];
    --p;
  }
  dist[p] = d;
  idx[p] = j;
}

}  // namespace kern
}  // namespace singular
