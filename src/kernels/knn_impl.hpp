#pragma once
// Exact k-nearest neighbours by tiled brute force: distance tiles come from GEMM
// (|q|^2 + |p|^2 - 2 q.p), then each query keeps a running sorted top-k.
// The query itself is always its own first neighbour (distance 0), as in scanpy.
#include <algorithm>
#include <cmath>

#include "kernels/common.hpp"

namespace singular {
namespace kern {

SG_HD inline void topk_push(float* dist, int32_t* idx, int k, float d, int32_t j) {
  if (!(d < dist[k - 1])) return;
  int p = k - 1;
  while (p > 0 && dist[p - 1] > d) {
    dist[p] = dist[p - 1];
    idx[p] = idx[p - 1];
    --p;
  }
  dist[p] = d;
  idx[p] = j;
}

template <class Exec>
void knn_bruteforce(Exec& ex, const float* X_host, int64_t n, int64_t d, int k, bool cosine, int32_t* idx_out,
                    float* dist_out) {
  if (k > n) throw Error("kNN: k larger than number of points");
  DBuf<float, Exec> X(ex, X_host, (size_t)(n * d));
  float* Xd = X.get();
  if (cosine) normalize_rows(ex, Xd, Xd, n, d);
  DBuf<float, Exec> nrm(ex, (size_t)n);
  float* nd = nrm.get();
  ex.for_each(n, [=] SG_HD(int64_t i) {
    float s = 0.f;
    for (int64_t j = 0; j < d; ++j) s += Xd[i * d + j] * Xd[i * d + j];
    nd[i] = s;
  });
  DBuf<float, Exec> bd(ex, (size_t)n * k);
  DBuf<int32_t, Exec> bi(ex, (size_t)n * k);
  float* bdd = bd.get();
  int32_t* bid = bi.get();
  ex.for_each(n * k, [=] SG_HD(int64_t i) {
    bdd[i] = 3.0e38f;
    bid[i] = -1;
  });

  const int64_t TQ = Exec::is_gpu ? 16384 : 512;
  const int64_t TP = Exec::is_gpu ? 4096 : 2048;
  DBuf<float, Exec> D(ex, (size_t)(std::min(TQ, n) * std::min(TP, n)));
  float* Dd = D.get();
  for (int64_t q0 = 0; q0 < n; q0 += TQ) {
    const int64_t nq = std::min(TQ, n - q0);
    for (int64_t p0 = 0; p0 < n; p0 += TP) {
      const int64_t np = std::min(TP, n - p0);
      if constexpr (Exec::is_gpu) {
        // D^T tile (np x nq) so that consecutive threads (queries) read consecutive addresses.
        ex.gemm(false, true, np, nq, d, 1.f, Xd + p0 * d, d, Xd + q0 * d, d, 0.f, Dd, nq);
        ex.for_each(nq, [=] SG_HD(int64_t qi) {
          const int64_t q = q0 + qi;
          const float nqq = nd[q];
          float* dist = bdd + q * k;
          int32_t* id = bid + q * k;
          for (int64_t j = 0; j < np; ++j) {
            const int64_t pj = p0 + j;
            float d2 = pj == q ? 0.f : nqq + nd[pj] - 2.f * Dd[j * nq + qi];
            topk_push(dist, id, k, d2 < 0.f ? 0.f : d2, (int32_t)pj);
          }
        });
      } else {
        ex.gemm(false, true, nq, np, d, 1.f, Xd + q0 * d, d, Xd + p0 * d, d, 0.f, Dd, np);
        ex.for_each(nq, [=](int64_t qi) {
          const int64_t q = q0 + qi;
          const float nqq = nd[q];
          float* dist = bdd + q * k;
          int32_t* id = bid + q * k;
          const float* row = Dd + qi * np;
          for (int64_t j = 0; j < np; ++j) {
            const int64_t pj = p0 + j;
            float d2 = pj == q ? 0.f : nqq + nd[pj] - 2.f * row[j];
            topk_push(dist, id, k, d2 < 0.f ? 0.f : d2, (int32_t)pj);
          }
        });
      }
    }
  }
  bi.download(idx_out, (size_t)n * k);
  bd.download(dist_out, (size_t)n * k);
  for (int64_t i = 0; i < n * k; ++i) dist_out[i] = cosine ? dist_out[i] * 0.5f : std::sqrt(dist_out[i]);
}

}  // namespace kern
}  // namespace singular
