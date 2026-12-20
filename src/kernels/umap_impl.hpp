#pragma once
// UMAP layout optimisation (McInnes et al. 2018), following umap-learn's
// optimize_layout_euclidean: per-edge attraction sampled by epochs_per_sample and
// negative sampling for repulsion. Edges are processed in parallel without locks
// ("Hogwild"), as umap-learn does with parallel=True and cuML does on the GPU.
#include <cmath>

#include "backend.hpp"
#include "kernels/common.hpp"

namespace singular {
namespace kern {

template <class Exec>
void umap_optimize(Exec& ex, const backend::UmapLayoutInput& in, float* emb_host) {
  const int64_t n = in.n, E = (int64_t)in.head.size();
  const int dim = in.dim;
  if (E == 0) return;
  DBuf<float, Exec> Yb(ex, emb_host, (size_t)(n * dim));
  DBuf<int32_t, Exec> Hb(ex, in.head), Tb(ex, in.tail);
  DBuf<float, Exec> epsb(ex, in.epochs_per_sample), nextb(ex, (size_t)E), nnegb(ex, (size_t)E), epsnb(ex, (size_t)E);
  float* Y = Yb.get();
  const int32_t* H = Hb.get();
  const int32_t* T = Tb.get();
  const float* eps = epsb.get();
  float* next = nextb.get();
  float* nextneg = nnegb.get();
  float* epsneg = epsnb.get();
  const float nsr = (float)in.negative_sample_rate;
  ex.for_each(E, [=] SG_HD(int64_t e) {
    next[e] = eps[e];
    epsneg[e] = eps[e] / nsr;
    nextneg[e] = epsneg[e];
  });
  const float a = in.a, b = in.b, gamma = in.gamma;
  const bool move_other = in.move_other;
  const uint64_t seed = in.seed;
  for (int epoch = 0; epoch < in.n_epochs; ++epoch) {
    const float alpha = in.initial_alpha * (1.f - (float)epoch / (float)in.n_epochs);
    const float fe = (float)epoch;
    ex.for_each(E, [=] SG_HD(int64_t e) {
      if (next[e] > fe) return;
      const int64_t j = H[e], kk = T[e];
      float* cur = Y + j * dim;
      float* oth = Y + kk * dim;
      float d2 = 0.f;
      for (int c = 0; c < dim; ++c) {
        float t = cur[c] - oth[c];
        d2 += t * t;
      }
      float coeff = 0.f;
      if (d2 > 0.f) coeff = (-2.f * a * b * powf(d2, b - 1.f)) / (a * powf(d2, b) + 1.f);
      for (int c = 0; c < dim; ++c) {
        float g = clampf(coeff * (cur[c] - oth[c]), -4.f, 4.f);
        cur[c] += g * alpha;
        if (move_other) oth[c] -= g * alpha;
      }
      next[e] += eps[e];
      const int nneg = (int)((fe - nextneg[e]) / epsneg[e]);
      uint64_t h = hash3(seed, (uint64_t)epoch, (uint64_t)e);
      for (int s = 0; s < nneg; ++s) {
        h = splitmix64(h);
        const int64_t r = (int64_t)(h % (uint64_t)n);
        if (r == j) continue;
        const float* o2 = Y + r * dim;
        float dd = 0.f;
        for (int c = 0; c < dim; ++c) {
          float t = cur[c] - o2[c];
          dd += t * t;
        }
        if (!(dd > 0.f)) continue;
        const float rc = (2.f * gamma * b) / ((0.001f + dd) * (a * powf(dd, b) + 1.f));
        for (int c = 0; c < dim; ++c) cur[c] += clampf(rc * (cur[c] - o2[c]), -4.f, 4.f) * alpha;
      }
      nextneg[e] += (float)nneg * epsneg[e];
    });
  }
  Yb.download(emb_host, (size_t)(n * dim));
}

}  // namespace kern
}  // namespace singular
