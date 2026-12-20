#pragma once
// Harmony batch integration (Korsunsky et al. 2019), following harmonypy / the R
// package: soft k-means with a batch-diversity penalty, then a mixture-of-experts
// ridge correction of the embedding. Cells are rows (n x d) here.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

#include "backend.hpp"
#include "kernels/common.hpp"

namespace singular {
namespace kern {

// Lloyd k-means with k-means++ seeding on the rows of Z (n x d). Returns centroids (K x d).
template <class Exec>
double kmeans(Exec& ex, const float* Z, int64_t n, int d, int K, int max_iter, std::mt19937_64& rng, float* Y_out) {
  DBuf<float, Exec> Yb(ex, (size_t)K * d), Yprev(ex, (size_t)K * d), D2(ex, (size_t)n), dots(ex, (size_t)n * K),
      yn(ex, (size_t)K), oh(ex, (size_t)n * K), cnt(ex, (size_t)K), ones(ex, (size_t)n);
  DBuf<int32_t, Exec> asg(ex, (size_t)n), prev(ex, (size_t)n);
  float* Y = Yb.get();
  float* d2 = D2.get();
  fill(ex, ones.get(), n, 1.f);
  // k-means++ seeding
  std::uniform_int_distribution<int64_t> pick(0, n - 1);
  int64_t first = pick(rng);
  ex.d2d(Y, Z + first * d, sizeof(float) * d);
  {
    const float* c0 = Y;
    ex.for_each(n, [=] SG_HD(int64_t i) {
      float s = 0.f;
      for (int j = 0; j < d; ++j) {
        float t = Z[i * d + j] - c0[j];
        s += t * t;
      }
      d2[i] = s;
    });
  }
  std::vector<float> d2h((size_t)n);
  for (int c = 1; c < K; ++c) {
    D2.download(d2h.data(), (size_t)n);
    double tot = 0;
    for (float v : d2h) tot += v;
    int64_t chosen = pick(rng);
    if (tot > 0) {
      double r = std::uniform_real_distribution<double>(0, tot)(rng), acc = 0;
      for (int64_t i = 0; i < n; ++i) {
        acc += d2h[(size_t)i];
        if (acc >= r) {
          chosen = i;
          break;
        }
      }
    }
    ex.d2d(Y + (int64_t)c * d, Z + chosen * d, sizeof(float) * d);
    const float* cc = Y + (int64_t)c * d;
    ex.for_each(n, [=] SG_HD(int64_t i) {
      float s = 0.f;
      for (int j = 0; j < d; ++j) {
        float t = Z[i * d + j] - cc[j];
        s += t * t;
      }
      if (s < d2[i]) d2[i] = s;
    });
  }
  int32_t* a = asg.get();
  int32_t* ap = prev.get();
  float* dt = dots.get();
  float* ynp = yn.get();
  float* ohp = oh.get();
  float* cn = cnt.get();
  float* yp = Yprev.get();
  ex.for_each(n, [=] SG_HD(int64_t i) { ap[i] = -1; });
  double inertia = 0;
  for (int it = 0; it < max_iter; ++it) {
    ex.for_each(K, [=] SG_HD(int64_t c) {
      float s = 0.f;
      for (int j = 0; j < d; ++j) s += Y[c * d + j] * Y[c * d + j];
      ynp[c] = s;
    });
    ex.gemm(false, true, n, K, d, 1.f, Z, d, Y, d, 0.f, dt, K);
    ex.for_each(n, [=] SG_HD(int64_t i) {
      int best = 0;
      float bv = 3e38f;
      for (int c = 0; c < K; ++c) {
        float v = ynp[c] - 2.f * dt[i * K + c];
        if (v < bv) {
          bv = v;
          best = c;
        }
      }
      a[i] = best;
      float zz = 0.f;
      for (int j = 0; j < d; ++j) zz += Z[i * d + j] * Z[i * d + j];
      d2[i] = bv + zz;
    });
    inertia = ex.sum(n, [=] SG_HD(int64_t i) { return d2[i] > 0.f ? (double)d2[i] : 0.0; });
    double changed = ex.sum(n, [=] SG_HD(int64_t i) { return a[i] != ap[i] ? 1.0 : 0.0; });
    if (changed == 0) break;
    ex.d2d(ap, a, sizeof(int32_t) * n);
    ex.for_each(n * K, [=] SG_HD(int64_t i) { ohp[i] = (a[i / K] == (int32_t)(i % K)) ? 1.f : 0.f; });
    ex.gemm(true, false, 1, K, n, 1.f, ones.get(), 1, ohp, K, 0.f, cn, K);
    ex.d2d(yp, Y, sizeof(float) * K * d);
    ex.gemm(true, false, K, d, n, 1.f, ohp, K, Z, d, 0.f, Y, d);
    ex.for_each((int64_t)K * d, [=] SG_HD(int64_t i) {
      float c = cn[i / d];
      Y[i] = c > 0.f ? Y[i] / c : yp[i];
    });
  }
  ex.d2d(Y_out, Y, sizeof(float) * K * d);
  return inertia;
}

template <class Exec>
void harmony_run(Exec& ex, const float* Z_host, const backend::HarmonyInput& in, const backend::HarmonyParams& P,
                 float* Zcorr_host, backend::HarmonyStats* stats) {
  const int64_t n = in.n;
  const int d = in.d;
  const int C = in.n_cov;
  const int B = in.n_levels;
  int K = P.nclust > 0 ? P.nclust : (int)std::min<int64_t>(std::llround(n / 30.0), 100);
  K = std::max(2, std::min<int>(K, (int)n));
  const float sigma = (float)P.sigma;
  std::mt19937_64 rng(P.seed ^ 0x4a12f00dull);

  std::vector<double> theta_lv((size_t)B), lambda_lv((size_t)B), pr((size_t)B, 0.0);
  for (int b = 0; b < B; ++b) {
    int cv = in.level_cov[(size_t)b];
    theta_lv[(size_t)b] = cv < (int)P.theta.size() ? P.theta[(size_t)cv] : 2.0;
    lambda_lv[(size_t)b] = cv < (int)P.lambda.size() ? P.lambda[(size_t)cv] : 1.0;
  }
  for (int64_t i = 0; i < n; ++i)
    for (int c = 0; c < C; ++c) pr[(size_t)in.level[(size_t)(i * C + c)]] += 1.0 / (double)n;

  DBuf<float, Exec> Zorig(ex, Z_host, (size_t)(n * d)), Zcorr(ex, Z_host, (size_t)(n * d)), Zcos(ex, (size_t)(n * d));
  DBuf<int32_t, Exec> lev(ex, in.level), perm(ex, (size_t)n);
  DBuf<float, Exec> Yb(ex, (size_t)K * d), distb(ex, (size_t)(n * K)), Rb(ex, (size_t)(n * K)), SDb(ex, (size_t)(n * K));
  DBuf<float, Exec> statb(ex, (size_t)K * (B + 1)), Fb(ex, (size_t)K * B), Lb(ex, (size_t)K * B);
  float* Zc = Zcos.get();
  float* Zr = Zcorr.get();
  float* Y = Yb.get();
  float* dist = distb.get();
  float* R = Rb.get();
  float* SD = SDb.get();
  float* st = statb.get();
  float* F = Fb.get();
  float* Lm = Lb.get();
  const int32_t* lv = lev.get();
  int32_t* pm = perm.get();
  normalize_rows(ex, Zr, Zc, n, d);

  // --- initial clustering
  {
    double best = 1e300;
    std::vector<float> bestY((size_t)K * d);
    DBuf<float, Exec> Ytry(ex, (size_t)K * d);
    for (int t = 0; t < std::max(1, P.kmeans_n_init); ++t) {
      double inertia = kmeans(ex, Zc, n, d, K, P.kmeans_max_iter, rng, Ytry.get());
      if (inertia < best) {
        best = inertia;
        bestY = Ytry.to_host();
      }
    }
    Yb.upload(bestY);
  }
  auto norm_Y = [&]() { normalize_rows(ex, Y, Y, K, d); };
  auto compute_dist = [&]() {
    ex.gemm(false, true, n, K, d, -2.f, Zc, d, Y, d, 0.f, dist, K);
    ex.for_each(n * K, [=] SG_HD(int64_t i) { dist[i] += 2.f; });
  };
  auto softmax_rows = [&](float* out) {
    ex.for_each(n, [=] SG_HD(int64_t i) {
      float mx = -3e38f;
      for (int k = 0; k < K; ++k) mx = fmaxf(mx, -dist[i * K + k] / sigma);
      float s = 0.f;
      for (int k = 0; k < K; ++k) {
        float v = expf(-dist[i * K + k] / sigma - mx);
        out[i * K + k] = v;
        s += v;
      }
      for (int k = 0; k < K; ++k) out[i * K + k] /= s;
    });
  };
  // Column sums of R (row 0 of st) and per-level sums O (rows 1..) over cells perm[s, s+cnt):
  // gather the block's rows of R and of the one-hot design, then one GEMM (cache/GPU friendly).
  const int B1 = B + 1;
  DBuf<float, Exec> Pb(ex, (size_t)(n * B1)), Rblk(ex, (size_t)(n * K)), Pblk(ex, (size_t)(n * B1));
  float* Pm = Pb.get();
  float* Rg = Rblk.get();
  float* Pg = Pblk.get();
  ex.for_each(n * B1, [=] SG_HD(int64_t t) {
    const int64_t c = t / B1, col = t % B1;
    float v = 0.f;
    if (col == 0)
      v = 1.f;
    else
      for (int cv = 0; cv < C; ++cv)
        if (lv[c * C + cv] == col - 1) v = 1.f;
    Pm[t] = v;
  });
  std::vector<float> sth((size_t)K * B1);
  auto block_stats = [&](int64_t s, int64_t cnt) {
    ex.for_each(cnt * K, [=] SG_HD(int64_t t) { Rg[t] = R[(int64_t)pm[s + t / K] * K + t % K]; });
    ex.for_each(cnt * B1, [=] SG_HD(int64_t t) { Pg[t] = Pm[(int64_t)pm[s + t / B1] * B1 + t % B1]; });
    ex.gemm(true, false, B1, K, cnt, 1.f, Pg, B1, Rg, K, 0.f, st, K);
    statb.download(sth.data(), sth.size());
  };

  norm_Y();
  compute_dist();
  softmax_rows(R);
  std::vector<double> E((size_t)K * B), O((size_t)K * B);
  {
    std::vector<int32_t> id((size_t)n);
    std::iota(id.begin(), id.end(), 0);
    perm.upload(id);
    block_stats(0, n);
    for (int k = 0; k < K; ++k)
      for (int b = 0; b < B; ++b) {
        E[(size_t)k * B + b] = sth[(size_t)k] * pr[(size_t)b];
        O[(size_t)k * B + b] = sth[(size_t)(b + 1) * K + k];
      }
  }

  std::vector<float> Lh((size_t)K * B);
  auto objective = [&]() {
    const double km = ex.sum(n * K, [=] SG_HD(int64_t i) { return (double)R[i] * dist[i]; });
    const double ent = ex.sum(n * K, [=] SG_HD(int64_t i) { return R[i] > 0.f ? (double)R[i] * log((double)R[i]) : 0.0; });
    for (int k = 0; k < K; ++k)
      for (int b = 0; b < B; ++b)
        Lh[(size_t)k * B + b] =
            (float)(theta_lv[(size_t)b] * std::log((O[(size_t)k * B + b] + 1.0) / (E[(size_t)k * B + b] + 1.0)));
    Lb.upload(Lh);
    const double ce = ex.sum(n * K, [=] SG_HD(int64_t i) {
      const int64_t c = i / K, k = i % K;
      double w = 0;
      for (int cv = 0; cv < C; ++cv) w += Lm[k * B + lv[c * C + cv]];
      return (double)R[i] * w;
    });
    return km + sigma * ent + sigma * ce;
  };

  std::vector<double> obj_km, obj_h;
  obj_km.push_back(objective());
  const int n_blocks = (int)std::ceil(1.0 / P.block_size);
  std::vector<int32_t> order((size_t)n);
  std::vector<float> Fh((size_t)K * B);

  auto update_R = [&]() {
    ex.for_each(n, [=] SG_HD(int64_t i) {
      float mx = -3e38f;
      for (int k = 0; k < K; ++k) mx = fmaxf(mx, -dist[i * K + k] / sigma);
      for (int k = 0; k < K; ++k) SD[i * K + k] = expf(-dist[i * K + k] / sigma - mx);
    });
    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), rng);
    perm.upload(order);
    // numpy.array_split semantics
    const int64_t base = n / n_blocks, extra = n % n_blocks;
    int64_t s = 0;
    for (int bl = 0; bl < n_blocks; ++bl) {
      const int64_t cnt = base + (bl < extra ? 1 : 0);
      if (cnt == 0) continue;
      block_stats(s, cnt);
      for (int k = 0; k < K; ++k)
        for (int b = 0; b < B; ++b) {
          E[(size_t)k * B + b] -= sth[(size_t)k] * pr[(size_t)b];
          O[(size_t)k * B + b] -= sth[(size_t)(b + 1) * K + k];
          Fh[(size_t)k * B + b] = (float)std::pow((E[(size_t)k * B + b] + 1.0) / (O[(size_t)k * B + b] + 1.0),
                                                  theta_lv[(size_t)b]);
        }
      Fb.upload(Fh);
      ex.for_each(cnt, [=] SG_HD(int64_t q) {
        const int64_t c = pm[s + q];
        float tot = 0.f;
        for (int k = 0; k < K; ++k) {
          float f = 0.f;
          for (int cv = 0; cv < C; ++cv) f += F[k * B + lv[c * C + cv]];
          float v = SD[c * K + k] * f;
          R[c * K + k] = v;
          tot += v;
        }
        const float inv = tot > 0.f ? 1.f / tot : 0.f;
        for (int k = 0; k < K; ++k) R[c * K + k] *= inv;
      });
      block_stats(s, cnt);
      for (int k = 0; k < K; ++k)
        for (int b = 0; b < B; ++b) {
          E[(size_t)k * B + b] += sth[(size_t)k] * pr[(size_t)b];
          O[(size_t)k * B + b] += sth[(size_t)(b + 1) * K + k];
        }
      s += cnt;
    }
  };

  const int window = 3;
  auto cluster = [&]() {
    compute_dist();
    for (int i = 0; i < P.max_iter_kmeans; ++i) {
      ex.gemm(true, false, K, d, n, 1.f, R, K, Zc, d, 0.f, Y, d);
      norm_Y();
      compute_dist();
      update_R();
      obj_km.push_back(objective());
      if (i > window) {
        const size_t m = obj_km.size();
        double o_old = 0, o_new = 0;
        for (int w = 0; w < window; ++w) {
          o_old += obj_km[m - 2 - (size_t)w];
          o_new += obj_km[m - 1 - (size_t)w];
        }
        if (std::fabs(o_old - o_new) / std::fabs(o_old) < P.eps_cluster) break;
      }
    }
    obj_h.push_back(obj_km.back());
  };

  // Mixture-of-experts ridge correction.
  DBuf<float, Exec> Pkb(ex, (size_t)(n * B1)), Mb(ex, (size_t)B1 * B1), Gb(ex, (size_t)B1 * d), Wb(ex, (size_t)B1 * d);
  float* Pk = Pkb.get();
  std::vector<float> Mh((size_t)B1 * B1), Gh((size_t)B1 * d), Wh((size_t)B1 * d);
  auto moe_correct = [&]() {
    ex.d2d(Zr, Zorig.get(), sizeof(float) * n * d);
    for (int k = 0; k < K; ++k) {
      const int kk = k;
      ex.for_each(n * B1, [=] SG_HD(int64_t t) { Pk[t] = Pm[t] * R[(t / B1) * K + kk]; });
      ex.gemm(true, false, B1, B1, n, 1.f, Pk, B1, Pm, B1, 0.f, Mb.get(), B1);
      ex.gemm(true, false, B1, d, n, 1.f, Pk, B1, Zorig.get(), d, 0.f, Gb.get(), d);
      Mb.download(Mh.data(), Mh.size());
      Gb.download(Gh.data(), Gh.size());
      std::vector<double> M((size_t)B1 * B1);
      for (size_t i = 0; i < M.size(); ++i) M[i] = Mh[i];
      for (int b = 0; b < B; ++b) M[(size_t)(b + 1) * B1 + b + 1] += lambda_lv[(size_t)b];
      if (!linalg::invert(M, B1)) continue;
      for (int r = 0; r < B1; ++r)
        for (int j = 0; j < d; ++j) {
          double s = 0;
          if (r > 0)
            for (int q = 0; q < B1; ++q) s += M[(size_t)r * B1 + q] * Gh[(size_t)q * d + j];
          Wh[(size_t)r * d + j] = (float)s;  // row 0 (intercept) is not removed
        }
      Wb.upload(Wh);
      ex.gemm(false, false, n, d, B1, -1.f, Pk, B1, Wb.get(), d, 1.f, Zr, d);
    }
    normalize_rows(ex, Zr, Zc, n, d);
  };

  bool converged = false;
  int it = 0;
  for (it = 1; it <= P.max_iter_harmony; ++it) {
    cluster();
    moe_correct();
    if (obj_h.size() >= 2) {
      const double o_old = obj_h[obj_h.size() - 2], o_new = obj_h.back();
      if ((o_old - o_new) / std::fabs(o_old) < P.eps_harmony) {
        converged = true;
        break;
      }
    }
  }
  Zcorr.download(Zcorr_host, (size_t)(n * d));
  if (stats) {
    stats->iterations = std::min(it, P.max_iter_harmony);
    stats->converged = converged;
    stats->objective = obj_h;
  }
}

}  // namespace kern
}  // namespace singular
