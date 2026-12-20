#include "singular/embedding.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <unordered_map>

#include "backend.hpp"
#include "exec/hd.hpp"
#include "linalg/small.hpp"

namespace singular {

// ------------------------------------------------------------------------------ PCA

void pca(Dataset& ds, const PcaOptions& opt, Context& ctx) {
  if (ds.scaled.empty()) throw Error("pca: run scale() or normalize_pearson_residuals() first");
  const int64_t n = ds.scaled.nrows, p = ds.scaled.ncols;
  backend::PcaParams prm;
  prm.n_comps = opt.n_comps;
  prm.n_iter = opt.n_iter;
  prm.oversample = opt.oversample;
  prm.center = opt.center;
  prm.seed = ctx.seed;
  prm.solver = opt.solver == "auto" ? 0 : opt.solver == "exact" ? 1 : opt.solver == "randomized" ? 2 : -1;
  if (prm.solver < 0) throw Error("pca: solver must be auto, exact or randomized");
  backend::PcaOutput out;
  ctx.dispatch(
      "pca", [&] { backend::cuda::pca(ds.scaled.data(), n, p, prm, out); },
      [&] { backend::cpu::pca(ds.scaled.data(), n, p, prm, out); });
  DenseMatrix S(n, out.k);
  S.v = std::move(out.scores);
  ds.obsm[opt.key_added] = std::move(S);
  DenseMatrix L(ds.n_vars(), out.k, 0.f);
  for (int64_t r = 0; r < p; ++r)
    for (int j = 0; j < out.k; ++j) L(ds.scaled_features[(size_t)r], j) = out.loadings[(size_t)(r * out.k + j)];
  ds.varm["PCs"] = std::move(L);
  ds.uns["pca_variance"] = out.variance;
  ds.uns["pca_variance_ratio"] = out.variance_ratio;
  double cum = 0;
  for (double v : out.variance_ratio) cum += v;
  ctx.log("pca: " + std::to_string(out.k) + " components, " + std::to_string(100.0 * cum).substr(0, 5) +
          "% of variance");
}

// -------------------------------------------------------------------------- Harmony

void harmony(Dataset& ds, const HarmonyOptions& opt, Context& ctx) {
  auto it = ds.obsm.find(opt.basis);
  if (it == ds.obsm.end()) throw Error("harmony: obsm['" + opt.basis + "'] not found");
  if (opt.batch_keys.empty()) throw Error("harmony: no batch key given");
  DenseMatrix Z = opt.n_pcs > 0 ? it->second.first_cols(opt.n_pcs) : it->second;
  backend::HarmonyInput in;
  in.n = Z.nrows;
  in.d = (int)Z.ncols;
  in.n_cov = (int)opt.batch_keys.size();
  in.level.assign((size_t)(in.n * in.n_cov), 0);
  for (int c = 0; c < in.n_cov; ++c) {
    std::vector<std::string> lv;
    std::vector<int32_t> codes = ds.obs.codes_of(opt.batch_keys[(size_t)c], &lv);
    for (int64_t i = 0; i < in.n; ++i) {
      if (codes[(size_t)i] < 0) throw Error("harmony: missing batch label in '" + opt.batch_keys[(size_t)c] + "'");
      in.level[(size_t)(i * in.n_cov + c)] = in.n_levels + codes[(size_t)i];
    }
    for (size_t l = 0; l < lv.size(); ++l) in.level_cov.push_back(c);
    in.n_levels += (int)lv.size();
  }
  backend::HarmonyParams prm;
  prm.nclust = opt.nclust;
  prm.theta.assign((size_t)in.n_cov, opt.theta);
  prm.lambda.assign((size_t)in.n_cov, opt.lambda);
  prm.sigma = opt.sigma;
  prm.max_iter_harmony = opt.max_iter_harmony;
  prm.max_iter_kmeans = opt.max_iter_kmeans;
  prm.block_size = opt.block_size;
  prm.kmeans_n_init = opt.kmeans_n_init;
  prm.seed = ctx.seed;
  DenseMatrix out(Z.nrows, Z.ncols);
  backend::HarmonyStats st;
  ctx.dispatch(
      "harmony", [&] { backend::cuda::harmony(Z.data(), in, prm, out.data(), &st); },
      [&] { backend::cpu::harmony(Z.data(), in, prm, out.data(), &st); });
  ds.obsm[opt.key_added] = std::move(out);
  ds.uns["harmony_objective"] = st.objective;
  ctx.log("harmony: " + std::to_string(st.iterations) + " iterations" + (st.converged ? " (converged)" : ""));
}

// ------------------------------------------------------------------------------ kNN

namespace {

struct SpinLocks {
  std::vector<std::atomic<char>> f;
  explicit SpinLocks(size_t n) : f(n) {
    for (auto& x : f) x.store(0, std::memory_order_relaxed);
  }
  void lock(size_t i) {
    char e = 0;
    while (!f[i].compare_exchange_weak(e, 1, std::memory_order_acquire)) e = 0;
  }
  void unlock(size_t i) { f[i].store(0, std::memory_order_release); }
};

inline float sqdist(const float* a, const float* b, int64_t d) {
  float s = 0.f;
  for (int64_t j = 0; j < d; ++j) {
    float t = a[j] - b[j];
    s += t * t;
  }
  return s;
}

}  // namespace

KnnResult knn_nndescent(const DenseMatrix& X0, int k, bool cosine, uint64_t seed, int n_iters) {
  DenseMatrix X = X0;
  const int64_t n = X.nrows, d = X.ncols;
  if (cosine)
    for (int64_t i = 0; i < n; ++i) {
      float s = 0.f;
      for (int64_t j = 0; j < d; ++j) s += X(i, j) * X(i, j);
      s = s > 0 ? 1.f / std::sqrt(s) : 0.f;
      for (int64_t j = 0; j < d; ++j) X(i, j) *= s;
    }
  std::vector<float> hd((size_t)(n * k), 3e38f);
  std::vector<int32_t> hi((size_t)(n * k), -1);
  std::vector<char> hf((size_t)(n * k), 1);  // 1 = new
  SpinLocks locks((size_t)n);
  auto push = [&](int64_t a, int64_t b, float dist) -> int {
    float* D = hd.data() + a * k;
    if (!(dist < D[k - 1])) return 0;
    locks.lock((size_t)a);
    int32_t* I = hi.data() + a * k;
    char* F = hf.data() + a * k;
    int ret = 0;
    if (dist < D[k - 1]) {
      bool dup = false;
      for (int t = 0; t < k; ++t)
        if (I[t] == (int32_t)b) {
          dup = true;
          break;
        }
      if (!dup) {
        int p = k - 1;
        while (p > 0 && D[p - 1] > dist) {
          D[p] = D[p - 1];
          I[p] = I[p - 1];
          F[p] = F[p - 1];
          --p;
        }
        D[p] = dist;
        I[p] = (int32_t)b;
        F[p] = 1;
        ret = 1;
      }
    }
    locks.unlock((size_t)a);
    return ret;
  };
  for (int64_t i = 0; i < n; ++i) push(i, i, 0.f);

  // Random-projection forest initialisation.
  const int n_trees = (int)std::min<double>(32, 5 + std::round(std::pow((double)n, 0.25)));
  const int64_t leaf = std::max<int64_t>(k, 40);
  std::vector<std::vector<int64_t>> leaves;
  {
    std::mt19937_64 rng(seed ^ 0x77ee11ull);
    for (int t = 0; t < n_trees; ++t) {
      std::vector<int64_t> idx((size_t)n);
      std::iota(idx.begin(), idx.end(), 0);
      std::vector<std::pair<int64_t, int64_t>> stack{{0, n}};
      std::vector<float> normal((size_t)d);
      while (!stack.empty()) {
        auto [s, e] = stack.back();
        stack.pop_back();
        if (e - s <= leaf) {
          leaves.emplace_back(idx.begin() + s, idx.begin() + e);
          continue;
        }
        std::uniform_int_distribution<int64_t> u(s, e - 1);
        int64_t a = idx[(size_t)u(rng)], b = idx[(size_t)u(rng)];
        float off = 0.f;
        for (int64_t j = 0; j < d; ++j) {
          normal[(size_t)j] = X(a, j) - X(b, j);
          off += normal[(size_t)j] * 0.5f * (X(a, j) + X(b, j));
        }
        int64_t mid = s;
        for (int64_t q = s; q < e; ++q) {
          float v = -off;
          for (int64_t j = 0; j < d; ++j) v += normal[(size_t)j] * X(idx[(size_t)q], j);
          bool left = v < 0 || (v == 0 && (rng() & 1));
          if (left) std::swap(idx[(size_t)q], idx[(size_t)mid++]);
        }
        if (mid == s || mid == e) {
          std::shuffle(idx.begin() + s, idx.begin() + e, rng);
          mid = s + (e - s) / 2;
        }
        stack.push_back({s, mid});
        stack.push_back({mid, e});
      }
    }
  }
#pragma omp parallel for schedule(dynamic, 8)
  for (int64_t l = 0; l < (int64_t)leaves.size(); ++l) {
    auto& lf = leaves[(size_t)l];
    for (size_t x = 0; x < lf.size(); ++x)
      for (size_t y = x + 1; y < lf.size(); ++y) {
        float dd = sqdist(X.row(lf[x]), X.row(lf[y]), d);
        push(lf[x], lf[y], dd);
        push(lf[y], lf[x], dd);
      }
  }
  leaves.clear();
  {
    std::mt19937_64 rng(seed ^ 0x1234ull);
    std::uniform_int_distribution<int64_t> u(0, n - 1);
    for (int64_t i = 0; i < n; ++i)
      for (int tries = 0; hi[(size_t)(i * k + k - 1)] < 0 && tries < 4 * k; ++tries) {
        int64_t j = u(rng);
        push(i, j, sqdist(X.row(i), X.row(j), d));
      }
  }

  // NN-descent iterations (Dong et al. 2011).
  const int max_cand = std::min(60, std::max(k, 10));
  std::vector<std::vector<int32_t>> newc((size_t)n), oldc((size_t)n);
  std::mt19937_64 rng(seed ^ 0xabcdefull);
  for (int it = 0; it < n_iters; ++it) {
    for (auto& v : newc) v.clear();
    for (auto& v : oldc) v.clear();
    for (int64_t i = 0; i < n; ++i)
      for (int t = 0; t < k; ++t) {
        int32_t j = hi[(size_t)(i * k + t)];
        if (j < 0 || j == i) continue;
        if (hf[(size_t)(i * k + t)]) {
          newc[(size_t)i].push_back(j);
          newc[(size_t)j].push_back((int32_t)i);
        } else {
          oldc[(size_t)i].push_back(j);
          oldc[(size_t)j].push_back((int32_t)i);
        }
      }
    for (int64_t i = 0; i < n; ++i) {
      for (auto* v : {&newc[(size_t)i], &oldc[(size_t)i]}) {
        std::sort(v->begin(), v->end());
        v->erase(std::unique(v->begin(), v->end()), v->end());
        if ((int)v->size() > max_cand) {
          std::shuffle(v->begin(), v->end(), rng);
          v->resize((size_t)max_cand);
        }
      }
      // Forward neighbours that were sampled as new become old.
      for (int t = 0; t < k; ++t) {
        int32_t j = hi[(size_t)(i * k + t)];
        if (j >= 0 && hf[(size_t)(i * k + t)] &&
            std::find(newc[(size_t)i].begin(), newc[(size_t)i].end(), j) != newc[(size_t)i].end())
          hf[(size_t)(i * k + t)] = 0;
      }
    }
    int64_t updates = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : updates)
    for (int64_t i = 0; i < n; ++i) {
      const auto& nw = newc[(size_t)i];
      const auto& od = oldc[(size_t)i];
      for (size_t x = 0; x < nw.size(); ++x) {
        const float* px = X.row(nw[x]);
        for (size_t y = x + 1; y < nw.size(); ++y) {
          float dd = sqdist(px, X.row(nw[y]), d);
          updates += push(nw[x], nw[y], dd) + push(nw[y], nw[x], dd);
        }
        for (size_t y = 0; y < od.size(); ++y) {
          if (od[y] == nw[x]) continue;
          float dd = sqdist(px, X.row(od[y]), d);
          updates += push(nw[x], od[y], dd) + push(od[y], nw[x], dd);
        }
      }
    }
    if ((double)updates <= 0.001 * (double)n * k) break;
  }
  KnnResult r;
  r.n = n;
  r.k = k;
  r.idx = std::move(hi);
  r.dist = std::move(hd);
  for (auto& v : r.dist) v = cosine ? v * 0.5f : std::sqrt(std::max(v, 0.f));
  return r;
}

KnnResult knn(const DenseMatrix& X, int k, const std::string& metric, KnnMethod method, Context& ctx) {
  if (metric != "euclidean" && metric != "cosine") throw Error("knn: metric must be euclidean or cosine");
  const bool cosine = metric == "cosine";
  const int64_t n = X.nrows;
  k = (int)std::min<int64_t>(k, n);
  KnnResult r;
  r.n = n;
  r.k = k;
  auto exact_cpu = [&] {
    r.idx.assign((size_t)(n * k), -1);
    r.dist.assign((size_t)(n * k), 0.f);
    backend::cpu::knn(X.data(), n, X.ncols, k, cosine, r.idx.data(), r.dist.data());
  };
  auto approx_cpu = [&] {
    KnnResult a = knn_nndescent(X, k, cosine, ctx.seed);
    r = std::move(a);
  };
  const bool small = n <= 20000;
  if (method == KnnMethod::NNDescent) {
    ctx.run_cpu("knn_nndescent", approx_cpu);
  } else if (method == KnnMethod::Exact || ctx.use_gpu() || small) {
    ctx.dispatch(
        "knn",
        [&] {
          r.idx.assign((size_t)(n * k), -1);
          r.dist.assign((size_t)(n * k), 0.f);
          backend::cuda::knn(X.data(), n, X.ncols, k, cosine, r.idx.data(), r.dist.data());
        },
        [&] {
          if (method == KnnMethod::Exact || small)
            exact_cpu();
          else
            approx_cpu();
        });
  } else {
    ctx.run_cpu("knn_nndescent", approx_cpu);
  }
  return r;
}

// ----------------------------------------------------------------------- graphs

CsrMatrix knn_distance_matrix(const KnnResult& kn) {
  CsrMatrix D(kn.n, kn.n);
  for (int64_t i = 0; i < kn.n; ++i) {
    std::vector<std::pair<int32_t, float>> row;
    for (int t = 0; t < kn.k; ++t) {
      int32_t j = kn.idx[(size_t)(i * kn.k + t)];
      if (j < 0 || j == i) continue;
      row.emplace_back(j, kn.dist[(size_t)(i * kn.k + t)]);
    }
    std::sort(row.begin(), row.end());
    for (auto& e : row) {
      D.indices.push_back(e.first);
      D.data.push_back(e.second);
    }
    D.indptr[(size_t)i + 1] = (int64_t)D.indices.size();
  }
  return D;
}

CsrMatrix umap_connectivities(const KnnResult& kn, float local_connectivity, float mix) {
  const int64_t n = kn.n;
  const int k = kn.k;
  const double target = std::log2((double)k);
  const double TOL = 1e-5, MIN_K_DIST_SCALE = 1e-3;
  double mean_all = 0;
  for (float v : kn.dist) mean_all += v;
  mean_all /= (double)std::max<size_t>(1, kn.dist.size());
  std::vector<double> sigma((size_t)n), rho((size_t)n, 0.0);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const float* di = kn.dist.data() + i * k;
    std::vector<double> nz;
    double mean_i = 0;
    for (int t = 0; t < k; ++t) {
      mean_i += di[t];
      if (di[t] > 0) nz.push_back(di[t]);
    }
    mean_i /= k;
    if ((double)nz.size() >= local_connectivity) {
      int index = (int)std::floor(local_connectivity);
      double interp = local_connectivity - index;
      if (index > 0) {
        rho[(size_t)i] = nz[(size_t)index - 1];
        if (interp > TOL) rho[(size_t)i] += interp * (nz[(size_t)index] - nz[(size_t)index - 1]);
      } else {
        rho[(size_t)i] = interp * nz[0];
      }
    } else if (!nz.empty()) {
      rho[(size_t)i] = *std::max_element(nz.begin(), nz.end());
    }
    double lo = 0, hi = INFINITY, mid = 1.0;
    for (int it = 0; it < 64; ++it) {
      double psum = 0;
      for (int t = 1; t < k; ++t) {
        double dd = di[t] - rho[(size_t)i];
        psum += dd > 0 ? std::exp(-(dd / mid)) : 1.0;
      }
      if (std::fabs(psum - target) < TOL) break;
      if (psum > target) {
        hi = mid;
        mid = (lo + hi) / 2.0;
      } else {
        lo = mid;
        mid = std::isinf(hi) ? mid * 2 : (lo + hi) / 2.0;
      }
    }
    if (rho[(size_t)i] > 0.0)
      mid = std::max(mid, MIN_K_DIST_SCALE * mean_i);
    else
      mid = std::max(mid, MIN_K_DIST_SCALE * mean_all);
    sigma[(size_t)i] = mid;
  }
  // Directed membership strengths P, then fuzzy union P + P^T - P o P^T.
  std::vector<std::unordered_map<int32_t, float>> rows((size_t)n);
  CsrMatrix P(n, n);
  for (int64_t i = 0; i < n; ++i) {
    std::vector<std::pair<int32_t, float>> row;
    for (int t = 0; t < k; ++t) {
      int32_t j = kn.idx[(size_t)(i * k + t)];
      if (j < 0 || j == i) continue;
      double dd = kn.dist[(size_t)(i * k + t)] - rho[(size_t)i];
      float v = (dd <= 0 || sigma[(size_t)i] == 0) ? 1.f : (float)std::exp(-(dd / sigma[(size_t)i]));
      row.emplace_back(j, v);
    }
    std::sort(row.begin(), row.end());
    for (auto& e : row) {
      P.indices.push_back(e.first);
      P.data.push_back(e.second);
    }
    P.indptr[(size_t)i + 1] = (int64_t)P.indices.size();
  }
  CsrMatrix Pt = P.transpose();
  CsrMatrix G(n, n);
  for (int64_t i = 0; i < n; ++i) {
    int64_t a = P.indptr[(size_t)i], ae = P.indptr[(size_t)i + 1];
    int64_t b = Pt.indptr[(size_t)i], be = Pt.indptr[(size_t)i + 1];
    while (a < ae || b < be) {
      int32_t ja = a < ae ? P.indices[(size_t)a] : INT32_MAX;
      int32_t jb = b < be ? Pt.indices[(size_t)b] : INT32_MAX;
      float x = 0, y = 0;
      int32_t j;
      if (ja == jb) {
        j = ja;
        x = P.data[(size_t)a++];
        y = Pt.data[(size_t)b++];
      } else if (ja < jb) {
        j = ja;
        x = P.data[(size_t)a++];
      } else {
        j = jb;
        y = Pt.data[(size_t)b++];
      }
      float prod = x * y;
      float v = mix * (x + y - prod) + (1.f - mix) * prod;
      if (v != 0.f) {
        G.indices.push_back(j);
        G.data.push_back(v);
      }
    }
    G.indptr[(size_t)i + 1] = (int64_t)G.indices.size();
  }
  return G;
}

CsrMatrix snn_graph(const KnnResult& kn, double prune) {
  const int64_t n = kn.n;
  const int k = kn.k;
  std::vector<std::vector<int32_t>> rev((size_t)n);
  for (int64_t i = 0; i < n; ++i)
    for (int t = 0; t < k; ++t) {
      int32_t m = kn.idx[(size_t)(i * k + t)];
      if (m >= 0) rev[(size_t)m].push_back((int32_t)i);
    }
  std::vector<std::vector<std::pair<int32_t, float>>> rows((size_t)n);
#pragma omp parallel
  {
    std::vector<int32_t> cnt((size_t)n, 0);
    std::vector<int32_t> touched;
#pragma omp for schedule(dynamic, 64)
    for (int64_t i = 0; i < n; ++i) {
      touched.clear();
      for (int t = 0; t < k; ++t) {
        int32_t m = kn.idx[(size_t)(i * k + t)];
        if (m < 0) continue;
        for (int32_t j : rev[(size_t)m]) {
          if (cnt[(size_t)j]++ == 0) touched.push_back(j);
        }
      }
      std::sort(touched.begin(), touched.end());
      auto& row = rows[(size_t)i];
      for (int32_t j : touched) {
        double s = cnt[(size_t)j];
        double jac = s / (2.0 * k - s);
        if (jac >= prune) row.emplace_back(j, (float)jac);
        cnt[(size_t)j] = 0;
      }
    }
  }
  CsrMatrix G(n, n);
  for (int64_t i = 0; i < n; ++i) {
    for (auto& e : rows[(size_t)i]) {
      G.indices.push_back(e.first);
      G.data.push_back(e.second);
    }
    G.indptr[(size_t)i + 1] = (int64_t)G.indices.size();
  }
  return G;
}

void neighbors(Dataset& ds, const NeighborOptions& opt, Context& ctx) {
  std::string basis = opt.basis;
  if (basis.empty()) basis = ds.obsm.count("X_pca_harmony") ? "X_pca_harmony" : "X_pca";
  auto it = ds.obsm.find(basis);
  if (it == ds.obsm.end()) throw Error("neighbors: obsm['" + basis + "'] not found (run pca first)");
  DenseMatrix X = opt.n_pcs > 0 ? it->second.first_cols(opt.n_pcs) : it->second;
  KnnResult kn = knn(X, opt.n_neighbors, opt.metric, opt.method, ctx);
  ctx.run_cpu("neighbor_graph", [&] {
    ds.obsp["distances"] = knn_distance_matrix(kn);
    ds.obsp["connectivities"] = umap_connectivities(kn);
    if (opt.compute_snn) ds.obsp["snn"] = snn_graph(kn, opt.prune_snn);
  });
  ds.uns_str["neighbors_basis"] = basis;
  ds.uns["neighbors_n_neighbors"] = {(double)kn.k};
  ctx.log("neighbors: k=" + std::to_string(kn.k) + " on " + basis + " (" + std::to_string(X.ncols) + " dims)");
}

// ----------------------------------------------------------------------------- UMAP

std::pair<float, float> find_ab_params(float spread, float min_dist) {
  const int N = 300;
  std::vector<double> xv(N), yv(N);
  for (int i = 0; i < N; ++i) {
    xv[i] = 3.0 * spread * i / (N - 1);
    yv[i] = xv[i] < min_dist ? 1.0 : std::exp(-(xv[i] - min_dist) / spread);
  }
  auto residuals = [&](double a, double b, std::vector<double>& r, std::vector<double>* J) {
    double ss = 0;
    for (int i = 0; i < N; ++i) {
      double x = xv[i];
      double x2b = x > 0 ? std::pow(x, 2 * b) : 0.0;
      double den = 1 + a * x2b;
      r[i] = 1.0 / den - yv[i];
      ss += r[i] * r[i];
      if (J) {
        (*J)[2 * i] = -x2b / (den * den);
        (*J)[2 * i + 1] = x > 0 ? -a * x2b * 2.0 * std::log(x) / (den * den) : 0.0;
      }
    }
    return ss;
  };
  double a = 1, b = 1, lam = 1e-3;
  std::vector<double> r(N), J(2 * N), r2(N);
  double cost = residuals(a, b, r, &J);
  for (int it = 0; it < 500; ++it) {
    double A00 = 0, A01 = 0, A11 = 0, g0 = 0, g1 = 0;
    for (int i = 0; i < N; ++i) {
      A00 += J[2 * i] * J[2 * i];
      A01 += J[2 * i] * J[2 * i + 1];
      A11 += J[2 * i + 1] * J[2 * i + 1];
      g0 += J[2 * i] * r[i];
      g1 += J[2 * i + 1] * r[i];
    }
    bool improved = false;
    for (int tries = 0; tries < 20; ++tries) {
      double M00 = A00 * (1 + lam), M11 = A11 * (1 + lam);
      double det = M00 * M11 - A01 * A01;
      if (std::fabs(det) < 1e-300) {
        lam *= 10;
        continue;
      }
      double da = -(M11 * g0 - A01 * g1) / det, db = -(-A01 * g0 + M00 * g1) / det;
      double na = a + da, nb = b + db;
      if (na <= 0 || nb <= 0) {
        lam *= 10;
        continue;
      }
      double nc = residuals(na, nb, r2, nullptr);
      if (nc < cost) {
        a = na;
        b = nb;
        lam = std::max(lam / 10, 1e-12);
        improved = std::fabs(cost - nc) > 1e-15 * (1 + cost);
        cost = residuals(a, b, r, &J);
        break;
      }
      lam *= 10;
    }
    if (!improved) break;
  }
  return {(float)a, (float)b};
}

DenseMatrix spectral_embedding(const CsrMatrix& W, int dim, uint64_t seed) {
  // Top eigenvectors of S = (I + D^-1/2 W D^-1/2) / 2 (the smallest of the normalised
  // Laplacian), by Lanczos; the first (trivial) eigenvector is skipped.
  const int64_t n = W.nrows;
  std::vector<double> deg = W.row_sums();
  std::vector<double> dis((size_t)n);
  for (int64_t i = 0; i < n; ++i) dis[(size_t)i] = deg[(size_t)i] > 0 ? 1.0 / std::sqrt(deg[(size_t)i]) : 0.0;
  std::vector<double> wv(W.data.size());
  for (int64_t i = 0; i < n; ++i)
    for (int64_t p = W.indptr[(size_t)i]; p < W.indptr[(size_t)i + 1]; ++p)
      wv[(size_t)p] = 0.5 * W.data[(size_t)p] * dis[(size_t)i] * dis[(size_t)W.indices[(size_t)p]];
  std::vector<double> w, U;
  const int k = (int)std::min<int64_t>(dim + 1, n);
  const int64_t max_dim = std::max<int64_t>(k + 20, std::min<int64_t>(300, (int64_t)(4e8 / std::max<int64_t>(n, 1))));
  linalg::lanczos_topk(
      n, k,
      [&](const double* x, double* y) {
#pragma omp parallel for schedule(static)
        for (int64_t i = 0; i < n; ++i) {
          double s = 0.5 * x[i];
          for (int64_t p = W.indptr[(size_t)i]; p < W.indptr[(size_t)i + 1]; ++p) s += wv[(size_t)p] * x[W.indices[(size_t)p]];
          y[i] = s;
        }
      },
      seed ^ 0x5bec7ull, w, U, 1e-6, max_dim);
  DenseMatrix out(n, dim);
  for (int64_t i = 0; i < n; ++i)
    for (int c = 0; c < dim && c + 1 < k; ++c) out(i, c) = (float)U[(size_t)(i * k + c + 1)];
  return out;
}

void umap(Dataset& ds, const UmapOptions& opt, Context& ctx) {
  auto it = ds.obsp.find(opt.graph);
  if (it == ds.obsp.end()) throw Error("umap: obsp['" + opt.graph + "'] not found (run neighbors first)");
  const CsrMatrix& G0 = it->second;
  const int64_t n = G0.nrows;
  const int dim = opt.n_components;
  const int n_epochs = opt.n_epochs > 0 ? opt.n_epochs : (n <= 10000 ? 500 : 200);
  auto [a, b] = find_ab_params(opt.spread, opt.min_dist);

  float wmax = 0.f;
  for (float v : G0.data) wmax = std::max(wmax, v);
  const float wcut = wmax / (float)n_epochs;
  backend::UmapLayoutInput in;
  in.n = n;
  in.dim = dim;
  in.n_epochs = n_epochs;
  in.a = a;
  in.b = b;
  in.gamma = opt.repulsion_strength;
  in.initial_alpha = opt.learning_rate;
  in.negative_sample_rate = opt.negative_sample_rate;
  in.seed = ctx.seed;
  CsrMatrix G(n, n);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t p = G0.indptr[(size_t)i]; p < G0.indptr[(size_t)i + 1]; ++p) {
      float w = G0.data[(size_t)p];
      if (w < wcut || w <= 0.f) continue;
      G.indices.push_back(G0.indices[(size_t)p]);
      G.data.push_back(w);
      in.head.push_back((int32_t)i);
      in.tail.push_back(G0.indices[(size_t)p]);
      in.epochs_per_sample.push_back(wmax / w);
    }
    G.indptr[(size_t)i + 1] = (int64_t)G.indices.size();
  }

  DenseMatrix Y;
  std::mt19937_64 rng(ctx.seed ^ 0x0123abcdull);
  ctx.run_cpu("umap_init", [&] {
    if (opt.init == "spectral") {
      Y = spectral_embedding(G, dim, ctx.seed);
    } else if (opt.init == "pca") {
      std::string basis = ds.uns_str.count("neighbors_basis") ? ds.uns_str["neighbors_basis"] : "X_pca";
      Y = ds.obsm.at(basis).first_cols(dim);
    } else {
      Y = DenseMatrix(n, dim);
      std::uniform_real_distribution<float> u(-10.f, 10.f);
      for (auto& v : Y.v) v = u(rng);
    }
    float mx = 0.f;
    for (float v : Y.v) mx = std::max(mx, std::fabs(v));
    std::normal_distribution<float> noise(0.f, 0.0001f);
    float expansion = mx > 0 ? 10.f / mx : 1.f;
    for (auto& v : Y.v) v = v * expansion + noise(rng);
    for (int c = 0; c < dim; ++c) {
      float lo = 3e38f, hi = -3e38f;
      for (int64_t i = 0; i < n; ++i) {
        lo = std::min(lo, Y(i, c));
        hi = std::max(hi, Y(i, c));
      }
      float span = hi - lo > 0 ? hi - lo : 1.f;
      for (int64_t i = 0; i < n; ++i) Y(i, c) = 10.f * (Y(i, c) - lo) / span;
    }
  });
  DenseMatrix init = Y;
  ctx.dispatch(
      "umap",
      [&] {
        Y = init;
        backend::cuda::umap_layout(in, Y.data());
      },
      [&] {
        Y = init;
        backend::cpu::umap_layout(in, Y.data());
      });
  ds.obsm[opt.key_added] = std::move(Y);
  ctx.log("umap: " + std::to_string(n_epochs) + " epochs, a=" + std::to_string(a) + " b=" + std::to_string(b));
}

}  // namespace singular
