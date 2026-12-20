// Unit tests (no external framework). Run: ./singular_tests
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <numeric>
#include <random>
#include <string>

#include "backend.hpp"
#include "linalg/gemm.hpp"
#include "linalg/small.hpp"
#include "singular/singular.hpp"

using namespace singular;

static int g_fail = 0, g_pass = 0;
#define CHECK(cond)                                                              \
  do {                                                                           \
    if (cond) {                                                                  \
      ++g_pass;                                                                  \
    } else {                                                                     \
      ++g_fail;                                                                  \
      std::fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
    }                                                                            \
  } while (0)
#define CHECK_NEAR(a, b, tol)                                                                          \
  do {                                                                                                 \
    double _a = (a), _b = (b);                                                                         \
    if (std::fabs(_a - _b) <= (tol)) {                                                                 \
      ++g_pass;                                                                                        \
    } else {                                                                                           \
      ++g_fail;                                                                                        \
      std::fprintf(stderr, "  FAIL %s:%d: %s=%g vs %s=%g (tol %g)\n", __FILE__, __LINE__, #a, _a, #b, _b, \
                   (double)(tol));                                                                     \
    }                                                                                                  \
  } while (0)

static double ari(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  std::map<std::pair<int, int>, double> nij;
  std::map<int, double> ai, bj;
  for (size_t i = 0; i < a.size(); ++i) {
    nij[{a[i], b[i]}]++;
    ai[a[i]]++;
    bj[b[i]]++;
  }
  auto c2 = [](double x) { return x * (x - 1) / 2; };
  double s = 0, sa = 0, sb = 0;
  for (auto& kv : nij) s += c2(kv.second);
  for (auto& kv : ai) sa += c2(kv.second);
  for (auto& kv : bj) sb += c2(kv.second);
  double n = (double)a.size(), exp = sa * sb / c2(n), mx = 0.5 * (sa + sb);
  return (s - exp) / (mx - exp);
}

static void test_gemm() {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-1, 1);
  int shapes[][3] = {{1, 1, 1}, {7, 5, 3}, {33, 17, 9}, {130, 70, 300}, {5, 1100, 40}, {4500, 9, 13}, {64, 64, 1000}};
  for (auto& s : shapes)
    for (int ta = 0; ta < 2; ++ta)
      for (int tb = 0; tb < 2; ++tb) {
        int m = s[0], n = s[1], k = s[2];
        std::vector<float> A((size_t)m * k), B((size_t)k * n), C((size_t)m * n), R((size_t)m * n);
        for (auto& x : A) x = u(rng);
        for (auto& x : B) x = u(rng);
        for (size_t i = 0; i < C.size(); ++i) C[i] = R[i] = u(rng);
        int lda = ta ? m : k, ldb = tb ? k : n;
        linalg::sgemm(ta, tb, m, n, k, 0.7f, A.data(), lda, B.data(), ldb, 0.3f, C.data(), n);
        linalg::sgemm_reference(ta, tb, m, n, k, 0.7f, A.data(), lda, B.data(), ldb, 0.3f, R.data(), n);
        double err = 0;
        for (size_t i = 0; i < C.size(); ++i) err = std::max(err, (double)std::fabs(C[i] - R[i]));
        CHECK(err < 1e-3 * std::sqrt((double)k));
      }
}

static void test_sparse() {
  CsrMatrix m(3, 4);
  m.indptr = {0, 2, 3, 5};
  m.indices = {0, 3, 1, 0, 2};
  m.data = {1, 2, 3, 4, 5};
  CsrMatrix t = m.transpose();
  CHECK(t.nrows == 4 && t.ncols == 3 && t.nnz() == 5);
  CHECK(t.indptr[1] == 2 && t.indices[0] == 0 && t.indices[1] == 2);
  CsrMatrix tt = t.transpose();
  CHECK(tt.indices == m.indices && tt.data == m.data);
  CsrMatrix s = m.select_cols({3, 0});
  CHECK(s.ncols == 2 && s.nnz() == 3);
  auto d = s.to_dense();
  CHECK(d[0] == 2 && d[1] == 1 && d[5] == 4);
  CsrMatrix r = m.select_rows({2});
  CHECK(r.nnz() == 2 && r.data[1] == 5);
}

static void test_small_linalg() {
  std::vector<double> A = {4, 2, 0.6, 2, 3, 0.4, 0.6, 0.4, 2};
  std::vector<double> w, V;
  linalg::sym_eig(A, 3, w, V);
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * V[k * 3 + j];
      CHECK_NEAR(s, w[j] * V[i * 3 + j], 1e-10);
    }
  CHECK(w[0] >= w[1] && w[1] >= w[2]);
  std::vector<double> inv = A;
  CHECK(linalg::invert(inv, 3));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) s += A[i * 3 + k] * inv[k * 3 + j];
      CHECK_NEAR(s, i == j ? 1.0 : 0.0, 1e-12);
    }
  std::vector<double> L = A;
  CHECK(linalg::cholesky(L, 3));
  CHECK_NEAR(L[0] * L[0], 4.0, 1e-12);
}

static void test_pca() {
  // Rank-5 signal + noise; compare with the exact eigen-decomposition of the covariance.
  const int n = 800, p = 60, r = 5;
  std::mt19937 rng(2);
  std::normal_distribution<float> nd;
  std::vector<float> U((size_t)n * r), W((size_t)r * p), A((size_t)n * p);
  for (auto& x : U) x = nd(rng);
  for (auto& x : W) x = nd(rng);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < p; ++j) {
      float s = 0.2f * nd(rng) + 3.f;
      for (int q = 0; q < r; ++q) s += U[(size_t)i * r + q] * W[(size_t)q * p + j] * (float)(r - q);
      A[(size_t)i * p + j] = s;
    }
  std::vector<double> mean(p, 0), cov((size_t)p * p, 0);
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < p; ++j) mean[j] += A[(size_t)i * p + j] / n;
  for (int i = 0; i < n; ++i)
    for (int a = 0; a < p; ++a)
      for (int b = 0; b < p; ++b)
        cov[(size_t)a * p + b] += (A[(size_t)i * p + a] - mean[a]) * (A[(size_t)i * p + b] - mean[b]) / (n - 1);
  std::vector<double> w, V;
  linalg::sym_eig(cov, p, w, V);
  for (int solver : {1, 2}) {
    backend::PcaParams prm;
    prm.n_comps = 10;
    prm.solver = solver;
    backend::PcaOutput out;
    backend::cpu::pca(A.data(), n, p, prm, out);
    CHECK(out.k == 10);
    const double tol = solver == 1 ? 5e-4 : 2e-3;
    for (int j = 0; j < 10; ++j) CHECK_NEAR(out.variance[(size_t)j] / w[(size_t)j], 1.0, tol);
    for (int j = 0; j < r; ++j) {
      double dot = 0;
      for (int a = 0; a < p; ++a) dot += out.loadings[(size_t)a * 10 + j] * V[(size_t)a * p + j];
      CHECK_NEAR(std::fabs(dot), 1.0, 1e-3);
    }
    double err = 0;
    for (int i = 0; i < 50; ++i)
      for (int j = 0; j < 3; ++j) {
        double s = 0;
        for (int a = 0; a < p; ++a) s += (A[(size_t)i * p + a] - mean[a]) * out.loadings[(size_t)a * 10 + j];
        err = std::max(err, std::fabs(s - out.scores[(size_t)i * 10 + j]));
      }
    CHECK(err < 1e-2);
  }
  // Fewer rows than columns: exact solver works on the n x n Gram matrix; compare with p x p route.
  {
    const int n2 = 40;
    backend::PcaParams prm;
    prm.n_comps = 8;
    prm.solver = 1;
    backend::PcaOutput a, b;
    backend::cpu::pca(A.data(), n2, p, prm, a);                 // 40 x 60 -> Gram 40 x 40
    std::vector<float> At((size_t)n2 * p);
    for (size_t t = 0; t < At.size(); ++t) At[t] = A[t];
    prm.solver = 2;
    prm.n_iter = 30;
    backend::cpu::pca(At.data(), n2, p, prm, b);
    for (int j = 0; j < 8; ++j) CHECK_NEAR(a.variance[(size_t)j] / b.variance[(size_t)j], 1.0, 1e-3);
  }
  // Pure noise (flat spectrum): exact solver must match the covariance eigenvalues for all 50 components.
  {
    const int nn = 2000, pp = 300;
    std::vector<float> B((size_t)nn * pp);
    for (auto& x : B) x = nd(rng);
    std::vector<double> mu(pp, 0), C((size_t)pp * pp, 0);
    for (int i = 0; i < nn; ++i)
      for (int j = 0; j < pp; ++j) mu[j] += B[(size_t)i * pp + j] / nn;
    for (int i = 0; i < nn; ++i)
      for (int a = 0; a < pp; ++a) {
        double da = B[(size_t)i * pp + a] - mu[a];
        for (int b2 = a; b2 < pp; ++b2) C[(size_t)a * pp + b2] += da * (B[(size_t)i * pp + b2] - mu[b2]) / (nn - 1);
      }
    for (int a = 0; a < pp; ++a)
      for (int b2 = 0; b2 < a; ++b2) C[(size_t)a * pp + b2] = C[(size_t)b2 * pp + a];
    std::vector<double> ev, EV;
    linalg::sym_eig(C, pp, ev, EV);
    backend::PcaParams prm;
    prm.n_comps = 50;
    prm.solver = 1;
    backend::PcaOutput o;
    backend::cpu::pca(B.data(), nn, pp, prm, o);
    double worst = 0;
    for (int j = 0; j < 50; ++j) worst = std::max(worst, std::fabs(o.variance[(size_t)j] / ev[(size_t)j] - 1.0));
    std::fprintf(stderr, "  exact PCA on noise: worst relative eigenvalue error over 50 PCs %.2e\n", worst);
    CHECK(worst < 1e-4);
  }
}

static DenseMatrix blobs(int n, int d, int k, uint64_t seed, std::vector<int32_t>* lab = nullptr) {
  std::mt19937 rng((unsigned)seed);
  std::normal_distribution<float> nd;
  std::vector<std::vector<float>> centers((size_t)k, std::vector<float>((size_t)d));
  for (auto& c : centers)
    for (auto& x : c) x = 6.f * nd(rng);
  DenseMatrix X(n, d);
  if (lab) lab->resize((size_t)n);
  for (int i = 0; i < n; ++i) {
    int c = i % k;
    if (lab) (*lab)[(size_t)i] = c;
    for (int j = 0; j < d; ++j) X(i, j) = centers[(size_t)c][(size_t)j] + nd(rng);
  }
  return X;
}

static void test_knn() {
  DenseMatrix X = blobs(1500, 12, 6, 3);
  const int k = 15;
  Context ctx;
  ctx.verbose = 0;
  ctx.device = Device::CPU;
  KnnResult ex = knn(X, k, "euclidean", KnnMethod::Exact, ctx);
  // Naive check for a few points.
  for (int i : {0, 77, 1499}) {
    std::vector<std::pair<float, int>> d;
    for (int j = 0; j < X.nrows; ++j) {
      float s = 0;
      for (int c = 0; c < X.ncols; ++c) s += (X(i, c) - X(j, c)) * (X(i, c) - X(j, c));
      d.emplace_back(std::sqrt(s), j);
    }
    std::sort(d.begin(), d.end());
    CHECK(ex.idx[(size_t)i * k] == i);
    for (int t = 1; t < k; ++t) CHECK_NEAR(ex.dist[(size_t)i * k + t], d[(size_t)t].first, 1e-3);
  }
  KnnResult ap = knn_nndescent(X, k, false, 7);
  double hit = 0;
  for (int i = 0; i < X.nrows; ++i) {
    std::vector<int32_t> a(ex.idx.begin() + (size_t)i * k, ex.idx.begin() + (size_t)(i + 1) * k);
    std::sort(a.begin(), a.end());
    for (int t = 0; t < k; ++t) hit += std::binary_search(a.begin(), a.end(), ap.idx[(size_t)i * k + t]);
  }
  double recall = hit / (X.nrows * (double)k);
  std::fprintf(stderr, "  nn-descent recall: %.4f\n", recall);
  CHECK(recall > 0.95);
  KnnResult cs = knn(X, k, "cosine", KnnMethod::Exact, ctx);
  CHECK(cs.idx[0] == 0 && cs.dist[1] >= 0.f && cs.dist[1] <= 2.f);

  CsrMatrix G = umap_connectivities(ex);
  CsrMatrix Gt = G.transpose();
  double asym = 0;
  for (size_t p = 0; p < G.data.size(); ++p) {
    CHECK(G.data[p] > 0.f && G.data[p] <= 1.f + 1e-6f);
    asym = std::max(asym, (double)std::fabs(G.data[p] - Gt.data[p]));
  }
  CHECK(G.indices == Gt.indices);
  CHECK(asym < 1e-6);
  CsrMatrix S = snn_graph(ex, 1.0 / 15);
  CHECK(S.nrows == X.nrows);
  bool diag_ok = true;
  for (int64_t i = 0; i < S.nrows; ++i) {
    bool found = false;
    for (int64_t p = S.indptr[(size_t)i]; p < S.indptr[(size_t)i + 1]; ++p)
      if (S.indices[(size_t)p] == i) found = std::fabs(S.data[(size_t)p] - 1.f) < 1e-6f;
    diag_ok &= found;
  }
  CHECK(diag_ok);
}

static void test_umap_params() {
  auto ab1 = find_ab_params(1.0f, 0.1f);
  CHECK_NEAR(ab1.first, 1.577, 0.01);
  CHECK_NEAR(ab1.second, 0.895, 0.01);
  auto ab2 = find_ab_params(1.0f, 0.5f);
  CHECK_NEAR(ab2.first, 0.583, 0.01);
  CHECK_NEAR(ab2.second, 1.334, 0.01);
}

static CsrMatrix planted(int n, int k, double pin, double pout, uint64_t seed, std::vector<int32_t>& truth) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> U;
  truth.resize((size_t)n);
  for (int i = 0; i < n; ++i) truth[(size_t)i] = i * k / n;
  std::vector<std::vector<int32_t>> adj((size_t)n);
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j)
      if (U(rng) < (truth[(size_t)i] == truth[(size_t)j] ? pin : pout)) {
        adj[(size_t)i].push_back(j);
        adj[(size_t)j].push_back(i);
      }
  CsrMatrix G(n, n);
  for (int i = 0; i < n; ++i) {
    std::sort(adj[(size_t)i].begin(), adj[(size_t)i].end());
    for (int32_t j : adj[(size_t)i]) {
      G.indices.push_back(j);
      G.data.push_back(1.f);
    }
    G.indptr[(size_t)i + 1] = (int64_t)G.indices.size();
  }
  return G;
}

static void test_clustering() {
  std::vector<int32_t> truth;
  CsrMatrix G = planted(400, 5, 0.25, 0.01, 11, truth);
  double qL = 0, qV = 0;
  auto le = leiden(G, 1.0, -1, 1, &qL);
  auto lo = louvain(G, 1.0, 1, &qV);
  std::fprintf(stderr, "  leiden Q=%.4f ARI=%.3f | louvain Q=%.4f ARI=%.3f\n", qL, ari(le, truth), qV, ari(lo, truth));
  CHECK(ari(le, truth) > 0.95);
  CHECK(ari(lo, truth) > 0.95);
  CHECK_NEAR(modularity(G, le), qL, 1e-9);
  CHECK(qL > 0.6);
  // Higher resolution -> more clusters.
  auto hi = leiden(G, 3.0, 2, 1);
  int nhi = *std::max_element(hi.begin(), hi.end()) + 1, nle = *std::max_element(le.begin(), le.end()) + 1;
  CHECK(nhi >= nle);
  // Labels ordered by size.
  std::vector<int> sz((size_t)nle, 0);
  for (int32_t x : le) sz[(size_t)x]++;
  CHECK(std::is_sorted(sz.rbegin(), sz.rend()));
}

static void test_loess() {
  std::vector<double> x, y;
  for (int i = 0; i < 300; ++i) {
    double t = i / 30.0;
    x.push_back(t);
    y.push_back(1.0 - 0.5 * t + 0.2 * t * t);
  }
  std::vector<double> f = loess_fit(x, y, 0.3);
  double err = 0;
  for (size_t i = 0; i < x.size(); ++i) err = std::max(err, std::fabs(f[i] - y[i]));
  CHECK(err < 1e-8);
}

static void test_markers() {
  // x = group A, y = group B; reference values from scipy.
  std::vector<double> x{0, 0, 1.5, 2.0, 0, 3.1, 0.7}, y{0, 0.5, 0, 0, 0, 0.2, 0, 1.1};
  Dataset ds;
  CsrMatrix C((int64_t)(x.size() + y.size()), 1);
  std::vector<int32_t> grp;
  for (size_t i = 0; i < x.size() + y.size(); ++i) {
    double v = i < x.size() ? x[i] : y[i - x.size()];
    if (v != 0) {
      C.indices.push_back(0);
      C.data.push_back((float)v);
    }
    C.indptr[i + 1] = (int64_t)C.indices.size();
    ds.obs.index.push_back("c" + std::to_string(i));
    grp.push_back(i < x.size() ? 0 : 1);
  }
  ds.var.index = {"G"};
  ds.layers["data"] = C;
  ds.obs.set_categorical("g", grp, {"A", "B"});
  Context ctx;
  ctx.verbose = 0;
  MarkerOptions mo;
  mo.groupby = "g";
  auto rows = rank_genes_groups(ds, mo, ctx);
  CHECK(rows.size() == 2);
  CHECK_NEAR(rows[0].score, 1.2151388809514736, 1e-6);
  CHECK_NEAR(rows[0].pval, 0.22431312651115398, 1e-6);
  mo.tie_correct = true;
  rows = rank_genes_groups(ds, mo, ctx);
  CHECK_NEAR(rows[0].pval, 0.1875025871422541, 1e-6);
  mo.method = DeMethod::TTest;
  rows = rank_genes_groups(ds, mo, ctx);
  CHECK_NEAR(rows[0].score, 1.714390131037978, 1e-6);
  CHECK_NEAR(rows[0].pval, 0.129411839589389, 1e-6);
  CHECK_NEAR(rows[0].pct1, 4.0 / 7, 1e-12);
}

static void test_harmony() {
  // Two batches shifted in PC space; three shared cell types.
  const int n = 1200, d = 10;
  std::vector<int32_t> type;
  DenseMatrix X = blobs(n, d, 3, 5, &type);
  std::vector<int32_t> batch((size_t)n);
  std::mt19937 rng(9);
  for (int i = 0; i < n; ++i) {
    batch[(size_t)i] = (int32_t)(rng() % 2);
    if (batch[(size_t)i]) X(i, 0) += 8.f, X(i, 1) -= 5.f;
  }
  Dataset ds;
  for (int i = 0; i < n; ++i) ds.obs.index.push_back(std::to_string(i));
  ds.obs.set_categorical("batch", batch, {"a", "b"});
  ds.obsm["X_pca"] = X;
  Context ctx;
  ctx.verbose = 0;
  HarmonyOptions ho;
  ho.batch_keys = {"batch"};
  harmony(ds, ho, ctx);
  auto mixing = [&](const DenseMatrix& Z) {
    KnnResult kn = knn(Z, 20, "euclidean", KnnMethod::Exact, ctx);
    double same_batch = 0, same_type = 0;
    for (int i = 0; i < n; ++i)
      for (int t = 1; t < 20; ++t) {
        int j = kn.idx[(size_t)i * 20 + t];
        same_batch += batch[(size_t)i] == batch[(size_t)j];
        same_type += type[(size_t)i] == type[(size_t)j];
      }
    return std::make_pair(same_batch / (n * 19.0), same_type / (n * 19.0));
  };
  auto before = mixing(X), after = mixing(ds.obsm["X_pca_harmony"]);
  std::fprintf(stderr, "  harmony same-batch neighbours %.3f -> %.3f, same-type %.3f -> %.3f\n", before.first,
               after.first, before.second, after.second);
  CHECK(before.first > 0.9);
  CHECK(after.first < 0.65);
  CHECK(after.second > 0.97);
}

static void test_pipeline() {
  SimulationOptions so;
  so.n_cells = 3000;
  so.n_genes = 1500;
  so.n_clusters = 6;
  so.seed = 4;
  Dataset ds = simulate_counts(so);
  std::vector<int32_t> truth = ds.obs.get("true_cluster").codes;
  Context ctx;
  ctx.verbose = 0;
  PipelineConfig c;
  c.min_genes = 50;
  c.n_top_genes = 800;
  c.resolution = 0.3;
  auto markers = run_pipeline(ds, c, ctx);
  CHECK(ds.n_obs() > 2900);
  std::vector<int32_t> t2;
  for (auto& bc : ds.obs.index) t2.push_back(truth[(size_t)std::stol(bc.substr(4))]);
  double a = ari(ds.obs.get("leiden").codes, t2);
  std::fprintf(stderr, "  scanpy preset: ARI vs truth %.3f\n", a);
  CHECK(a > 0.9);
  CHECK(ds.obsm.count("X_umap") && ds.obsm["X_umap"].ncols == 2);
  CHECK(!markers.empty());

  Dataset ds2 = simulate_counts(so);
  PipelineConfig s;
  s.preset = "seurat";
  s.min_genes = 50;
  s.n_top_genes = 800;
  s.resolution = 0.3;
  s.n_marker_genes = 10;
  run_pipeline(ds2, s, ctx);
  double a2 = ari(ds2.obs.get("seurat_clusters").codes, t2);
  std::fprintf(stderr, "  seurat preset: ARI vs truth %.3f\n", a2);
  CHECK(a2 > 0.9);

  Dataset ds3 = simulate_counts(so);
  PipelineConfig pr;
  pr.normalization = "pearson";
  pr.min_genes = 50;
  pr.n_top_genes = 800;
  pr.resolution = 0.3;
  pr.markers = false;
  run_pipeline(ds3, pr, ctx);
  double a3 = ari(ds3.obs.get("leiden").codes, t2);
  std::fprintf(stderr, "  pearson residuals: ARI vs truth %.3f\n", a3);
  CHECK(a3 > 0.9);
}

#ifdef SINGULAR_HAVE_CUDA
// GPU vs CPU agreement (only meaningful on a machine with a GPU).
static void test_gpu_vs_cpu() {
  if (gpu_info().device_count == 0) {
    std::fprintf(stderr, "  (no GPU present: skipped)\n");
    return;
  }
  DenseMatrix X = blobs(3000, 30, 5, 21);
  backend::PcaParams prm;
  prm.n_comps = 10;
  backend::PcaOutput a, b;
  backend::cpu::pca(X.data(), X.nrows, X.ncols, prm, a);
  backend::cuda::pca(X.data(), X.nrows, X.ncols, prm, b);
  for (int j = 0; j < 10; ++j) CHECK_NEAR(a.variance[(size_t)j] / b.variance[(size_t)j], 1.0, 1e-3);
  const int k = 15;
  std::vector<int32_t> i1((size_t)X.nrows * k), i2((size_t)X.nrows * k);
  std::vector<float> d1((size_t)X.nrows * k), d2((size_t)X.nrows * k);
  backend::cpu::knn(X.data(), X.nrows, X.ncols, k, false, i1.data(), d1.data());
  backend::cuda::knn(X.data(), X.nrows, X.ncols, k, false, i2.data(), d2.data());
  double maxd = 0;
  for (size_t t = 0; t < d1.size(); ++t) maxd = std::max(maxd, (double)std::fabs(d1[t] - d2[t]));
  CHECK(maxd < 1e-2);
  std::vector<float> Y1 = X.v, Y2 = X.v, m1(30), s1(30), m2(30), s2(30);
  backend::ScaleParams sp;
  backend::cpu::regress_scale(Y1.data(), X.nrows, 30, nullptr, 0, sp, m1.data(), s1.data());
  backend::cuda::regress_scale(Y2.data(), X.nrows, 30, nullptr, 0, sp, m2.data(), s2.data());
  double e = 0;
  for (size_t t = 0; t < Y1.size(); ++t) e = std::max(e, (double)std::fabs(Y1[t] - Y2[t]));
  CHECK(e < 1e-3);
}
#endif

int main() {
  struct T {
    const char* name;
    std::function<void()> fn;
  };
  std::vector<T> tests = {{"gemm", test_gemm},       {"sparse", test_sparse},         {"small_linalg", test_small_linalg},
                          {"pca", test_pca},         {"knn+graphs", test_knn},        {"umap_ab", test_umap_params},
                          {"clustering", test_clustering}, {"loess", test_loess},     {"markers", test_markers},
                          {"harmony", test_harmony}, {"pipeline", test_pipeline}};
#ifdef SINGULAR_HAVE_CUDA
  tests.push_back({"gpu_vs_cpu", test_gpu_vs_cpu});
#endif
  for (auto& t : tests) {
    int before = g_fail;
    std::fprintf(stderr, "[%s]\n", t.name);
    try {
      t.fn();
    } catch (const std::exception& e) {
      ++g_fail;
      std::fprintf(stderr, "  EXCEPTION: %s\n", e.what());
    }
    std::fprintf(stderr, "  %s\n", g_fail == before ? "ok" : "FAILED");
  }
  std::fprintf(stderr, "\n%d checks passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
