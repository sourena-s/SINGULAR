#include "singular/preprocessing.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <unordered_map>

#include "backend.hpp"

namespace singular {

namespace {

bool has_prefix(const std::string& s, const std::vector<std::string>& prefixes) {
  for (auto& p : prefixes)
    if (s.size() >= p.size() && s.compare(0, p.size(), p) == 0) return true;
  return false;
}

// Gene symbols: var index, or var["gene_symbols"] / var["feature_name"] if the index holds IDs.
std::vector<std::string> gene_symbols(const Dataset& ds) {
  for (const char* c : {"gene_symbols", "feature_name", "gene_name"})
    if (ds.var.has(c)) {
      const Column& col = ds.var.get(c);
      std::vector<std::string> out(col.size());
      for (size_t i = 0; i < col.size(); ++i) out[i] = col.as_string(i);
      return out;
    }
  return ds.var.index;
}

double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  size_t m = v.size() / 2;
  std::nth_element(v.begin(), v.begin() + m, v.end());
  double hi = v[m];
  if (v.size() % 2) return hi;
  double lo = *std::max_element(v.begin(), v.begin() + m);
  return 0.5 * (lo + hi);
}

double percentile_linear(std::vector<double> v, double q) {  // numpy default (linear)
  std::sort(v.begin(), v.end());
  if (v.empty()) return NAN;
  double pos = q / 100.0 * (double)(v.size() - 1);
  size_t lo = (size_t)std::floor(pos), hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (pos - (double)lo) * (v[hi] - v[lo]);
}

// Per-gene mean and variance (ddof=1) of a CSR matrix, optionally of f(x).
template <class F>
void gene_mean_var(const CsrMatrix& X, F f, std::vector<double>& mean, std::vector<double>& var,
                   const std::vector<int64_t>* rows = nullptr) {
  const int64_t g = X.ncols;
  const int64_t n = rows ? (int64_t)rows->size() : X.nrows;
  mean.assign((size_t)g, 0.0);
  var.assign((size_t)g, 0.0);
  std::vector<double> s1((size_t)g, 0.0), s2((size_t)g, 0.0);
  auto visit = [&](int64_t i) {
    for (int64_t p = X.indptr[(size_t)i]; p < X.indptr[(size_t)i + 1]; ++p) {
      double v = f((double)X.data[(size_t)p]);
      s1[(size_t)X.indices[(size_t)p]] += v;
      s2[(size_t)X.indices[(size_t)p]] += v * v;
    }
  };
  if (rows)
    for (int64_t i : *rows) visit(i);
  else
    for (int64_t i = 0; i < X.nrows; ++i) visit(i);
  for (int64_t j = 0; j < g; ++j) {
    double m = n > 0 ? s1[(size_t)j] / (double)n : 0.0;
    mean[(size_t)j] = m;
    var[(size_t)j] = n > 1 ? std::max(0.0, (s2[(size_t)j] - (double)n * m * m) / (double)(n - 1)) : 0.0;
  }
}

}  // namespace

// ----------------------------------------------------------------------------- QC

void calculate_qc_metrics(Dataset& ds, const QcOptions& opt) {
  const CsrMatrix& X = ds.counts();
  const int64_t n = X.nrows, g = X.ncols;
  std::vector<std::string> sym = gene_symbols(ds);
  std::vector<bool> mt((size_t)g), ribo((size_t)g);
  for (int64_t j = 0; j < g; ++j) {
    mt[(size_t)j] = has_prefix(sym[(size_t)j], opt.mito_prefixes);
    ribo[(size_t)j] = has_prefix(sym[(size_t)j], opt.ribo_prefixes);
  }
  std::vector<double> ngenes((size_t)n), total((size_t)n), tmt((size_t)n), tribo((size_t)n);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    double t = 0, m = 0, r = 0;
    int64_t c = 0;
    for (int64_t p = X.indptr[(size_t)i]; p < X.indptr[(size_t)i + 1]; ++p) {
      double v = X.data[(size_t)p];
      if (v == 0) continue;
      ++c;
      t += v;
      int32_t j = X.indices[(size_t)p];
      if (mt[(size_t)j]) m += v;
      if (ribo[(size_t)j]) r += v;
    }
    ngenes[(size_t)i] = (double)c;
    total[(size_t)i] = t;
    tmt[(size_t)i] = m;
    tribo[(size_t)i] = r;
  }
  std::vector<double> pmt((size_t)n), pribo((size_t)n);
  for (int64_t i = 0; i < n; ++i) {
    pmt[(size_t)i] = total[(size_t)i] > 0 ? 100.0 * tmt[(size_t)i] / total[(size_t)i] : 0.0;
    pribo[(size_t)i] = total[(size_t)i] > 0 ? 100.0 * tribo[(size_t)i] / total[(size_t)i] : 0.0;
  }
  ds.obs.set_numeric("n_genes_by_counts", ngenes);
  ds.obs.set_numeric("total_counts", total);
  ds.obs.set_numeric("total_counts_mt", tmt);
  ds.obs.set_numeric("pct_counts_mt", pmt);
  ds.obs.set_numeric("pct_counts_ribo", pribo);

  std::vector<int64_t> ncells = X.col_nnz();
  std::vector<double> gsum = X.col_sums();
  std::vector<double> nc((size_t)g), mc((size_t)g), drop((size_t)g);
  for (int64_t j = 0; j < g; ++j) {
    nc[(size_t)j] = (double)ncells[(size_t)j];
    mc[(size_t)j] = n ? gsum[(size_t)j] / (double)n : 0.0;
    drop[(size_t)j] = n ? 100.0 * (1.0 - (double)ncells[(size_t)j] / (double)n) : 0.0;
  }
  ds.var.set_bool("mt", mt);
  ds.var.set_bool("ribo", ribo);
  ds.var.set_numeric("n_cells_by_counts", nc);
  ds.var.set_numeric("mean_counts", mc);
  ds.var.set_numeric("pct_dropout_by_counts", drop);
  ds.var.set_numeric("total_counts", gsum);
}

std::vector<int64_t> filter_cells(Dataset& ds, const CellFilter& f, Context& ctx) {
  if (!ds.obs.has("total_counts")) calculate_qc_metrics(ds);
  const Column& ng = ds.obs.get("n_genes_by_counts");
  const Column& tc = ds.obs.get("total_counts");
  const Column& mt = ds.obs.get("pct_counts_mt");
  std::vector<int64_t> keep;
  for (int64_t i = 0; i < ds.n_obs(); ++i) {
    double genes = ng.num[(size_t)i], counts = tc.num[(size_t)i], pm = mt.num[(size_t)i];
    if (genes < (double)f.min_genes) continue;
    if (f.max_genes >= 0 && genes > (double)f.max_genes) continue;
    if (counts < f.min_counts) continue;
    if (f.max_counts >= 0 && counts > f.max_counts) continue;
    if (f.max_pct_mt >= 0 && pm > f.max_pct_mt) continue;
    keep.push_back(i);
  }
  ctx.log("filter_cells: kept " + std::to_string(keep.size()) + " / " + std::to_string(ds.n_obs()) + " cells");
  if ((int64_t)keep.size() != ds.n_obs()) ds.subset_obs(keep);
  return keep;
}

std::vector<int64_t> filter_genes(Dataset& ds, int64_t min_cells, Context& ctx) {
  std::vector<int64_t> nnz = ds.counts().col_nnz();
  std::vector<int64_t> keep;
  for (int64_t j = 0; j < ds.n_vars(); ++j)
    if (nnz[(size_t)j] >= min_cells) keep.push_back(j);
  ctx.log("filter_genes: kept " + std::to_string(keep.size()) + " / " + std::to_string(ds.n_vars()) + " genes");
  if ((int64_t)keep.size() != ds.n_vars()) ds.subset_vars(keep);
  if (ds.var.has("n_cells_by_counts")) {
    std::vector<int64_t> nn = ds.counts().col_nnz();
    std::vector<double> v(nn.begin(), nn.end());
    ds.var.set_numeric("n_cells_by_counts", v);
  }
  return keep;
}

// ------------------------------------------------------------------- normalisation

void normalize(Dataset& ds, const NormalizeOptions& opt, Context& ctx) {
  ctx.run_cpu("normalize", [&] {
    const CsrMatrix& C = ds.counts();
    std::vector<double> tot = C.row_sums();
    double target = opt.target_sum;
    if (target <= 0) {
      std::vector<double> nz;
      for (double t : tot)
        if (t > 0) nz.push_back(t);
      target = median(nz);
    }
    CsrMatrix D = C;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < D.nrows; ++i) {
      double t = tot[(size_t)i];
      double f = t > 0 ? target / t : 0.0;
      for (int64_t p = D.indptr[(size_t)i]; p < D.indptr[(size_t)i + 1]; ++p) {
        double v = D.data[(size_t)p] * f;
        D.data[(size_t)p] = (float)(opt.log1p ? std::log1p(v) : v);
      }
    }
    ds.layers["data"] = std::move(D);
    ds.uns["normalize_target_sum"] = {target};
  });
}

// ------------------------------------------------------------------------------ HVG

HvgFlavor parse_hvg_flavor(const std::string& s) {
  if (s == "seurat") return HvgFlavor::Seurat;
  if (s == "cell_ranger") return HvgFlavor::CellRanger;
  if (s == "seurat_v3" || s == "vst") return HvgFlavor::SeuratV3;
  if (s == "pearson_residuals" || s == "pearson") return HvgFlavor::PearsonResiduals;
  throw Error("unknown HVG flavor '" + s + "' (seurat, cell_ranger, seurat_v3, pearson_residuals)");
}

std::vector<double> loess_fit(const std::vector<double>& x, const std::vector<double>& y, double span) {
  const int64_t n = (int64_t)x.size();
  std::vector<double> fit((size_t)n, 0.0);
  if (n == 0) return fit;
  std::vector<int64_t> order((size_t)n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return x[(size_t)a] < x[(size_t)b]; });
  std::vector<double> xs((size_t)n), ys((size_t)n);
  for (int64_t i = 0; i < n; ++i) {
    xs[(size_t)i] = x[(size_t)order[(size_t)i]];
    ys[(size_t)i] = y[(size_t)order[(size_t)i]];
  }
  const int64_t q = std::max<int64_t>(3, std::min<int64_t>(n, (int64_t)std::floor((double)n * span)));
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    const double x0 = xs[(size_t)i];
    // Window of q points closest to x0 (contiguous in sorted order).
    int64_t lo = std::max<int64_t>(0, i - q + 1), hi = std::min<int64_t>(i, n - q);
    while (lo < hi) {
      int64_t mid = (lo + hi) / 2;
      if (x0 - xs[(size_t)mid] > xs[(size_t)(mid + q)] - x0)
        lo = mid + 1;
      else
        hi = mid;
    }
    const int64_t a = lo, b = lo + q;  // [a, b)
    double h = std::max(x0 - xs[(size_t)a], xs[(size_t)(b - 1)] - x0);
    if (h <= 0) h = 1e-12;
    h *= 1.0000001;
    double S[5] = {0, 0, 0, 0, 0}, T[3] = {0, 0, 0};
    for (int64_t j = a; j < b; ++j) {
      double dx = xs[(size_t)j] - x0;
      double u = std::fabs(dx) / h;
      double w = u < 1 ? std::pow(1 - u * u * u, 3) : 0.0;
      double p = w;
      for (int t = 0; t < 5; ++t) {
        S[t] += p;
        if (t < 3) T[t] += p * ys[(size_t)j];
        p *= dx;
      }
    }
    // Solve [S0 S1 S2; S1 S2 S3; S2 S3 S4] beta = T for the intercept.
    double M[3][4] = {{S[0], S[1], S[2], T[0]}, {S[1], S[2], S[3], T[1]}, {S[2], S[3], S[4], T[2]}};
    bool ok = true;
    for (int c = 0; c < 3 && ok; ++c) {
      int piv = c;
      for (int r = c + 1; r < 3; ++r)
        if (std::fabs(M[r][c]) > std::fabs(M[piv][c])) piv = r;
      if (std::fabs(M[piv][c]) < 1e-300) {
        ok = false;
        break;
      }
      for (int k = 0; k < 4; ++k) std::swap(M[c][k], M[piv][k]);
      for (int r = 0; r < 3; ++r) {
        if (r == c) continue;
        double f = M[r][c] / M[c][c];
        for (int k = c; k < 4; ++k) M[r][k] -= f * M[c][k];
      }
    }
    fit[(size_t)order[(size_t)i]] = ok ? M[0][3] / M[0][0] : (S[0] > 0 ? T[0] / S[0] : ys[(size_t)i]);
  }
  return fit;
}

namespace {

void hvg_dispersion(Dataset& ds, const HvgOptions& opt) {
  const bool seurat = opt.flavor == HvgFlavor::Seurat;
  const CsrMatrix& X = ds.expr();
  const int64_t g = X.ncols;
  std::vector<double> mean, var;
  if (seurat)
    gene_mean_var(X, [](double v) { return std::expm1(v); }, mean, var);
  else
    gene_mean_var(X, [](double v) { return v; }, mean, var);
  std::vector<int64_t> nnz = X.col_nnz();
  std::vector<double> disp((size_t)g, NAN), means((size_t)g, 0.0);
  std::vector<int64_t> expressed;
  for (int64_t j = 0; j < g; ++j) {
    if (nnz[(size_t)j] == 0) continue;
    expressed.push_back(j);
    double m = mean[(size_t)j] == 0 ? 1e-12 : mean[(size_t)j];
    double d = var[(size_t)j] / m;
    if (seurat) {
      d = d == 0 ? NAN : std::log(d);
      m = std::log1p(m);
    }
    disp[(size_t)j] = d;
    means[(size_t)j] = m;
  }
  // Mean bins (pandas.cut semantics: right-closed intervals).
  std::vector<double> edges;
  if (seurat) {
    double mn = 1e300, mx = -1e300;
    for (int64_t j : expressed) {
      mn = std::min(mn, means[(size_t)j]);
      mx = std::max(mx, means[(size_t)j]);
    }
    double w = (mx - mn) / opt.n_bins;
    for (int b = 0; b <= opt.n_bins; ++b) edges.push_back(mn + w * b);
    edges[0] = mn - (mx - mn) * 0.001;
  } else {
    std::vector<double> mv;
    for (int64_t j : expressed) mv.push_back(means[(size_t)j]);
    edges.push_back(-INFINITY);
    for (int q = 10; q <= 100; q += 5) edges.push_back(percentile_linear(mv, q));
    edges.push_back(INFINITY);
  }
  const int nb = (int)edges.size() - 1;
  std::vector<int> bin((size_t)g, -1);
  for (int64_t j : expressed) {
    int b = (int)(std::lower_bound(edges.begin() + 1, edges.end(), means[(size_t)j]) - (edges.begin() + 1));
    bin[(size_t)j] = std::min(std::max(b, 0), nb - 1);
  }
  std::vector<std::vector<double>> per((size_t)nb);
  for (int64_t j : expressed)
    if (!std::isnan(disp[(size_t)j])) per[(size_t)bin[(size_t)j]].push_back(disp[(size_t)j]);
  std::vector<double> avg((size_t)nb, NAN), dev((size_t)nb, NAN);
  for (int b = 0; b < nb; ++b) {
    auto& v = per[(size_t)b];
    if (v.empty()) continue;
    if (seurat) {
      double s = 0;
      for (double x : v) s += x;
      double m = s / (double)v.size();
      avg[(size_t)b] = m;
      if (v.size() > 1) {
        double ss = 0;
        for (double x : v) ss += (x - m) * (x - m);
        dev[(size_t)b] = std::sqrt(ss / (double)(v.size() - 1));
      } else {
        dev[(size_t)b] = m;  // single gene in bin -> normalised dispersion 1
        avg[(size_t)b] = 0;
      }
    } else {
      double med = median(v);
      std::vector<double> ad;
      for (double x : v) ad.push_back(std::fabs(x - med));
      avg[(size_t)b] = med;
      dev[(size_t)b] = median(ad) / 0.6744897501960817;  // statsmodels.robust.mad
    }
  }
  std::vector<double> dnorm((size_t)g, 0.0);
  for (int64_t j : expressed) {
    int b = bin[(size_t)j];
    dnorm[(size_t)j] = (disp[(size_t)j] - avg[(size_t)b]) / dev[(size_t)b];
  }
  std::vector<bool> hv((size_t)g, false);
  if (opt.n_top_genes > 0) {
    std::vector<double> vals;
    for (int64_t j : expressed)
      if (!std::isnan(dnorm[(size_t)j])) vals.push_back(dnorm[(size_t)j]);
    std::sort(vals.begin(), vals.end(), std::greater<double>());
    size_t nt = std::min<size_t>((size_t)opt.n_top_genes, vals.size());
    double cut = nt ? vals[nt - 1] : INFINITY;
    for (int64_t j : expressed) {
      double d = std::isnan(dnorm[(size_t)j]) ? -INFINITY : dnorm[(size_t)j];
      hv[(size_t)j] = d >= cut;
    }
  } else {
    for (int64_t j : expressed) {
      double d = std::isnan(dnorm[(size_t)j]) ? 0.0 : dnorm[(size_t)j];
      double m = means[(size_t)j];
      hv[(size_t)j] = m > opt.min_mean && m < opt.max_mean && d > opt.min_disp && d < opt.max_disp;
    }
  }
  for (int64_t j = 0; j < g; ++j)
    if (nnz[(size_t)j] == 0) {
      disp[(size_t)j] = 0;
      dnorm[(size_t)j] = 0;
    }
  ds.var.set_numeric("means", means);
  ds.var.set_numeric("dispersions", disp);
  ds.var.set_numeric("dispersions_norm", dnorm);
  ds.var.set_bool("highly_variable", hv);
}

// Rank-combine per-batch variability scores the way scanpy's seurat_v3 does.
void select_by_batch_ranks(Dataset& ds, const std::vector<std::vector<double>>& score, int n_top,
                           const std::string& score_col) {
  const size_t nbatch = score.size();
  const int64_t g = ds.n_vars();
  std::vector<std::vector<double>> rank(nbatch, std::vector<double>((size_t)g));
  std::vector<double> nb((size_t)g, 0), mean_score((size_t)g, 0), med((size_t)g, NAN);
  for (size_t b = 0; b < nbatch; ++b) {
    std::vector<int64_t> ord((size_t)g);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(), [&](int64_t x, int64_t y) { return score[b][(size_t)x] > score[b][(size_t)y]; });
    for (int64_t r = 0; r < g; ++r) rank[b][(size_t)ord[(size_t)r]] = (double)r;
    for (int64_t j = 0; j < g; ++j) {
      mean_score[(size_t)j] += score[b][(size_t)j] / (double)nbatch;
      if (rank[b][(size_t)j] < n_top) nb[(size_t)j] += 1;
    }
  }
  for (int64_t j = 0; j < g; ++j) {
    std::vector<double> r;
    for (size_t b = 0; b < nbatch; ++b)
      if (rank[b][(size_t)j] < n_top) r.push_back(rank[b][(size_t)j]);
    if (!r.empty()) med[(size_t)j] = median(r);
  }
  std::vector<int64_t> ord((size_t)g);
  std::iota(ord.begin(), ord.end(), 0);
  std::stable_sort(ord.begin(), ord.end(), [&](int64_t x, int64_t y) {
    double a = med[(size_t)x], b = med[(size_t)y];
    bool an = std::isnan(a), bn = std::isnan(b);
    if (an != bn) return bn;  // NaN last
    if (!an && a != b) return a < b;
    return nb[(size_t)x] > nb[(size_t)y];
  });
  std::vector<bool> hv((size_t)g, false);
  for (int64_t r = 0; r < std::min<int64_t>(n_top, g); ++r) hv[(size_t)ord[(size_t)r]] = true;
  ds.var.set_numeric(score_col, mean_score);
  ds.var.set_numeric("highly_variable_rank", med);
  ds.var.set_numeric("highly_variable_nbatches", nb);
  ds.var.set_bool("highly_variable", hv);
}

std::vector<std::vector<int64_t>> batch_rows(const Dataset& ds, const std::string& key) {
  if (key.empty()) {
    std::vector<int64_t> all((size_t)ds.n_obs());
    std::iota(all.begin(), all.end(), 0);
    return {all};
  }
  std::vector<std::string> lv;
  std::vector<int32_t> codes = ds.obs.codes_of(key, &lv);
  std::vector<std::vector<int64_t>> rows(lv.size());
  for (int64_t i = 0; i < ds.n_obs(); ++i)
    if (codes[(size_t)i] >= 0) rows[(size_t)codes[(size_t)i]].push_back(i);
  return rows;
}

void hvg_seurat_v3(Dataset& ds, const HvgOptions& opt) {
  const CsrMatrix& X = ds.counts();
  const int64_t g = X.ncols;
  if (opt.n_top_genes <= 0) throw Error("seurat_v3 requires n_top_genes > 0");
  auto groups = batch_rows(ds, opt.batch_key);
  std::vector<std::vector<double>> score;
  std::vector<double> all_mean, all_var;
  gene_mean_var(X, [](double v) { return v; }, all_mean, all_var);
  for (auto& rows : groups) {
    const int64_t N = (int64_t)rows.size();
    std::vector<double> mean, var;
    gene_mean_var(X, [](double v) { return v; }, mean, var, &rows);
    std::vector<double> lx, ly;
    std::vector<int64_t> nc;
    for (int64_t j = 0; j < g; ++j)
      if (var[(size_t)j] > 0) {
        nc.push_back(j);
        lx.push_back(std::log10(mean[(size_t)j]));
        ly.push_back(std::log10(var[(size_t)j]));
      }
    std::vector<double> fitted = loess_fit(lx, ly, opt.span);
    std::vector<double> est((size_t)g, 0.0);
    for (size_t t = 0; t < nc.size(); ++t) est[(size_t)nc[t]] = fitted[t];
    std::vector<double> reg_std((size_t)g), clip((size_t)g);
    const double vmax = std::sqrt((double)N);
    for (int64_t j = 0; j < g; ++j) {
      reg_std[(size_t)j] = std::sqrt(std::pow(10.0, est[(size_t)j]));
      clip[(size_t)j] = reg_std[(size_t)j] * vmax + mean[(size_t)j];
    }
    std::vector<double> s1((size_t)g, 0.0), s2((size_t)g, 0.0);
    for (int64_t i : rows)
      for (int64_t p = X.indptr[(size_t)i]; p < X.indptr[(size_t)i + 1]; ++p) {
        int32_t j = X.indices[(size_t)p];
        double v = std::min((double)X.data[(size_t)p], clip[(size_t)j]);
        s1[(size_t)j] += v;
        s2[(size_t)j] += v * v;
      }
    std::vector<double> nv((size_t)g);
    for (int64_t j = 0; j < g; ++j) {
      double m = mean[(size_t)j], rs = reg_std[(size_t)j];
      nv[(size_t)j] = (1.0 / ((double)(N - 1) * rs * rs)) * ((double)N * m * m + s2[(size_t)j] - 2.0 * s1[(size_t)j] * m);
    }
    score.push_back(nv);
  }
  ds.var.set_numeric("means", all_mean);
  ds.var.set_numeric("variances", all_var);
  select_by_batch_ranks(ds, score, opt.n_top_genes, "variances_norm");
}

void hvg_pearson(Dataset& ds, const HvgOptions& opt, Context& ctx) {
  if (opt.n_top_genes <= 0) throw Error("pearson_residuals requires n_top_genes > 0");
  const CsrMatrix& X = ds.counts();
  auto groups = batch_rows(ds, opt.batch_key);
  std::vector<std::vector<double>> score;
  for (auto& rows : groups) {
    CsrMatrix sub = groups.size() == 1 ? CsrMatrix() : X.select_rows(rows);
    const CsrMatrix& M = groups.size() == 1 ? X : sub;
    CsrMatrix gc = M.transpose();
    std::vector<double> ct = M.row_sums(), gt = M.col_sums();
    double total = 0;
    for (double v : ct) total += v;
    double clip = opt.clip > 0 ? opt.clip : std::sqrt((double)M.nrows);
    std::vector<double> rv((size_t)M.ncols, 0.0);
    ctx.dispatch(
        "hvg_pearson_residuals",
        [&] { backend::cuda::pearson_residual_var(gc, ct.data(), gt.data(), total, opt.theta, clip, rv.data()); },
        [&] { backend::cpu::pearson_residual_var(gc, ct.data(), gt.data(), total, opt.theta, clip, rv.data()); });
    std::vector<int64_t> nnz = M.col_nnz();
    for (int64_t j = 0; j < M.ncols; ++j)
      if (nnz[(size_t)j] == 0) rv[(size_t)j] = 0;
    score.push_back(rv);
  }
  std::vector<double> mean, var;
  gene_mean_var(X, [](double v) { return v; }, mean, var);
  ds.var.set_numeric("means", mean);
  ds.var.set_numeric("variances", var);
  select_by_batch_ranks(ds, score, opt.n_top_genes, "residual_variances");
}

}  // namespace

void highly_variable_genes(Dataset& ds, const HvgOptions& opt, Context& ctx) {
  switch (opt.flavor) {
    case HvgFlavor::Seurat:
    case HvgFlavor::CellRanger:
      if (!opt.batch_key.empty()) ctx.warn("batch_key is only used by seurat_v3 and pearson_residuals; ignored");
      ctx.run_cpu("highly_variable_genes", [&] { hvg_dispersion(ds, opt); });
      break;
    case HvgFlavor::SeuratV3: ctx.run_cpu("highly_variable_genes", [&] { hvg_seurat_v3(ds, opt); }); break;
    case HvgFlavor::PearsonResiduals: hvg_pearson(ds, opt, ctx); break;
  }
  ctx.log("highly_variable_genes: " + std::to_string(ds.highly_variable().size()) + " genes selected");
}

// --------------------------------------------------------------------------- scaling

void scale(Dataset& ds, const ScaleOptions& opt, Context& ctx) {
  const CsrMatrix& X = ds.expr();
  std::vector<int64_t> feats;
  if (opt.use_highly_variable) feats = ds.highly_variable();
  if (feats.empty()) {
    feats.resize((size_t)X.ncols);
    std::iota(feats.begin(), feats.end(), 0);
  }
  const int64_t n = X.nrows, g = (int64_t)feats.size();
  std::vector<float> Y = X.to_dense(feats);

  // Design matrix: intercept + standardised numeric covariates + one-hot categorical (drop first).
  std::vector<std::vector<double>> cols;
  for (auto& name : opt.regress_out) {
    const Column& c = ds.obs.get(name);
    if (c.kind == Column::Kind::Numeric || c.kind == Column::Kind::Boolean) {
      std::vector<double> v = c.num;
      double m = 0, s = 0;
      for (double x : v) m += x;
      m /= (double)n;
      for (double x : v) s += (x - m) * (x - m);
      s = std::sqrt(s / std::max<double>(1, (double)n - 1));
      if (s > 0)
        for (double& x : v) x = (x - m) / s;
      cols.push_back(v);
    } else {
      std::vector<std::string> lv;
      std::vector<int32_t> codes = ds.obs.codes_of(name, &lv);
      for (size_t l = 1; l < lv.size(); ++l) {
        std::vector<double> v((size_t)n);
        for (int64_t i = 0; i < n; ++i) v[(size_t)i] = codes[(size_t)i] == (int32_t)l ? 1.0 : 0.0;
        cols.push_back(v);
      }
    }
  }
  int p = cols.empty() ? 0 : (int)cols.size() + 1;
  std::vector<float> design((size_t)n * p);
  for (int64_t i = 0; i < n && p > 0; ++i) {
    design[(size_t)(i * p)] = 1.f;
    for (int c = 1; c < p; ++c) design[(size_t)(i * p + c)] = (float)cols[(size_t)c - 1][(size_t)i];
  }
  backend::ScaleParams sp;
  sp.center = opt.center;
  sp.max_value = opt.max_value;
  sp.clip_lower = opt.clip_lower;
  std::vector<float> mean((size_t)g), sd((size_t)g);
  std::vector<float> Ycopy = Y;  // GPU failure must not leave Y half-modified
  ctx.dispatch(
      "scale",
      [&] {
        Y = Ycopy;
        backend::cuda::regress_scale(Y.data(), n, g, p ? design.data() : nullptr, p, sp, mean.data(), sd.data());
      },
      [&] {
        Y = Ycopy;
        backend::cpu::regress_scale(Y.data(), n, g, p ? design.data() : nullptr, p, sp, mean.data(), sd.data());
      });
  ds.scaled.nrows = n;
  ds.scaled.ncols = g;
  ds.scaled.v = std::move(Y);
  ds.scaled_features = feats;
  std::vector<double> vm((size_t)ds.n_vars(), NAN), vs((size_t)ds.n_vars(), NAN);
  for (int64_t j = 0; j < g; ++j) {
    vm[(size_t)feats[(size_t)j]] = mean[(size_t)j];
    vs[(size_t)feats[(size_t)j]] = sd[(size_t)j];
  }
  ds.var.set_numeric("mean", vm);
  ds.var.set_numeric("std", vs);
}

void normalize_pearson_residuals(Dataset& ds, const PearsonOptions& opt, Context& ctx) {
  const CsrMatrix& X = ds.counts();
  std::vector<int64_t> feats;
  if (opt.use_highly_variable) feats = ds.highly_variable();
  if (feats.empty()) {
    feats.resize((size_t)X.ncols);
    std::iota(feats.begin(), feats.end(), 0);
  }
  CsrMatrix gc = X.transpose();
  std::vector<double> ct = X.row_sums(), gt = X.col_sums();
  double total = 0;
  for (double v : ct) total += v;
  const double clip = opt.clip > 0 ? opt.clip : std::sqrt((double)X.nrows);
  std::vector<float> R((size_t)(X.nrows * (int64_t)feats.size()));
  ctx.dispatch(
      "normalize_pearson_residuals",
      [&] { backend::cuda::pearson_residuals(gc, feats, ct.data(), gt.data(), total, opt.theta, clip, R.data()); },
      [&] { backend::cpu::pearson_residuals(gc, feats, ct.data(), gt.data(), total, opt.theta, clip, R.data()); });
  ds.scaled.nrows = X.nrows;
  ds.scaled.ncols = (int64_t)feats.size();
  ds.scaled.v = std::move(R);
  ds.scaled_features = feats;
}

}  // namespace singular
