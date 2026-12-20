#include "singular/markers.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <unordered_set>

namespace singular {

namespace {

// Regularised incomplete beta I_x(a, b) (Numerical Recipes betacf).
double betacf(double a, double b, double x) {
  const int MAXIT = 300;
  const double EPS = 1e-15, FPMIN = 1e-300;
  double qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
  if (std::fabs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  double h = d;
  for (int m = 1; m <= MAXIT; ++m) {
    int m2 = 2 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (std::fabs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (std::fabs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (std::fabs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < EPS) break;
  }
  return h;
}

double betai(double a, double b, double x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log(1 - x));
  if (x < (a + 1) / (a + b + 2)) return bt * betacf(a, b, x) / a;
  return 1 - bt * betacf(b, a, 1 - x) / b;
}

double t_two_sided_p(double t, double df) {
  if (!std::isfinite(t)) return std::isnan(t) ? NAN : 0.0;
  if (!(df > 0)) return NAN;
  return betai(0.5 * df, 0.5, df / (df + t * t));
}

double norm_two_sided_p(double z) { return std::isnan(z) ? NAN : std::erfc(std::fabs(z) / std::sqrt(2.0)); }

std::vector<double> bh_adjust(const std::vector<double>& p) {
  const size_t m = p.size();
  std::vector<size_t> ord(m);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
    double x = std::isnan(p[a]) ? 2 : p[a], y = std::isnan(p[b]) ? 2 : p[b];
    return x < y;
  });
  std::vector<double> adj(m, NAN);
  double run = 1.0;
  for (size_t r = m; r-- > 0;) {
    size_t i = ord[r];
    if (std::isnan(p[i])) continue;
    run = std::min(run, p[i] * (double)m / (double)(r + 1));
    adj[i] = std::min(1.0, run);
  }
  return adj;
}

}  // namespace

DeMethod parse_de_method(const std::string& s) {
  if (s == "wilcoxon" || s == "wilcox") return DeMethod::Wilcoxon;
  if (s == "t-test" || s == "t_test" || s == "ttest") return DeMethod::TTest;
  if (s == "t-test_overestim_var") return DeMethod::TTestOverestimVar;
  throw Error("unknown DE method '" + s + "' (wilcoxon, t-test, t-test_overestim_var)");
}

std::vector<MarkerRow> rank_genes_groups(const Dataset& ds, const MarkerOptions& opt, Context& ctx) {
  std::vector<MarkerRow> out;
  ctx.run_cpu("rank_genes_groups", [&] {
    const CsrMatrix& X = ds.expr();
    const int64_t G = X.ncols;
    std::vector<std::string> levels;
    std::vector<int32_t> grp = ds.obs.codes_of(opt.groupby, &levels);
    const int K = (int)levels.size();
    std::vector<int64_t> ng((size_t)K, 0);
    for (int32_t g : grp)
      if (g >= 0) ng[(size_t)g]++;
    CsrMatrix C = X.transpose();  // genes x cells

    // Per gene x group statistics.
    std::vector<double> s1((size_t)G * K, 0), s2((size_t)G * K, 0), se((size_t)G * K, 0), nzc((size_t)G * K, 0),
        rsum((size_t)G * K, 0), tie((size_t)G, 1.0);
    const bool wil = opt.method == DeMethod::Wilcoxon;
#pragma omp parallel
    {
      std::vector<std::pair<float, int32_t>> vals;
#pragma omp for schedule(dynamic, 32)
      for (int64_t g = 0; g < G; ++g) {
        double* S1 = s1.data() + g * K;
        double* S2 = s2.data() + g * K;
        double* SE = se.data() + g * K;
        double* NZ = nzc.data() + g * K;
        vals.clear();
        for (int64_t p = C.indptr[(size_t)g]; p < C.indptr[(size_t)g + 1]; ++p) {
          int32_t c = C.indices[(size_t)p];
          int32_t k = grp[(size_t)c];
          if (k < 0) continue;
          double v = C.data[(size_t)p];
          S1[k] += v;
          S2[k] += v * v;
          SE[k] += std::expm1(v);
          if (v != 0) NZ[k] += 1;
          if (wil && v != 0) vals.emplace_back((float)v, c);
        }
        if (!wil) continue;
        // Ranks over all labelled cells; zeros form one tie block.
        int64_t nlab = 0;
        for (int k = 0; k < K; ++k) nlab += ng[(size_t)k];
        const int64_t nz = (int64_t)vals.size(), n0 = nlab - nz;
        std::sort(vals.begin(), vals.end());
        int64_t nneg = 0;
        while (nneg < nz && vals[(size_t)nneg].first < 0) ++nneg;
        double T = 0;
        double* RS = rsum.data() + g * K;
        auto assign = [&](int64_t b, int64_t e, int64_t rank0) {  // vals[b, e) start at rank rank0 (1-based)
          int64_t i = b;
          while (i < e) {
            int64_t j = i;
            while (j + 1 < e && vals[(size_t)j + 1].first == vals[(size_t)i].first) ++j;
            double t = (double)(j - i + 1);
            double r = (double)(rank0 + (i - b)) + 0.5 * (t - 1);
            for (int64_t q = i; q <= j; ++q) RS[grp[(size_t)vals[(size_t)q].second]] += r;
            T += t * t * t - t;
            i = j + 1;
          }
        };
        assign(0, nneg, 1);
        const double zero_rank = (double)nneg + 0.5 * ((double)n0 + 1);
        T += (double)n0 * n0 * n0 - (double)n0;
        assign(nneg, nz, nneg + n0 + 1);
        for (int k = 0; k < K; ++k) RS[k] += ((double)ng[(size_t)k] - NZ[k]) * zero_rank;
        const double N = (double)nlab;
        tie[(size_t)g] = N > 1 ? 1.0 - T / (N * N * N - N) : 1.0;
      }
    }

    int64_t ntot = 0;
    for (auto v : ng) ntot += v;
    for (int k = 0; k < K; ++k) {
      const double n1 = (double)ng[(size_t)k], n2 = (double)(ntot - ng[(size_t)k]);
      if (n1 < 1 || n2 < 1) continue;
      std::vector<MarkerRow> rows((size_t)G);
      std::vector<double> pv((size_t)G);
      for (int64_t g = 0; g < G; ++g) {
        double t1 = 0, t2 = 0, te = 0, tn = 0;
        for (int q = 0; q < K; ++q) {
          t1 += s1[(size_t)(g * K + q)];
          t2 += s2[(size_t)(g * K + q)];
          te += se[(size_t)(g * K + q)];
          tn += nzc[(size_t)(g * K + q)];
        }
        const double a1 = s1[(size_t)(g * K + k)], a2 = s2[(size_t)(g * K + k)];
        const double m1 = a1 / n1, m2 = (t1 - a1) / n2;
        const double v1 = n1 > 1 ? std::max(0.0, (a2 - n1 * m1 * m1) / (n1 - 1)) : 0.0;
        const double v2 = n2 > 1 ? std::max(0.0, ((t2 - a2) - n2 * m2 * m2) / (n2 - 1)) : 0.0;
        MarkerRow& r = rows[(size_t)g];
        r.group = levels[(size_t)k];
        r.gene = ds.var.index[(size_t)g];
        r.mean1 = m1;
        r.mean2 = m2;
        r.pct1 = nzc[(size_t)(g * K + k)] / n1;
        r.pct2 = (tn - nzc[(size_t)(g * K + k)]) / n2;
        r.logfoldchange = std::log2((std::expm1(m1) + 1e-9) / (std::expm1(m2) + 1e-9));
        const double e1 = se[(size_t)(g * K + k)] / n1, e2 = (te - se[(size_t)(g * K + k)]) / n2;
        r.avg_log2fc = std::log2(e1 + 1.0) - std::log2(e2 + 1.0);
        if (wil) {
          const double R1 = rsum[(size_t)(g * K + k)];
          double sd = std::sqrt(n1 * n2 * (n1 + n2 + 1) / 12.0);
          if (opt.tie_correct) sd *= std::sqrt(tie[(size_t)g]);
          r.score = sd > 0 ? (R1 - n1 * (n1 + n2 + 1) / 2.0) / sd : 0.0;
          r.pval = sd > 0 ? norm_two_sided_p(r.score) : 1.0;
        } else {
          const double vv2 = opt.method == DeMethod::TTestOverestimVar ? v2 / n1 : v2 / n2;
          const double vv1 = v1 / n1;
          const double den = std::sqrt(vv1 + vv2);
          r.score = den > 0 ? (m1 - m2) / den : 0.0;
          double df = (vv1 + vv2) * (vv1 + vv2) /
                      ((n1 > 1 ? vv1 * vv1 / (n1 - 1) : 0) + (n2 > 1 ? vv2 * vv2 / (n2 - 1) : 0));
          r.pval = den > 0 ? t_two_sided_p(r.score, df) : 1.0;
        }
        pv[(size_t)g] = r.pval;
        r.pval_adj_bonferroni = std::min(1.0, r.pval * (double)G);
      }
      std::vector<double> adj = bh_adjust(pv);
      for (int64_t g = 0; g < G; ++g) rows[(size_t)g].pval_adj_bh = adj[(size_t)g];
      std::stable_sort(rows.begin(), rows.end(), [](const MarkerRow& a, const MarkerRow& b) {
        double x = std::isnan(a.score) ? -1e300 : a.score, y = std::isnan(b.score) ? -1e300 : b.score;
        return x > y;
      });
      int kept = 0;
      for (auto& r : rows) {
        if (opt.only_pos && !(r.avg_log2fc > 0)) continue;
        if (std::max(r.pct1, r.pct2) < opt.min_pct) continue;
        if (std::fabs(r.avg_log2fc) < opt.logfc_threshold) continue;
        out.push_back(r);
        if (opt.n_genes > 0 && ++kept >= opt.n_genes) break;
      }
    }
  });
  return out;
}

void write_markers_csv(const std::vector<MarkerRow>& rows, const std::string& path) {
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f.precision(8);
  f << "group,gene,score,logfoldchange,avg_log2FC,pval,pval_adj_bh,p_val_adj_bonferroni,pct.1,pct.2,mean_1,mean_2\n";
  for (auto& r : rows)
    f << r.group << ',' << r.gene << ',' << r.score << ',' << r.logfoldchange << ',' << r.avg_log2fc << ',' << r.pval
      << ',' << r.pval_adj_bh << ',' << r.pval_adj_bonferroni << ',' << r.pct1 << ',' << r.pct2 << ',' << r.mean1
      << ',' << r.mean2 << '\n';
}

// ------------------------------------------------------------------------- scores

std::vector<double> score_genes(const Dataset& ds, const std::vector<std::string>& genes, int ctrl_size, int n_bins,
                                uint64_t seed, int* n_used) {
  const CsrMatrix& X = ds.expr();
  const int64_t n = X.nrows, G = X.ncols;
  std::vector<int64_t> glist;
  for (auto& g : genes) {
    int64_t j = ds.find_var(g);
    if (j >= 0) glist.push_back(j);
  }
  std::sort(glist.begin(), glist.end());
  glist.erase(std::unique(glist.begin(), glist.end()), glist.end());
  if (n_used) *n_used = (int)glist.size();
  std::vector<double> score((size_t)n, 0.0);
  if (glist.empty()) return score;
  std::vector<double> avg = X.col_sums();
  for (auto& a : avg) a /= (double)n;
  // rank(method='min') // n_items
  std::vector<int64_t> ord((size_t)G);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int64_t a, int64_t b) { return avg[(size_t)a] < avg[(size_t)b]; });
  std::vector<int64_t> rmin((size_t)G);
  for (int64_t r = 0; r < G; ++r) {
    int64_t s = r;
    while (s > 0 && avg[(size_t)ord[(size_t)s - 1]] == avg[(size_t)ord[(size_t)r]]) --s;
    rmin[(size_t)ord[(size_t)r]] = s + 1;
  }
  int64_t n_items = std::max<int64_t>(1, (int64_t)std::llround((double)G / (double)(n_bins - 1)));
  std::vector<int64_t> cut((size_t)G);
  for (int64_t j = 0; j < G; ++j) cut[(size_t)j] = rmin[(size_t)j] / n_items;
  std::set<int64_t> cuts;
  for (int64_t j : glist) cuts.insert(cut[(size_t)j]);
  std::unordered_set<int64_t> in_list(glist.begin(), glist.end()), ctrl;
  std::mt19937_64 rng(seed ^ 0x5c0e5ull);
  for (int64_t c : cuts) {
    std::vector<int64_t> pool;
    for (int64_t j = 0; j < G; ++j)
      if (cut[(size_t)j] == c) pool.push_back(j);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (int64_t t = 0; t < std::min<int64_t>(ctrl_size, (int64_t)pool.size()); ++t) ctrl.insert(pool[(size_t)t]);
  }
  for (int64_t j : glist) ctrl.erase(j);
  std::vector<char> isl((size_t)G, 0), isc((size_t)G, 0);
  for (int64_t j : glist) isl[(size_t)j] = 1;
  for (int64_t j : ctrl) isc[(size_t)j] = 1;
  const double nl = (double)glist.size(), nc = (double)std::max<size_t>(1, ctrl.size());
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < n; ++i) {
    double a = 0, b = 0;
    for (int64_t p = X.indptr[(size_t)i]; p < X.indptr[(size_t)i + 1]; ++p) {
      int32_t j = X.indices[(size_t)p];
      if (isl[(size_t)j]) a += X.data[(size_t)p];
      if (isc[(size_t)j]) b += X.data[(size_t)p];
    }
    score[(size_t)i] = a / nl - (ctrl.empty() ? 0.0 : b / nc);
  }
  return score;
}

const std::vector<std::string>& default_s_genes() {
  static const std::vector<std::string> v{
      "MCM5", "PCNA", "TYMS", "FEN1", "MCM7", "MCM4", "RRM1", "UNG", "GINS2", "MCM6", "CDCA7",
      "DTL", "PRIM1", "UHRF1", "CENPU", "HELLS", "RFC2", "POLR1B", "NASP", "RAD51AP1", "GMNN", "WDR76",
      "SLBP", "CCNE2", "UBR7", "POLD3", "MSH2", "ATAD2", "RAD51", "RRM2", "CDC45", "CDC6", "EXO1",
      "TIPIN", "DSCC1", "BLM", "CASP8AP2", "USP1", "CLSPN", "POLA1", "CHAF1B", "MRPL36", "E2F8"};
  return v;
}

const std::vector<std::string>& default_g2m_genes() {
  static const std::vector<std::string> v{
      "HMGB2", "CDK1", "NUSAP1", "UBE2C", "BIRC5", "TPX2", "TOP2A", "NDC80", "CKS2", "NUF2", "CKS1B",
      "MKI67", "TMPO", "CENPF", "TACC3", "PIMREG", "SMC4", "CCNB2", "CKAP2L", "CKAP2", "AURKB", "BUB1",
      "KIF11", "ANP32E", "TUBB4B", "GTSE1", "KIF20B", "HJURP", "CDCA3", "JPT1", "CDC20", "TTK", "CDC25C",
      "KIF2C", "RANGAP1", "NCAPD2", "DLGAP5", "CDCA2", "CDCA8", "ECT2", "KIF23", "HMMR", "AURKA", "PSRC1",
      "ANLN", "LBR", "CKAP5", "CENPE", "CTCF", "NEK2", "G2E3", "GAS2L3", "CBX5", "CENPA"};
  return v;
}

void score_genes_cell_cycle(Dataset& ds, std::vector<std::string> s_genes, std::vector<std::string> g2m_genes,
                            uint64_t seed) {
  if (s_genes.empty()) s_genes = default_s_genes();
  if (g2m_genes.empty()) g2m_genes = default_g2m_genes();
  int ctrl = (int)std::min(s_genes.size(), g2m_genes.size());
  std::vector<double> s = score_genes(ds, s_genes, ctrl, 25, seed);
  std::vector<double> g2m = score_genes(ds, g2m_genes, ctrl, 25, seed + 1);
  std::vector<std::string> phase((size_t)ds.n_obs());
  for (size_t i = 0; i < phase.size(); ++i) {
    phase[i] = g2m[i] > s[i] ? "G2M" : "S";
    if (s[i] < 0 && g2m[i] < 0) phase[i] = "G1";
  }
  ds.obs.set_numeric("S_score", s);
  ds.obs.set_numeric("G2M_score", g2m);
  ds.obs.set_categorical("phase", [&] {
    std::vector<int32_t> c(phase.size());
    for (size_t i = 0; i < phase.size(); ++i) c[i] = phase[i] == "G1" ? 0 : (phase[i] == "G2M" ? 1 : 2);
    return c;
  }(), {"G1", "G2M", "S"});
}

}  // namespace singular
