#pragma once
// QC, filtering, normalisation, highly variable genes and scaling.
//
//  Scanpy                                  Seurat                          SINGULAR
//  sc.pp.calculate_qc_metrics              PercentageFeatureSet            calculate_qc_metrics
//  sc.pp.filter_cells / filter_genes       subset(), min.cells/min.features filter_cells / filter_genes
//  sc.pp.normalize_total + log1p           NormalizeData(LogNormalize)     normalize
//  sc.pp.highly_variable_genes             FindVariableFeatures            highly_variable_genes
//  sc.pp.regress_out + sc.pp.scale         ScaleData(vars.to.regress)      scale            [GPU]
//  sc.experimental.pp.normalize_pearson_residuals  (SCTransform-like)      normalize_pearson_residuals [GPU]
#include <limits>
#include <string>
#include <vector>

#include "singular/context.hpp"
#include "singular/dataset.hpp"

namespace singular {

struct QcOptions {
  std::vector<std::string> mito_prefixes{"MT-", "mt-"};
  std::vector<std::string> ribo_prefixes{"RPS", "RPL", "Rps", "Rpl"};
};
// obs: n_genes_by_counts, total_counts, total_counts_mt, pct_counts_mt, pct_counts_ribo
// var: mt, ribo, n_cells_by_counts, total_counts, mean_counts, pct_dropout_by_counts
void calculate_qc_metrics(Dataset& ds, const QcOptions& opt = {});

struct CellFilter {
  int64_t min_genes = 0, max_genes = -1;  // -1 = no limit
  double min_counts = 0, max_counts = -1;
  double max_pct_mt = -1;
};
// Returns the indices (into the input) of the kept cells.
std::vector<int64_t> filter_cells(Dataset& ds, const CellFilter& f, Context& ctx);
std::vector<int64_t> filter_genes(Dataset& ds, int64_t min_cells, Context& ctx);

struct NormalizeOptions {
  double target_sum = 1e4;  // <= 0: median of per-cell totals (scanpy default)
  bool log1p = true;
};
// layers["data"] = log1p(counts / total * target_sum)
void normalize(Dataset& ds, const NormalizeOptions& opt, Context& ctx);

enum class HvgFlavor { Seurat, CellRanger, SeuratV3, PearsonResiduals };
HvgFlavor parse_hvg_flavor(const std::string& s);

struct HvgOptions {
  HvgFlavor flavor = HvgFlavor::Seurat;
  int n_top_genes = 2000;  // 0: use the mean/dispersion cut-offs (seurat, cell_ranger)
  double min_mean = 0.0125, max_mean = 3.0;
  double min_disp = 0.5, max_disp = std::numeric_limits<double>::infinity();
  int n_bins = 20;
  double span = 0.3;      // loess span (seurat_v3)
  double theta = 100.0;   // overdispersion (pearson_residuals)
  double clip = -1;       // residual clip, <0 = sqrt(n_cells)
  std::string batch_key;  // seurat_v3 / pearson_residuals only
};
// Adds var columns (means, variances/dispersions, ..., highly_variable).
void highly_variable_genes(Dataset& ds, const HvgOptions& opt, Context& ctx);

struct ScaleOptions {
  std::vector<std::string> regress_out;  // obs columns (numeric or categorical)
  float max_value = 10.f;                // <= 0: no clipping
  bool clip_lower = false;
  bool center = true;
  bool use_highly_variable = true;
};
// Fills ds.scaled / ds.scaled_features from layers["data"].
void scale(Dataset& ds, const ScaleOptions& opt, Context& ctx);

struct PearsonOptions {
  double theta = 100.0;
  double clip = -1;  // <0 = sqrt(n_cells)
  bool use_highly_variable = true;
};
// Analytic Pearson residuals of counts into ds.scaled (dense, HVGs).
void normalize_pearson_residuals(Dataset& ds, const PearsonOptions& opt, Context& ctx);

// Locally weighted quadratic regression (R's loess with family="gaussian",
// degree=2, surface="direct"). Exposed for testing.
std::vector<double> loess_fit(const std::vector<double>& x, const std::vector<double>& y, double span);

}  // namespace singular
