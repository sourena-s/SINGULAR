#include "singular/pipeline.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <unordered_map>

namespace singular {

PipelineConfig resolve_preset(PipelineConfig c) {
  const bool seurat = c.preset == "seurat";
  if (c.preset != "scanpy" && c.preset != "seurat") throw Error("preset must be 'scanpy' or 'seurat'");
  if (c.hvg_flavor.empty())
    c.hvg_flavor = c.normalization == "pearson" ? "pearson_residuals" : (seurat ? "seurat_v3" : "seurat");
  if (c.n_neighbors < 0) c.n_neighbors = seurat ? 20 : 15;
  if (c.neighbor_pcs < 0) c.neighbor_pcs = seurat ? 30 : 0;
  if (c.cluster_algorithm.empty()) c.cluster_algorithm = seurat ? "louvain" : "leiden";
  if (c.resolution < 0) c.resolution = seurat ? 0.8 : 1.0;
  if (c.min_dist < 0) c.min_dist = seurat ? 0.3f : 0.5f;
  return c;
}

std::vector<MarkerRow> run_pipeline(Dataset& ds, const PipelineConfig& cfg0, Context& ctx) {
  const PipelineConfig cfg = resolve_preset(cfg0);
  const bool seurat = cfg.preset == "seurat";
  ctx.log("preset=" + cfg.preset + " device=" + device_name(ctx.device) +
          (ctx.use_gpu() ? " (GPU: " + gpu_info().name + ")" : " (CPU)"));
  ctx.log(ds.summary());

  // QC
  calculate_qc_metrics(ds);
  CellFilter cf;
  cf.min_genes = cfg.min_genes;
  cf.max_genes = cfg.max_genes;
  cf.min_counts = cfg.min_counts;
  cf.max_counts = cfg.max_counts;
  cf.max_pct_mt = cfg.max_pct_mt;
  filter_cells(ds, cf, ctx);
  filter_genes(ds, cfg.min_cells, ctx);
  calculate_qc_metrics(ds);

  // Normalisation (log data is always computed: markers and scores use it)
  NormalizeOptions no;
  no.target_sum = cfg.target_sum;
  normalize(ds, no, ctx);

  HvgOptions ho;
  ho.flavor = parse_hvg_flavor(cfg.hvg_flavor);
  ho.n_top_genes = cfg.n_top_genes;
  if (ho.flavor == HvgFlavor::SeuratV3 || ho.flavor == HvgFlavor::PearsonResiduals) ho.batch_key = cfg.batch_key;
  highly_variable_genes(ds, ho, ctx);

  if (cfg.cell_cycle) {
    score_genes_cell_cycle(ds, {}, {}, ctx.seed);
    ctx.log("cell cycle scored (obs: S_score, G2M_score, phase)");
  }

  if (cfg.normalization == "pearson") {
    normalize_pearson_residuals(ds, PearsonOptions{}, ctx);
  } else {
    ScaleOptions so;
    so.regress_out = cfg.regress_out;
    so.max_value = cfg.scale_max;
    scale(ds, so, ctx);
  }

  PcaOptions po;
  po.n_comps = cfg.n_pcs;
  pca(ds, po, ctx);

  std::string basis = "X_pca";
  if (cfg.harmony) {
    if (cfg.batch_key.empty()) throw Error("--harmony needs --batch-key");
    HarmonyOptions hopt;
    hopt.batch_keys = {cfg.batch_key};
    harmony(ds, hopt, ctx);
    basis = "X_pca_harmony";
  }

  NeighborOptions nopt;
  nopt.n_neighbors = cfg.n_neighbors;
  nopt.n_pcs = cfg.neighbor_pcs;
  nopt.basis = basis;
  nopt.metric = cfg.metric;
  nopt.compute_snn = seurat;
  neighbors(ds, nopt, ctx);

  ClusterOptions copt;
  copt.algorithm = cfg.cluster_algorithm;
  copt.resolution = cfg.resolution;
  copt.graph = seurat ? "snn" : "connectivities";
  copt.n_starts = seurat ? 10 : 1;
  copt.key_added = seurat ? "seurat_clusters" : cfg.cluster_algorithm;
  cluster(ds, copt, ctx);

  UmapOptions uopt;
  uopt.min_dist = cfg.min_dist;
  uopt.n_epochs = cfg.umap_epochs;
  if (seurat) {
    // RunUMAP builds its own 30-neighbour cosine graph on the reduction.
    DenseMatrix X = cfg.neighbor_pcs > 0 ? ds.obsm.at(basis).first_cols(cfg.neighbor_pcs) : ds.obsm.at(basis);
    KnnResult kn = knn(X, 30, "cosine", KnnMethod::Auto, ctx);
    ds.obsp["umap_graph"] = umap_connectivities(kn);
    uopt.graph = "umap_graph";
  }
  umap(ds, uopt, ctx);

  std::vector<MarkerRow> markers;
  if (cfg.markers) {
    MarkerOptions mo;
    mo.groupby = copt.key_added;
    mo.method = parse_de_method(cfg.de_method);
    mo.n_genes = cfg.n_marker_genes;
    if (seurat) {
      mo.tie_correct = true;
      mo.min_pct = 0.01;
      mo.logfc_threshold = 0.1;
    }
    markers = rank_genes_groups(ds, mo, ctx);
    ctx.log("markers: " + std::to_string(markers.size()) + " rows");
  }
  return markers;
}

Dataset concatenate(std::vector<Dataset>& parts, const std::vector<std::string>& names) {
  if (parts.empty()) throw Error("concatenate: nothing to concatenate");
  if (parts.size() == 1) {
    Dataset d = std::move(parts[0]);
    std::vector<int32_t> codes((size_t)d.n_obs(), 0);
    d.obs.set_categorical("sample", codes, {names.empty() ? std::string("sample") : names[0]});
    return d;
  }
  // Genes present in every sample, in the order of the first.
  std::unordered_map<std::string, int> count;
  for (auto& p : parts)
    for (auto& g : p.var.index) count[g]++;
  std::vector<std::string> genes;
  for (auto& g : parts[0].var.index)
    if (count[g] == (int)parts.size()) genes.push_back(g);
  if (genes.empty()) throw Error("concatenate: samples share no gene names");
  Dataset out;
  out.var.index = genes;
  std::vector<std::string> ids;
  if (parts[0].var.has("gene_ids")) {
    std::unordered_map<std::string, size_t> pos;
    for (size_t j = 0; j < parts[0].var.index.size(); ++j) pos[parts[0].var.index[j]] = j;
    for (auto& g : genes) ids.push_back(parts[0].var.get("gene_ids").as_string(pos[g]));
    out.var.set_strings("gene_ids", ids);
  }
  CsrMatrix M(0, (int64_t)genes.size());
  M.indptr = {0};
  std::vector<int32_t> sample;
  for (size_t s = 0; s < parts.size(); ++s) {
    std::unordered_map<std::string, int64_t> pos;
    for (size_t j = 0; j < parts[s].var.index.size(); ++j) pos[parts[s].var.index[j]] = (int64_t)j;
    std::vector<int64_t> cols;
    for (auto& g : genes) cols.push_back(pos[g]);
    CsrMatrix sub = parts[s].counts().select_cols(cols);
    for (int64_t i = 0; i < sub.nrows; ++i) {
      for (int64_t p = sub.indptr[(size_t)i]; p < sub.indptr[(size_t)i + 1]; ++p) {
        M.indices.push_back(sub.indices[(size_t)p]);
        M.data.push_back(sub.data[(size_t)p]);
      }
      M.indptr.push_back((int64_t)M.indices.size());
      out.obs.index.push_back(names[s] + "_" + parts[s].obs.index[(size_t)i]);
      sample.push_back((int32_t)s);
    }
    M.nrows += sub.nrows;
    parts[s] = Dataset();  // free memory early
  }
  out.layers["counts"] = std::move(M);
  out.obs.set_categorical("sample", sample, names);
  return out;
}

Dataset simulate_counts(const SimulationOptions& o) {
  std::mt19937_64 rng(o.seed ^ 0x51a1a7e5ull);
  std::lognormal_distribution<double> base(0.0, 1.2);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);
  const int64_t G = o.n_genes, N = o.n_cells;
  std::vector<double> mu((size_t)G);
  double s = 0;
  for (auto& m : mu) {
    m = base(rng);
    s += m;
  }
  for (auto& m : mu) m /= s;
  // Mitochondrial genes: first 13, moderately expressed.
  const int64_t n_mt = std::min<int64_t>(13, G / 10);
  for (int64_t j = 0; j < n_mt; ++j) mu[(size_t)j] = 0.004;
  s = 0;
  for (auto m : mu) s += m;
  for (auto& m : mu) m /= s;
  std::vector<std::vector<double>> fold((size_t)o.n_clusters, std::vector<double>((size_t)G, 1.0));
  for (int c = 0; c < o.n_clusters; ++c)
    for (int64_t j = n_mt; j < G; ++j)
      if (U(rng) < o.de_fraction) fold[(size_t)c][(size_t)j] = std::exp(std::fabs(0.8 + 0.6 * nd(rng)));
  std::vector<std::vector<double>> bfac((size_t)o.n_batches, std::vector<double>((size_t)G, 1.0));
  for (int b = 1; b < o.n_batches; ++b)
    for (int64_t j = 0; j < G; ++j) bfac[(size_t)b][(size_t)j] = std::exp(o.batch_strength * nd(rng));
  Dataset ds;
  CsrMatrix X(N, G);
  std::vector<int32_t> truth((size_t)N), batch((size_t)N);
  std::lognormal_distribution<double> lib(std::log(o.mean_library), 0.4);
  for (int64_t i = 0; i < N; ++i) {
    int c = (int)(U(rng) * o.n_clusters);
    int b = (int)(U(rng) * o.n_batches);
    truth[(size_t)i] = c;
    batch[(size_t)i] = b;
    double L = lib(rng);
    for (int64_t j = 0; j < G; ++j) {
      double m = L * mu[(size_t)j] * fold[(size_t)c][(size_t)j] * bfac[(size_t)b][(size_t)j];
      std::gamma_distribution<double> gam(1.0 / o.dispersion, m * o.dispersion);
      double lam = gam(rng);
      std::poisson_distribution<int64_t> po(lam > 0 ? lam : 1e-12);
      int64_t x = po(rng);
      if (x > 0) {
        X.indices.push_back((int32_t)j);
        X.data.push_back((float)x);
      }
    }
    X.indptr[(size_t)i + 1] = (int64_t)X.indices.size();
    ds.obs.index.push_back("CELL" + std::to_string(i) + "-1");
  }
  for (int64_t j = 0; j < G; ++j)
    ds.var.index.push_back(j < n_mt ? "MT-G" + std::to_string(j) : "GENE" + std::to_string(j));
  std::vector<std::string> ids;
  for (int64_t j = 0; j < G; ++j) ids.push_back("ENSG" + std::to_string(100000 + j));
  ds.var.set_strings("gene_ids", ids);
  ds.layers["counts"] = std::move(X);
  ds.obs.set_labels("true_cluster", truth);
  std::vector<std::string> bl;
  for (int b = 0; b < o.n_batches; ++b) bl.push_back("batch" + std::to_string(b));
  ds.obs.set_categorical("batch", batch, bl);
  return ds;
}

}  // namespace singular
