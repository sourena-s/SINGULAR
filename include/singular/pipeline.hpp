#pragma once
// End-to-end workflows with Scanpy-like and Seurat-like defaults.
#include <string>
#include <vector>

#include "singular/cluster.hpp"
#include "singular/context.hpp"
#include "singular/dataset.hpp"
#include "singular/embedding.hpp"
#include "singular/markers.hpp"
#include "singular/preprocessing.hpp"

namespace singular {

struct PipelineConfig {
  std::string preset = "scanpy";  // scanpy | seurat
  // QC
  int64_t min_genes = 200, max_genes = -1, min_cells = 3;
  double min_counts = 0, max_counts = -1, max_pct_mt = -1;
  // Normalisation: "log" (normalize_total + log1p) or "pearson" (analytic Pearson residuals)
  std::string normalization = "log";
  double target_sum = 1e4;
  // Features
  std::string hvg_flavor;  // "" = preset default (scanpy: seurat, seurat: seurat_v3, pearson: pearson_residuals)
  int n_top_genes = 2000;
  std::vector<std::string> regress_out;
  float scale_max = 10.f;
  // Reduction / integration
  int n_pcs = 50;
  std::string batch_key;      // used for HVG (seurat_v3/pearson) and Harmony
  bool harmony = false;
  // Graph / clustering
  int n_neighbors = -1;       // -1 = preset default (15 / 20)
  int neighbor_pcs = -1;      // -1 = preset default (all / 30)
  std::string metric = "euclidean";
  std::string cluster_algorithm;  // "" = preset default (leiden / louvain)
  double resolution = -1;         // -1 = preset default (1.0 / 0.8)
  // UMAP
  float min_dist = -1;            // -1 = preset default (0.5 / 0.3)
  int umap_epochs = 0;
  // Markers
  bool markers = true;
  std::string de_method = "wilcoxon";
  int n_marker_genes = 100;
  // Extras
  bool cell_cycle = false;
};

// Fills preset-dependent defaults (fields left at -1 / "").
PipelineConfig resolve_preset(PipelineConfig cfg);

// Runs QC -> normalisation -> HVG -> scaling -> PCA -> (Harmony) -> neighbours ->
// clustering -> UMAP -> markers. Returns the marker table.
std::vector<MarkerRow> run_pipeline(Dataset& ds, const PipelineConfig& cfg, Context& ctx);

// Concatenate samples (inner join on gene names). obs["sample"] holds the sample name;
// barcodes become "<sample>_<barcode>".
Dataset concatenate(std::vector<Dataset>& parts, const std::vector<std::string>& names);

struct SimulationOptions {
  int64_t n_cells = 5000;
  int64_t n_genes = 2000;
  int n_clusters = 8;
  int n_batches = 1;
  double de_fraction = 0.05;
  double batch_strength = 0.3;
  double dispersion = 0.1;
  double mean_library = 3000;
  uint64_t seed = 0;
};
// Negative-binomial counts with known clusters (obs["true_cluster"]) and batches (obs["batch"]).
Dataset simulate_counts(const SimulationOptions& opt);

}  // namespace singular
