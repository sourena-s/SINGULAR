#pragma once
// Differential expression and gene scores.
//
//  Scanpy                         Seurat                    SINGULAR
//  sc.tl.rank_genes_groups        FindAllMarkers            rank_genes_groups
//  sc.tl.score_genes              AddModuleScore            score_genes
//  sc.tl.score_genes_cell_cycle   CellCycleScoring          score_genes_cell_cycle
#include <string>
#include <vector>

#include "singular/context.hpp"
#include "singular/dataset.hpp"

namespace singular {

enum class DeMethod { Wilcoxon, TTest, TTestOverestimVar };
DeMethod parse_de_method(const std::string& s);

struct MarkerOptions {
  std::string groupby = "leiden";
  DeMethod method = DeMethod::Wilcoxon;
  bool tie_correct = false;     // scanpy default False; Seurat/presto use True
  bool only_pos = false;        // keep avg_log2FC > 0
  double min_pct = 0.0;         // keep genes with max(pct1, pct2) >= min_pct
  double logfc_threshold = 0.0; // keep |avg_log2FC| >= threshold
  int n_genes = 0;              // per group, 0 = all
};

struct MarkerRow {
  std::string group, gene;
  double score = 0;            // z (wilcoxon) or t
  double logfoldchange = 0;    // scanpy: log2((expm1(mean1)+1e-9)/(expm1(mean2)+1e-9))
  double avg_log2fc = 0;       // Seurat: log2(mean(expm1(x1))+1) - log2(mean(expm1(x2))+1)
  double pval = 1, pval_adj_bh = 1, pval_adj_bonferroni = 1;
  double pct1 = 0, pct2 = 0;
  double mean1 = 0, mean2 = 0; // of the log-normalised values
};

// One group vs. the rest, for every group of `groupby`. Rows sorted by score within group.
std::vector<MarkerRow> rank_genes_groups(const Dataset& ds, const MarkerOptions& opt, Context& ctx);
void write_markers_csv(const std::vector<MarkerRow>& rows, const std::string& path);

// Average expression of `genes` minus that of expression-matched control genes (scanpy algorithm).
std::vector<double> score_genes(const Dataset& ds, const std::vector<std::string>& genes, int ctrl_size = 50,
                                int n_bins = 25, uint64_t seed = 0, int* n_used = nullptr);
// obs: S_score, G2M_score, phase. Empty lists = Seurat's cc.genes.updated.2019 (human).
void score_genes_cell_cycle(Dataset& ds, std::vector<std::string> s_genes = {},
                            std::vector<std::string> g2m_genes = {}, uint64_t seed = 0);

const std::vector<std::string>& default_s_genes();
const std::vector<std::string>& default_g2m_genes();

}  // namespace singular
