#pragma once
// Dimensionality reduction, batch integration, neighbour graphs and UMAP.
//
//  Scanpy                          Seurat                          SINGULAR
//  sc.pp.pca / sc.tl.pca           RunPCA                          pca              [GPU]
//  sc.external.pp.harmony_integrate IntegrateLayers(Harmony)/RunHarmony harmony      [GPU]
//  sc.pp.neighbors                 FindNeighbors (+ SNN)           neighbors        [GPU kNN]
//  sc.tl.umap                      RunUMAP                         umap             [GPU]
#include <string>
#include <utility>
#include <vector>

#include "singular/context.hpp"
#include "singular/dataset.hpp"

namespace singular {

struct PcaOptions {
  int n_comps = 50;
  std::string solver = "auto";  // auto | exact (Gram + Lanczos, like arpack) | randomized
  int n_iter = 7;       // power iterations of the randomized SVD
  int oversample = 20;
  bool center = true;
  std::string key_added = "X_pca";
};
// Uses ds.scaled (run scale() or normalize_pearson_residuals() first).
// obsm[key_added], varm["PCs"] (scaled_features x k), uns["pca_variance"], uns["pca_variance_ratio"].
void pca(Dataset& ds, const PcaOptions& opt, Context& ctx);

struct HarmonyOptions {
  std::vector<std::string> batch_keys;  // one or more obs columns
  std::string basis = "X_pca";
  int n_pcs = 0;                        // 0 = all
  double theta = 2.0;
  double lambda = 1.0;
  double sigma = 0.1;
  int nclust = 0;                       // 0 = min(round(n / 30), 100)
  int max_iter_harmony = 10;
  int max_iter_kmeans = 20;
  double block_size = 0.05;
  int kmeans_n_init = 5;
  std::string key_added = "X_pca_harmony";
};
void harmony(Dataset& ds, const HarmonyOptions& opt, Context& ctx);

enum class KnnMethod { Auto, Exact, NNDescent };

struct KnnResult {
  int64_t n = 0;
  int k = 0;
  std::vector<int32_t> idx;  // n x k, self first
  std::vector<float> dist;   // n x k
};

// k nearest neighbours (including the point itself) of the rows of X.
// metric: "euclidean" or "cosine". Auto = exact brute force on the GPU or for
// n <= 20000 on the CPU, NN-descent otherwise.
KnnResult knn(const DenseMatrix& X, int k, const std::string& metric, KnnMethod method, Context& ctx);
KnnResult knn_nndescent(const DenseMatrix& X, int k, bool cosine, uint64_t seed, int n_iters = 12);

struct NeighborOptions {
  int n_neighbors = 15;
  int n_pcs = 0;                 // 0 = all columns of the basis
  std::string basis = "";        // "" = X_pca_harmony if present, else X_pca
  std::string metric = "euclidean";
  KnnMethod method = KnnMethod::Auto;
  bool compute_snn = false;      // Seurat's shared-nearest-neighbour graph
  double prune_snn = 1.0 / 15;
};
// obsp["distances"], obsp["connectivities"] (UMAP fuzzy graph), obsp["snn"] (optional).
void neighbors(Dataset& ds, const NeighborOptions& opt, Context& ctx);

// UMAP fuzzy simplicial set (umap-learn fuzzy_simplicial_set; scanpy method="umap").
CsrMatrix umap_connectivities(const KnnResult& knn, float local_connectivity = 1.f, float set_op_mix_ratio = 1.f);
CsrMatrix knn_distance_matrix(const KnnResult& knn);  // without self
// Seurat ComputeSNN: Jaccard overlap of neighbour sets, pruned below `prune`.
CsrMatrix snn_graph(const KnnResult& knn, double prune);

struct UmapOptions {
  float min_dist = 0.5f;
  float spread = 1.0f;
  int n_components = 2;
  int n_epochs = 0;               // 0 = 500 for n <= 10000, else 200
  float learning_rate = 1.0f;
  float repulsion_strength = 1.0f;
  int negative_sample_rate = 5;
  std::string init = "spectral";  // spectral | pca | random
  std::string graph = "connectivities";
  std::string key_added = "X_umap";
};
void umap(Dataset& ds, const UmapOptions& opt, Context& ctx);
std::pair<float, float> find_ab_params(float spread, float min_dist);

// Top eigenvectors of the normalised graph Laplacian (spectral initialisation).
DenseMatrix spectral_embedding(const CsrMatrix& graph, int dim, uint64_t seed);

}  // namespace singular
