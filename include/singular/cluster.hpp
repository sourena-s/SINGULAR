#pragma once
// Graph clustering.
//
//  Scanpy                     Seurat                                   SINGULAR
//  sc.tl.leiden               FindClusters(algorithm = 4)              leiden
//  sc.tl.louvain              FindClusters(algorithm = 1, default)     louvain
//
// Both optimise modularity with a resolution parameter (RBConfiguration quality,
// as in leidenalg / igraph). Labels are ordered by cluster size ("0" = largest).
#include <string>
#include <vector>

#include "singular/context.hpp"
#include "singular/dataset.hpp"

namespace singular {

std::vector<int32_t> leiden(const CsrMatrix& graph, double resolution, int n_iterations, uint64_t seed,
                            double* quality = nullptr);
std::vector<int32_t> louvain(const CsrMatrix& graph, double resolution, uint64_t seed, double* quality = nullptr);
double modularity(const CsrMatrix& graph, const std::vector<int32_t>& membership, double resolution = 1.0);

struct ClusterOptions {
  std::string algorithm = "leiden";  // leiden | louvain
  double resolution = 1.0;
  std::string graph = "connectivities";  // or "snn" (Seurat)
  int n_iterations = 2;   // leiden: full passes, -1 = until stable
  int n_starts = 1;       // random restarts, best modularity kept (Seurat n.start = 10)
  std::string key_added;  // default: algorithm name
};
void cluster(Dataset& ds, const ClusterOptions& opt, Context& ctx);

}  // namespace singular
