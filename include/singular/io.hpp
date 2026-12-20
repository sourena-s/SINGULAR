#pragma once
// Input / output.
//   read_10x_mtx   Cell Ranger matrix directory (matrix.mtx[.gz], features/genes.tsv[.gz], barcodes.tsv[.gz])
//   read_10x_h5    Cell Ranger filtered_feature_bc_matrix.h5 (v2 and v3+, incl. Flex per-sample outputs)
//   read_h5ad / write_h5ad   AnnData files (needs SINGULAR_WITH_HDF5)
//   read_auto      dispatch on path: directory -> mtx, *.h5 -> 10x, *.h5ad -> AnnData
#include <string>

#include "singular/dataset.hpp"

namespace singular {

struct ReadOptions {
  bool gex_only = true;                 // keep "Gene Expression" features only
  std::string var_names = "gene_symbols";  // or "gene_ids"
  std::string h5ad_counts_layer = "auto";  // auto: layers/counts if present, else X
};

Dataset read_10x_mtx(const std::string& dir, const ReadOptions& opt = {});
Dataset read_10x_h5(const std::string& path, const ReadOptions& opt = {});
Dataset read_h5ad(const std::string& path, const ReadOptions& opt = {});
Dataset read_auto(const std::string& path, const ReadOptions& opt = {});

void write_h5ad(const Dataset& ds, const std::string& path);
void write_mtx(const CsrMatrix& m, const std::string& path);  // genes x cells, like Cell Ranger
void write_obs_csv(const Dataset& ds, const std::string& path, bool with_embeddings = true);
void write_var_csv(const Dataset& ds, const std::string& path);
void write_dense_csv(const DenseMatrix& m, const std::vector<std::string>& rownames, const std::string& prefix,
                     const std::string& path);
// Scatter plot of a 2-D embedding coloured by an obs column, as SVG.
void write_embedding_svg(const Dataset& ds, const std::string& basis, const std::string& color_key,
                         const std::string& path, int size = 900);

bool hdf5_supported();
bool gzip_supported();

}  // namespace singular
