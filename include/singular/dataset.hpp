#pragma once
// AnnData / Seurat-object-like container.
//   layers["counts"]  raw counts (cells x genes, CSR)            ~ adata.layers["counts"] / @counts
//   layers["data"]    log-normalised expression                  ~ adata.X / @data
//   scaled            dense scaled matrix for scaled_features    ~ adata.X after sc.pp.scale / @scale.data
//   obsm              embeddings (X_pca, X_pca_harmony, X_umap)
//   obsp              cell graphs (distances, connectivities, snn)
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "singular/types.hpp"

namespace singular {

struct Column {
  enum class Kind { Numeric, Boolean, String, Categorical };
  Kind kind = Kind::Numeric;
  std::vector<double> num;             // Numeric and Boolean (0/1)
  std::vector<std::string> str;        // String
  std::vector<int32_t> codes;          // Categorical (-1 = missing)
  std::vector<std::string> categories; // Categorical

  size_t size() const;
  std::string as_string(size_t i) const;
  double as_number(size_t i) const;
  void subset(const std::vector<int64_t>& keep);
};

struct Frame {
  std::vector<std::string> index;
  std::vector<std::pair<std::string, Column>> columns;  // insertion order kept

  size_t size() const { return index.size(); }
  bool has(const std::string& name) const;
  Column& get(const std::string& name);
  const Column& get(const std::string& name) const;
  void remove(const std::string& name);

  Column& set_numeric(const std::string& name, std::vector<double> v);
  Column& set_bool(const std::string& name, const std::vector<bool>& v);
  Column& set_strings(const std::string& name, std::vector<std::string> v);
  Column& set_categorical(const std::string& name, std::vector<int32_t> codes, std::vector<std::string> cats);
  // Integer labels 0..k-1 become categories "0".."k-1".
  Column& set_labels(const std::string& name, const std::vector<int32_t>& labels);
  // Any column -> integer codes (categories in order of first appearance for strings,
  // sorted unique values for numbers). Fills `levels` with the level names.
  std::vector<int32_t> codes_of(const std::string& name, std::vector<std::string>* levels = nullptr) const;

  void subset(const std::vector<int64_t>& keep);
};

struct Dataset {
  Frame obs, var;
  std::map<std::string, CsrMatrix> layers;
  DenseMatrix scaled;
  std::vector<int64_t> scaled_features;  // indices into var for the columns of `scaled`
  std::map<std::string, DenseMatrix> obsm, varm;
  std::map<std::string, CsrMatrix> obsp;
  std::map<std::string, std::vector<double>> uns;
  std::map<std::string, std::string> uns_str;

  int64_t n_obs() const { return (int64_t)obs.size(); }
  int64_t n_vars() const { return (int64_t)var.size(); }

  bool has_layer(const std::string& n) const { return layers.count(n) > 0; }
  CsrMatrix& layer(const std::string& n);
  const CsrMatrix& layer(const std::string& n) const;
  CsrMatrix& counts() { return layer("counts"); }
  const CsrMatrix& counts() const { return layer("counts"); }
  // Normalised expression if available, else counts.
  const CsrMatrix& expr() const;

  void subset_obs(const std::vector<int64_t>& keep);
  void subset_vars(const std::vector<int64_t>& keep);
  int64_t find_var(const std::string& name) const;  // by var index, then var["gene_ids"]; -1 if absent
  std::vector<int64_t> highly_variable() const;
  std::string summary() const;
};

// Make names unique the way anndata's var_names_make_unique does (GENE, GENE-1, GENE-2 ...).
void make_unique(std::vector<std::string>& names);

}  // namespace singular
