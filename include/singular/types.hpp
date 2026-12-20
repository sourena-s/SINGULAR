#pragma once
// Core matrix types. All matrices are cells x features unless stated otherwise.
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace singular {

class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

// Compressed sparse row matrix (float values, 32-bit column indices, 64-bit row pointers).
struct CsrMatrix {
  int64_t nrows = 0, ncols = 0;
  std::vector<int64_t> indptr{0};
  std::vector<int32_t> indices;
  std::vector<float> data;

  CsrMatrix() = default;
  CsrMatrix(int64_t r, int64_t c) : nrows(r), ncols(c), indptr((size_t)r + 1, 0) {}

  int64_t nnz() const { return (int64_t)data.size(); }
  bool empty() const { return nrows == 0 || ncols == 0; }

  // CSR of the transpose (i.e. the CSC view of this matrix).
  CsrMatrix transpose() const;
  CsrMatrix select_rows(const std::vector<int64_t>& rows) const;
  CsrMatrix select_cols(const std::vector<int64_t>& cols) const;
  // Dense row-major copy of the selected columns (all columns when cols is empty).
  std::vector<float> to_dense(const std::vector<int64_t>& cols = {}) const;
  void sort_indices();
  void validate() const;
  std::vector<double> row_sums() const;
  std::vector<int64_t> row_nnz() const;
  std::vector<double> col_sums() const;
  std::vector<int64_t> col_nnz() const;
};

// Dense row-major matrix.
struct DenseMatrix {
  int64_t nrows = 0, ncols = 0;
  std::vector<float> v;

  DenseMatrix() = default;
  DenseMatrix(int64_t r, int64_t c, float fill = 0.f) : nrows(r), ncols(c), v((size_t)(r * c), fill) {}

  float& operator()(int64_t i, int64_t j) { return v[(size_t)(i * ncols + j)]; }
  float operator()(int64_t i, int64_t j) const { return v[(size_t)(i * ncols + j)]; }
  float* row(int64_t i) { return v.data() + i * ncols; }
  const float* row(int64_t i) const { return v.data() + i * ncols; }
  float* data() { return v.data(); }
  const float* data() const { return v.data(); }
  bool empty() const { return v.empty(); }

  DenseMatrix select_rows(const std::vector<int64_t>& rows) const;
  DenseMatrix first_cols(int64_t k) const;
};

}  // namespace singular
