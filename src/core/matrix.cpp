#include <algorithm>
#include <numeric>

#include "singular/types.hpp"

namespace singular {

CsrMatrix CsrMatrix::transpose() const {
  CsrMatrix t(ncols, nrows);
  std::vector<int64_t> count((size_t)ncols + 1, 0);
  for (int32_t c : indices) count[(size_t)c + 1]++;
  for (int64_t j = 0; j < ncols; ++j) count[(size_t)j + 1] += count[(size_t)j];
  t.indptr = count;
  t.indices.resize(indices.size());
  t.data.resize(data.size());
  std::vector<int64_t> pos(count.begin(), count.end() - 1);
  for (int64_t i = 0; i < nrows; ++i) {
    for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p) {
      int64_t dst = pos[(size_t)indices[(size_t)p]]++;
      t.indices[(size_t)dst] = (int32_t)i;
      t.data[(size_t)dst] = data[(size_t)p];
    }
  }
  return t;  // rows of t have sorted indices because i increases
}

CsrMatrix CsrMatrix::select_rows(const std::vector<int64_t>& rows) const {
  CsrMatrix out((int64_t)rows.size(), ncols);
  int64_t total = 0;
  for (size_t r = 0; r < rows.size(); ++r) {
    int64_t i = rows[r];
    total += indptr[(size_t)i + 1] - indptr[(size_t)i];
    out.indptr[r + 1] = total;
  }
  out.indices.resize((size_t)total);
  out.data.resize((size_t)total);
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t r = 0; r < (int64_t)rows.size(); ++r) {
    int64_t i = rows[(size_t)r];
    int64_t b = indptr[(size_t)i], e = indptr[(size_t)i + 1], d = out.indptr[(size_t)r];
    std::copy(indices.begin() + b, indices.begin() + e, out.indices.begin() + d);
    std::copy(data.begin() + b, data.begin() + e, out.data.begin() + d);
  }
  return out;
}

CsrMatrix CsrMatrix::select_cols(const std::vector<int64_t>& cols) const {
  std::vector<int32_t> remap((size_t)ncols, -1);
  for (size_t j = 0; j < cols.size(); ++j) remap[(size_t)cols[j]] = (int32_t)j;
  CsrMatrix out(nrows, (int64_t)cols.size());
  std::vector<int64_t> cnt((size_t)nrows, 0);
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < nrows; ++i) {
    int64_t c = 0;
    for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p)
      if (remap[(size_t)indices[(size_t)p]] >= 0) ++c;
    cnt[(size_t)i] = c;
  }
  for (int64_t i = 0; i < nrows; ++i) out.indptr[(size_t)i + 1] = out.indptr[(size_t)i] + cnt[(size_t)i];
  out.indices.resize((size_t)out.indptr.back());
  out.data.resize((size_t)out.indptr.back());
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < nrows; ++i) {
    int64_t d = out.indptr[(size_t)i];
    for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p) {
      int32_t m = remap[(size_t)indices[(size_t)p]];
      if (m >= 0) {
        out.indices[(size_t)d] = m;
        out.data[(size_t)d] = data[(size_t)p];
        ++d;
      }
    }
  }
  bool sorted = std::is_sorted(cols.begin(), cols.end());
  if (!sorted) out.sort_indices();
  return out;
}

std::vector<float> CsrMatrix::to_dense(const std::vector<int64_t>& cols) const {
  if (cols.empty()) {
    std::vector<float> d((size_t)(nrows * ncols), 0.f);
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < nrows; ++i)
      for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p)
        d[(size_t)(i * ncols + indices[(size_t)p])] = data[(size_t)p];
    return d;
  }
  std::vector<int32_t> remap((size_t)ncols, -1);
  for (size_t j = 0; j < cols.size(); ++j) remap[(size_t)cols[j]] = (int32_t)j;
  const int64_t m = (int64_t)cols.size();
  std::vector<float> d((size_t)(nrows * m), 0.f);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < nrows; ++i)
    for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p) {
      int32_t j = remap[(size_t)indices[(size_t)p]];
      if (j >= 0) d[(size_t)(i * m + j)] = data[(size_t)p];
    }
  return d;
}

void CsrMatrix::sort_indices() {
#pragma omp parallel for schedule(dynamic, 256)
  for (int64_t i = 0; i < nrows; ++i) {
    int64_t b = indptr[(size_t)i], e = indptr[(size_t)i + 1];
    if (std::is_sorted(indices.begin() + b, indices.begin() + e)) continue;
    std::vector<std::pair<int32_t, float>> tmp;
    tmp.reserve((size_t)(e - b));
    for (int64_t p = b; p < e; ++p) tmp.emplace_back(indices[(size_t)p], data[(size_t)p]);
    std::sort(tmp.begin(), tmp.end(), [](auto& a, auto& c) { return a.first < c.first; });
    for (int64_t p = b; p < e; ++p) {
      indices[(size_t)p] = tmp[(size_t)(p - b)].first;
      data[(size_t)p] = tmp[(size_t)(p - b)].second;
    }
  }
}

void CsrMatrix::validate() const {
  if ((int64_t)indptr.size() != nrows + 1) throw Error("CSR: indptr has wrong length");
  if (indptr.front() != 0 || indptr.back() != (int64_t)indices.size() || indices.size() != data.size())
    throw Error("CSR: inconsistent nnz");
  for (int64_t i = 0; i < nrows; ++i)
    if (indptr[(size_t)i + 1] < indptr[(size_t)i]) throw Error("CSR: indptr not monotone");
  for (int32_t c : indices)
    if (c < 0 || c >= ncols) throw Error("CSR: column index out of range");
}

std::vector<double> CsrMatrix::row_sums() const {
  std::vector<double> s((size_t)nrows, 0.0);
#pragma omp parallel for schedule(static)
  for (int64_t i = 0; i < nrows; ++i) {
    double a = 0;
    for (int64_t p = indptr[(size_t)i]; p < indptr[(size_t)i + 1]; ++p) a += data[(size_t)p];
    s[(size_t)i] = a;
  }
  return s;
}

std::vector<int64_t> CsrMatrix::row_nnz() const {
  std::vector<int64_t> s((size_t)nrows);
  for (int64_t i = 0; i < nrows; ++i) s[(size_t)i] = indptr[(size_t)i + 1] - indptr[(size_t)i];
  return s;
}

std::vector<double> CsrMatrix::col_sums() const {
  std::vector<double> s((size_t)ncols, 0.0);
  for (size_t p = 0; p < data.size(); ++p) s[(size_t)indices[p]] += data[p];
  return s;
}

std::vector<int64_t> CsrMatrix::col_nnz() const {
  std::vector<int64_t> s((size_t)ncols, 0);
  for (size_t p = 0; p < data.size(); ++p)
    if (data[p] != 0.f) s[(size_t)indices[p]]++;
  return s;
}

DenseMatrix DenseMatrix::select_rows(const std::vector<int64_t>& rows) const {
  DenseMatrix out((int64_t)rows.size(), ncols);
  for (size_t r = 0; r < rows.size(); ++r)
    std::copy(row(rows[r]), row(rows[r]) + ncols, out.row((int64_t)r));
  return out;
}

DenseMatrix DenseMatrix::first_cols(int64_t k) const {
  k = std::min(k, ncols);
  DenseMatrix out(nrows, k);
  for (int64_t i = 0; i < nrows; ++i) std::copy(row(i), row(i) + k, out.row(i));
  return out;
}

}  // namespace singular
