#include "singular/dataset.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <unordered_map>

namespace singular {

size_t Column::size() const {
  switch (kind) {
    case Kind::Numeric:
    case Kind::Boolean: return num.size();
    case Kind::String: return str.size();
    case Kind::Categorical: return codes.size();
  }
  return 0;
}

std::string Column::as_string(size_t i) const {
  switch (kind) {
    case Kind::Numeric: {
      std::ostringstream os;
      os.precision(10);
      os << num[i];
      return os.str();
    }
    case Kind::Boolean: return num[i] != 0 ? "True" : "False";
    case Kind::String: return str[i];
    case Kind::Categorical: return codes[i] < 0 ? std::string("NA") : categories[(size_t)codes[i]];
  }
  return {};
}

double Column::as_number(size_t i) const {
  switch (kind) {
    case Kind::Numeric:
    case Kind::Boolean: return num[i];
    case Kind::Categorical: return codes[i];
    case Kind::String: {
      try {
        return std::stod(str[i]);
      } catch (...) {
        return NAN;
      }
    }
  }
  return NAN;
}

template <class T>
static void subset_vec(std::vector<T>& v, const std::vector<int64_t>& keep) {
  std::vector<T> out;
  out.reserve(keep.size());
  for (int64_t k : keep) out.push_back(v[(size_t)k]);
  v.swap(out);
}

void Column::subset(const std::vector<int64_t>& keep) {
  if (!num.empty()) subset_vec(num, keep);
  if (!str.empty()) subset_vec(str, keep);
  if (!codes.empty()) subset_vec(codes, keep);
}

bool Frame::has(const std::string& name) const {
  for (auto& c : columns)
    if (c.first == name) return true;
  return false;
}

Column& Frame::get(const std::string& name) {
  for (auto& c : columns)
    if (c.first == name) return c.second;
  throw Error("no column named '" + name + "'");
}

const Column& Frame::get(const std::string& name) const {
  for (auto& c : columns)
    if (c.first == name) return c.second;
  throw Error("no column named '" + name + "'");
}

void Frame::remove(const std::string& name) {
  columns.erase(std::remove_if(columns.begin(), columns.end(), [&](auto& c) { return c.first == name; }),
                columns.end());
}

static Column& upsert(Frame& f, const std::string& name, Column c) {
  for (auto& kv : f.columns)
    if (kv.first == name) {
      kv.second = std::move(c);
      return kv.second;
    }
  f.columns.emplace_back(name, std::move(c));
  return f.columns.back().second;
}

Column& Frame::set_numeric(const std::string& name, std::vector<double> v) {
  if (v.size() != size()) throw Error("column '" + name + "' has wrong length");
  Column c;
  c.kind = Column::Kind::Numeric;
  c.num = std::move(v);
  return upsert(*this, name, std::move(c));
}

Column& Frame::set_bool(const std::string& name, const std::vector<bool>& v) {
  if (v.size() != size()) throw Error("column '" + name + "' has wrong length");
  Column c;
  c.kind = Column::Kind::Boolean;
  c.num.resize(v.size());
  for (size_t i = 0; i < v.size(); ++i) c.num[i] = v[i] ? 1.0 : 0.0;
  return upsert(*this, name, std::move(c));
}

Column& Frame::set_strings(const std::string& name, std::vector<std::string> v) {
  if (v.size() != size()) throw Error("column '" + name + "' has wrong length");
  Column c;
  c.kind = Column::Kind::String;
  c.str = std::move(v);
  return upsert(*this, name, std::move(c));
}

Column& Frame::set_categorical(const std::string& name, std::vector<int32_t> codes, std::vector<std::string> cats) {
  if (codes.size() != size()) throw Error("column '" + name + "' has wrong length");
  Column c;
  c.kind = Column::Kind::Categorical;
  c.codes = std::move(codes);
  c.categories = std::move(cats);
  return upsert(*this, name, std::move(c));
}

Column& Frame::set_labels(const std::string& name, const std::vector<int32_t>& labels) {
  int32_t k = 0;
  for (int32_t l : labels) k = std::max(k, l + 1);
  std::vector<std::string> cats((size_t)k);
  for (int32_t i = 0; i < k; ++i) cats[(size_t)i] = std::to_string(i);
  return set_categorical(name, labels, cats);
}

std::vector<int32_t> Frame::codes_of(const std::string& name, std::vector<std::string>* levels) const {
  const Column& c = get(name);
  std::vector<int32_t> out(c.size());
  if (c.kind == Column::Kind::Categorical) {
    if (levels) *levels = c.categories;
    return c.codes;
  }
  if (c.kind == Column::Kind::String) {
    std::unordered_map<std::string, int32_t> m;
    std::vector<std::string> lv;
    for (size_t i = 0; i < c.str.size(); ++i) {
      auto it = m.find(c.str[i]);
      if (it == m.end()) {
        it = m.emplace(c.str[i], (int32_t)lv.size()).first;
        lv.push_back(c.str[i]);
      }
      out[i] = it->second;
    }
    if (levels) *levels = lv;
    return out;
  }
  std::vector<double> u = c.num;
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  for (size_t i = 0; i < c.num.size(); ++i)
    out[i] = (int32_t)(std::lower_bound(u.begin(), u.end(), c.num[i]) - u.begin());
  if (levels) {
    levels->clear();
    for (double x : u) {
      std::ostringstream os;
      os << x;
      levels->push_back(os.str());
    }
  }
  return out;
}

void Frame::subset(const std::vector<int64_t>& keep) {
  subset_vec(index, keep);
  for (auto& c : columns) c.second.subset(keep);
}

CsrMatrix& Dataset::layer(const std::string& n) {
  auto it = layers.find(n);
  if (it == layers.end()) throw Error("dataset has no layer '" + n + "'");
  return it->second;
}

const CsrMatrix& Dataset::layer(const std::string& n) const {
  auto it = layers.find(n);
  if (it == layers.end()) throw Error("dataset has no layer '" + n + "'");
  return it->second;
}

const CsrMatrix& Dataset::expr() const {
  if (has_layer("data")) return layer("data");
  return layer("counts");
}

void Dataset::subset_obs(const std::vector<int64_t>& keep) {
  obs.subset(keep);
  for (auto& l : layers) l.second = l.second.select_rows(keep);
  if (!scaled.empty()) scaled = scaled.select_rows(keep);
  for (auto& m : obsm) m.second = m.second.select_rows(keep);
  if (!obsp.empty()) {
    for (auto& g : obsp) g.second = g.second.select_rows(keep).select_cols(keep);
  }
}

void Dataset::subset_vars(const std::vector<int64_t>& keep) {
  var.subset(keep);
  for (auto& l : layers) l.second = l.second.select_cols(keep);
  if (!scaled_features.empty()) {
    // Keep scaled columns whose feature survives.
    std::vector<int64_t> newpos((size_t)var.size() + keep.size() + 1, -1);
    std::unordered_map<int64_t, int64_t> pos;
    for (size_t i = 0; i < keep.size(); ++i) pos[keep[i]] = (int64_t)i;
    std::vector<int64_t> cols, feats;
    for (size_t j = 0; j < scaled_features.size(); ++j) {
      auto it = pos.find(scaled_features[j]);
      if (it != pos.end()) {
        cols.push_back((int64_t)j);
        feats.push_back(it->second);
      }
    }
    DenseMatrix s(scaled.nrows, (int64_t)cols.size());
    for (int64_t i = 0; i < scaled.nrows; ++i)
      for (size_t j = 0; j < cols.size(); ++j) s(i, (int64_t)j) = scaled(i, cols[j]);
    scaled = std::move(s);
    scaled_features = std::move(feats);
  }
  varm.clear();
}

int64_t Dataset::find_var(const std::string& name) const {
  for (size_t i = 0; i < var.index.size(); ++i)
    if (var.index[i] == name) return (int64_t)i;
  if (var.has("gene_ids")) {
    const Column& c = var.get("gene_ids");
    for (size_t i = 0; i < c.size(); ++i)
      if (c.as_string(i) == name) return (int64_t)i;
  }
  return -1;
}

std::vector<int64_t> Dataset::highly_variable() const {
  std::vector<int64_t> out;
  if (!var.has("highly_variable")) return out;
  const Column& c = var.get("highly_variable");
  for (size_t i = 0; i < c.size(); ++i)
    if (c.as_number(i) != 0) out.push_back((int64_t)i);
  return out;
}

std::string Dataset::summary() const {
  std::ostringstream os;
  os << "Dataset with n_obs x n_vars = " << n_obs() << " x " << n_vars();
  auto list = [&](const char* label, auto& m) {
    if (m.empty()) return;
    os << "\n  " << label << ":";
    for (auto& kv : m) os << " '" << kv.first << "'";
  };
  list("layers", layers);
  if (!obs.columns.empty()) {
    os << "\n  obs:";
    for (auto& c : obs.columns) os << " '" << c.first << "'";
  }
  if (!var.columns.empty()) {
    os << "\n  var:";
    for (auto& c : var.columns) os << " '" << c.first << "'";
  }
  list("obsm", obsm);
  list("obsp", obsp);
  if (!scaled.empty()) os << "\n  scaled: " << scaled.nrows << " x " << scaled.ncols;
  return os.str();
}

void make_unique(std::vector<std::string>& names) {
  std::unordered_map<std::string, int> seen;
  std::unordered_map<std::string, int> all;
  for (auto& n : names) all[n]++;
  std::unordered_map<std::string, bool> taken;
  for (auto& n : names) taken[n] = true;
  for (auto& n : names) {
    if (all[n] <= 1) continue;
    int& k = seen[n];
    if (k == 0) {
      k = 1;
      continue;  // first occurrence keeps its name
    }
    std::string base = n, cand;
    do {
      cand = base + "-" + std::to_string(k++);
    } while (taken.count(cand));
    taken[cand] = true;
    n = cand;
  }
}

}  // namespace singular
