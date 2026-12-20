// HDF5 formats: Cell Ranger .h5 and AnnData .h5ad (encoding spec 0.1/0.2).
#include <algorithm>
#include <cstring>
#include <functional>
#include <numeric>

#include "singular/io.hpp"

#ifdef SINGULAR_HAVE_HDF5
#include <hdf5.h>
#endif

namespace singular {

bool hdf5_supported() {
#ifdef SINGULAR_HAVE_HDF5
  return true;
#else
  return false;
#endif
}

#ifndef SINGULAR_HAVE_HDF5

Dataset read_10x_h5(const std::string& path, const ReadOptions&) {
  throw Error("built without HDF5; cannot read " + path + " (rebuild with -DSINGULAR_WITH_HDF5=ON)");
}
Dataset read_h5ad(const std::string& path, const ReadOptions&) {
  throw Error("built without HDF5; cannot read " + path + " (rebuild with -DSINGULAR_WITH_HDF5=ON)");
}
void write_h5ad(const Dataset&, const std::string& path) {
  throw Error("built without HDF5; cannot write " + path + " (rebuild with -DSINGULAR_WITH_HDF5=ON)");
}

#else

namespace {

// RAII handle.
struct H {
  hid_t id = -1;
  herr_t (*closer)(hid_t) = nullptr;
  H() = default;
  H(hid_t i, herr_t (*c)(hid_t)) : id(i), closer(c) {
    if (id < 0) throw Error("HDF5 call failed");
  }
  ~H() {
    if (id >= 0 && closer) closer(id);
  }
  H(const H&) = delete;
  H& operator=(const H&) = delete;
  H(H&& o) noexcept : id(o.id), closer(o.closer) { o.id = -1; }
  operator hid_t() const { return id; }
};

struct Silence {  // turn off HDF5's automatic error printing while probing
  H5E_auto2_t fn;
  void* data;
  Silence() {
    H5Eget_auto2(H5E_DEFAULT, &fn, &data);
    H5Eset_auto2(H5E_DEFAULT, nullptr, nullptr);
  }
  ~Silence() { H5Eset_auto2(H5E_DEFAULT, fn, data); }
};

bool link_exists(hid_t loc, const std::string& path) {
  Silence s;
  size_t pos = 0;
  while (true) {
    size_t next = path.find('/', pos);
    std::string part = path.substr(0, next);
    if (!part.empty() && H5Lexists(loc, part.c_str(), H5P_DEFAULT) <= 0) return false;
    if (next == std::string::npos) return true;
    pos = next + 1;
  }
}

bool is_group(hid_t loc, const std::string& name) {
  H5O_info_t info;
#if H5_VERSION_GE(1, 12, 0)
  if (H5Oget_info_by_name3(loc, name.c_str(), &info, H5O_INFO_BASIC, H5P_DEFAULT) < 0) return false;
#else
  if (H5Oget_info_by_name(loc, name.c_str(), &info, H5P_DEFAULT) < 0) return false;
#endif
  return info.type == H5O_TYPE_GROUP;
}

std::vector<std::string> children(hid_t grp) {
  std::vector<std::string> out;
  H5G_info_t gi;
  H5Gget_info(grp, &gi);
  for (hsize_t i = 0; i < gi.nlinks; ++i) {
    ssize_t len = H5Lget_name_by_idx(grp, ".", H5_INDEX_NAME, H5_ITER_INC, i, nullptr, 0, H5P_DEFAULT);
    std::string s((size_t)len, '\0');
    H5Lget_name_by_idx(grp, ".", H5_INDEX_NAME, H5_ITER_INC, i, &s[0], (size_t)len + 1, H5P_DEFAULT);
    out.push_back(s);
  }
  return out;
}

hsize_t ds_numel(hid_t d, std::vector<hsize_t>* dims = nullptr) {
  H sp(H5Dget_space(d), H5Sclose);
  int nd = H5Sget_simple_extent_ndims(sp);
  std::vector<hsize_t> dd((size_t)std::max(nd, 0));
  if (nd > 0) H5Sget_simple_extent_dims(sp, dd.data(), nullptr);
  if (dims) *dims = dd;
  hsize_t n = 1;
  for (auto x : dd) n *= x;
  return n;
}

template <class T>
hid_t native();
template <>
hid_t native<double>() { return H5T_NATIVE_DOUBLE; }
template <>
hid_t native<float>() { return H5T_NATIVE_FLOAT; }
template <>
hid_t native<int32_t>() { return H5T_NATIVE_INT32; }
template <>
hid_t native<int64_t>() { return H5T_NATIVE_INT64; }

template <class T>
std::vector<T> read_numeric(hid_t loc, const std::string& name, std::vector<hsize_t>* dims = nullptr) {
  H d(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), H5Dclose);
  hsize_t n = ds_numel(d, dims);
  std::vector<T> v((size_t)n);
  H ft(H5Dget_type(d), H5Tclose);
  if (H5Tget_class(ft) == H5T_ENUM) {  // h5py booleans
    std::vector<int8_t> raw((size_t)n);
    H mt(H5Tget_native_type(ft, H5T_DIR_ASCEND), H5Tclose);
    if (H5Tget_size(mt) != 1) throw Error("unsupported enum in " + name);
    if (n) H5Dread(d, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT, raw.data());
    for (size_t i = 0; i < n; ++i) v[i] = (T)raw[i];
    return v;
  }
  if (n && H5Dread(d, native<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()) < 0)
    throw Error("cannot read dataset " + name);
  return v;
}

std::vector<std::string> read_strings(hid_t loc, const std::string& name) {
  H d(H5Dopen2(loc, name.c_str(), H5P_DEFAULT), H5Dclose);
  hsize_t n = ds_numel(d);
  H ft(H5Dget_type(d), H5Tclose);
  std::vector<std::string> out((size_t)n);
  if (H5Tget_class(ft) != H5T_STRING) throw Error("dataset " + name + " is not a string array");
  if (H5Tis_variable_str(ft) > 0) {
    H mt(H5Tcopy(H5T_C_S1), H5Tclose);
    H5Tset_size(mt, H5T_VARIABLE);
    H5Tset_cset(mt, H5Tget_cset(ft));
    std::vector<char*> buf((size_t)n, nullptr);
    if (n) H5Dread(d, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    for (size_t i = 0; i < n; ++i) out[i] = buf[i] ? buf[i] : "";
    H sp(H5Dget_space(d), H5Sclose);
    if (n) H5Dvlen_reclaim(mt, sp, H5P_DEFAULT, buf.data());
  } else {
    size_t sz = H5Tget_size(ft);
    std::vector<char> buf((size_t)n * sz);
    H mt(H5Tcopy(H5T_C_S1), H5Tclose);
    H5Tset_size(mt, sz);
    H5Tset_strpad(mt, H5Tget_strpad(ft));
    if (n) H5Dread(d, mt, H5S_ALL, H5S_ALL, H5P_DEFAULT, buf.data());
    for (size_t i = 0; i < n; ++i) {
      const char* s = buf.data() + i * sz;
      size_t len = strnlen(s, sz);
      while (len > 0 && s[len - 1] == ' ') --len;
      out[i].assign(s, len);
    }
  }
  return out;
}

std::string read_attr_string(hid_t obj, const char* name) {
  Silence s;
  if (H5Aexists(obj, name) <= 0) return "";
  H a(H5Aopen(obj, name, H5P_DEFAULT), H5Aclose);
  H ft(H5Aget_type(a), H5Tclose);
  if (H5Tget_class(ft) != H5T_STRING) return "";
  if (H5Tis_variable_str(ft) > 0) {
    H mt(H5Tcopy(H5T_C_S1), H5Tclose);
    H5Tset_size(mt, H5T_VARIABLE);
    H5Tset_cset(mt, H5Tget_cset(ft));
    char* p = nullptr;
    H5Aread(a, mt, &p);
    std::string r = p ? p : "";
    if (p) H5free_memory(p);
    return r;
  }
  size_t sz = H5Tget_size(ft);
  std::vector<char> buf(sz + 1, 0);
  H5Aread(a, ft, buf.data());
  return std::string(buf.data(), strnlen(buf.data(), sz));
}

std::vector<int64_t> read_attr_ints(hid_t obj, const char* name) {
  H a(H5Aopen(obj, name, H5P_DEFAULT), H5Aclose);
  H sp(H5Aget_space(a), H5Sclose);
  hssize_t n = H5Sget_simple_extent_npoints(sp);
  std::vector<int64_t> v((size_t)n);
  H5Aread(a, H5T_NATIVE_INT64, v.data());
  return v;
}

// Sparse group (csr/csc) or dense dataset -> cells x genes CSR.
CsrMatrix read_matrix(hid_t loc, const std::string& name) {
  if (is_group(loc, name)) {
    H g(H5Gopen2(loc, name.c_str(), H5P_DEFAULT), H5Gclose);
    std::string enc = read_attr_string(g, "encoding-type");
    if (enc.empty()) enc = read_attr_string(g, "h5sparse_format") + "_matrix";
    std::vector<int64_t> shape = read_attr_ints(g, "shape");
    CsrMatrix m;
    m.indptr = read_numeric<int64_t>(g, "indptr");
    m.indices = read_numeric<int32_t>(g, "indices");
    m.data = read_numeric<float>(g, "data");
    if (enc == "csr_matrix") {
      m.nrows = shape[0];
      m.ncols = shape[1];
      m.sort_indices();
      return m;
    }
    if (enc == "csc_matrix") {
      m.nrows = shape[1];
      m.ncols = shape[0];
      return m.transpose();
    }
    throw Error("unsupported matrix encoding '" + enc + "' for " + name);
  }
  std::vector<hsize_t> dims;
  std::vector<float> v = read_numeric<float>(loc, name, &dims);
  if (dims.size() != 2) throw Error(name + " is not a 2-D matrix");
  CsrMatrix m((int64_t)dims[0], (int64_t)dims[1]);
  for (int64_t i = 0; i < m.nrows; ++i) {
    for (int64_t j = 0; j < m.ncols; ++j) {
      float x = v[(size_t)(i * m.ncols + j)];
      if (x != 0.f) {
        m.indices.push_back((int32_t)j);
        m.data.push_back(x);
      }
    }
    m.indptr[(size_t)i + 1] = (int64_t)m.indices.size();
  }
  return m;
}

void read_frame(hid_t file, const std::string& name, Frame& fr) {
  H g(H5Gopen2(file, name.c_str(), H5P_DEFAULT), H5Gclose);
  std::string idx = read_attr_string(g, "_index");
  if (idx.empty()) idx = "_index";
  fr.index = read_strings(g, idx);
  for (auto& c : children(g)) {
    if (c == idx || c == "__categories") continue;
    try {
      if (is_group(g, c)) {
        H cg(H5Gopen2(g, c.c_str(), H5P_DEFAULT), H5Gclose);
        if (read_attr_string(cg, "encoding-type") != "categorical") continue;
        std::vector<int32_t> codes = read_numeric<int32_t>(cg, "codes");
        std::vector<std::string> cats = read_strings(cg, "categories");
        fr.set_categorical(c, codes, cats);
      } else {
        H d(H5Dopen2(g, c.c_str(), H5P_DEFAULT), H5Dclose);
        H t(H5Dget_type(d), H5Tclose);
        if (H5Tget_class(t) == H5T_STRING)
          fr.set_strings(c, read_strings(g, c));
        else if (H5Tget_class(t) == H5T_ENUM) {
          std::vector<double> v = read_numeric<double>(g, c);
          std::vector<bool> b(v.size());
          for (size_t i = 0; i < v.size(); ++i) b[i] = v[i] != 0;
          fr.set_bool(c, b);
        } else
          fr.set_numeric(c, read_numeric<double>(g, c));
      }
    } catch (const std::exception&) {
      // skip columns we cannot interpret
    }
  }
}

// ---- writing helpers

H vlen_str_type() {
  H t(H5Tcopy(H5T_C_S1), H5Tclose);
  H5Tset_size(t, H5T_VARIABLE);
  H5Tset_cset(t, H5T_CSET_UTF8);
  return t;
}

void attr_str(hid_t obj, const char* name, const std::string& value) {
  H t = vlen_str_type();
  H sp(H5Screate(H5S_SCALAR), H5Sclose);
  H a(H5Acreate2(obj, name, t, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  const char* p = value.c_str();
  H5Awrite(a, t, &p);
}

void attr_str_array(hid_t obj, const char* name, const std::vector<std::string>& v) {
  H t = vlen_str_type();
  hsize_t n = v.size();
  H sp(H5Screate_simple(1, &n, nullptr), H5Sclose);
  H a(H5Acreate2(obj, name, t, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  std::vector<const char*> ptr;
  for (auto& s : v) ptr.push_back(s.c_str());
  if (n) H5Awrite(a, t, ptr.data());
}

void attr_ints(hid_t obj, const char* name, const std::vector<int64_t>& v) {
  hsize_t n = v.size();
  H sp(H5Screate_simple(1, &n, nullptr), H5Sclose);
  H a(H5Acreate2(obj, name, H5T_STD_I64LE, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  H5Awrite(a, H5T_NATIVE_INT64, v.data());
}

void attr_bool(hid_t obj, const char* name, bool v) {
  H t(H5Tenum_create(H5T_NATIVE_INT8), H5Tclose);
  int8_t f = 0, tr = 1;
  H5Tenum_insert(t, "FALSE", &f);
  H5Tenum_insert(t, "TRUE", &tr);
  H sp(H5Screate(H5S_SCALAR), H5Sclose);
  H a(H5Acreate2(obj, name, t, sp, H5P_DEFAULT, H5P_DEFAULT), H5Aclose);
  int8_t x = v ? 1 : 0;
  H5Awrite(a, t, &x);
}

void encoding(hid_t obj, const char* type, const char* version) {
  attr_str(obj, "encoding-type", type);
  attr_str(obj, "encoding-version", version);
}

H create_group(hid_t loc, const std::string& name) { return H(H5Gcreate2(loc, name.c_str(), H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Gclose); }

H dcpl_for(const std::vector<hsize_t>& dims) {
  H p(H5Pcreate(H5P_DATASET_CREATE), H5Pclose);
  hsize_t total = 1;
  for (auto d : dims) total *= d;
  if (total >= 4096) {
    std::vector<hsize_t> chunk = dims;
    if (dims.size() == 1) {
      chunk[0] = std::min<hsize_t>(dims[0], 1 << 18);
    } else {
      hsize_t rows = std::max<hsize_t>(1, (1 << 18) / std::max<hsize_t>(1, dims[1]));
      chunk[0] = std::min(dims[0], rows);
    }
    H5Pset_chunk(p, (int)chunk.size(), chunk.data());
    H5Pset_deflate(p, 4);
  }
  return p;
}

template <class T>
void write_numeric(hid_t loc, const std::string& name, const T* data, const std::vector<hsize_t>& dims, hid_t ftype,
                   bool array_encoding = true) {
  H sp(H5Screate_simple((int)dims.size(), dims.data(), nullptr), H5Sclose);
  H p = dcpl_for(dims);
  H d(H5Dcreate2(loc, name.c_str(), ftype, sp, H5P_DEFAULT, p, H5P_DEFAULT), H5Dclose);
  hsize_t total = 1;
  for (auto x : dims) total *= x;
  if (total) H5Dwrite(d, native<T>(), H5S_ALL, H5S_ALL, H5P_DEFAULT, data);
  if (array_encoding) encoding(d, "array", "0.2.0");
}

void write_bool(hid_t loc, const std::string& name, const std::vector<double>& v) {
  H t(H5Tenum_create(H5T_NATIVE_INT8), H5Tclose);
  int8_t f = 0, tr = 1;
  H5Tenum_insert(t, "FALSE", &f);
  H5Tenum_insert(t, "TRUE", &tr);
  hsize_t n = v.size();
  std::vector<int8_t> b(v.size());
  for (size_t i = 0; i < v.size(); ++i) b[i] = v[i] != 0 ? 1 : 0;
  H sp(H5Screate_simple(1, &n, nullptr), H5Sclose);
  H d(H5Dcreate2(loc, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  if (n) H5Dwrite(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, b.data());
  encoding(d, "array", "0.2.0");
}

void write_strings(hid_t loc, const std::string& name, const std::vector<std::string>& v) {
  H t = vlen_str_type();
  hsize_t n = v.size();
  H sp(H5Screate_simple(1, &n, nullptr), H5Sclose);
  H d(H5Dcreate2(loc, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  std::vector<const char*> ptr;
  for (auto& s : v) ptr.push_back(s.c_str());
  if (n) H5Dwrite(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, ptr.data());
  encoding(d, "string-array", "0.2.0");
}

void write_scalar_string(hid_t loc, const std::string& name, const std::string& v) {
  H t = vlen_str_type();
  H sp(H5Screate(H5S_SCALAR), H5Sclose);
  H d(H5Dcreate2(loc, name.c_str(), t, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  const char* p = v.c_str();
  H5Dwrite(d, t, H5S_ALL, H5S_ALL, H5P_DEFAULT, &p);
  encoding(d, "string", "0.2.0");
}

void write_scalar_number(hid_t loc, const std::string& name, double v) {
  H sp(H5Screate(H5S_SCALAR), H5Sclose);
  H d(H5Dcreate2(loc, name.c_str(), H5T_IEEE_F64LE, sp, H5P_DEFAULT, H5P_DEFAULT, H5P_DEFAULT), H5Dclose);
  H5Dwrite(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, &v);
  encoding(d, "numeric-scalar", "0.2.0");
}

void write_csr(hid_t loc, const std::string& name, const CsrMatrix& m) {
  H g = create_group(loc, name);
  encoding(g, "csr_matrix", "0.1.0");
  attr_ints(g, "shape", {m.nrows, m.ncols});
  write_numeric(g, "data", m.data.data(), {(hsize_t)m.data.size()}, H5T_IEEE_F32LE, false);
  write_numeric(g, "indices", m.indices.data(), {(hsize_t)m.indices.size()}, H5T_STD_I32LE, false);
  write_numeric(g, "indptr", m.indptr.data(), {(hsize_t)m.indptr.size()}, H5T_STD_I64LE, false);
}

void write_dense(hid_t loc, const std::string& name, const DenseMatrix& m) {
  write_numeric(loc, name, m.data(), {(hsize_t)m.nrows, (hsize_t)m.ncols}, H5T_IEEE_F32LE);
}

void write_frame(hid_t loc, const std::string& name, const Frame& fr) {
  H g = create_group(loc, name);
  encoding(g, "dataframe", "0.2.0");
  attr_str(g, "_index", "_index");
  std::vector<std::string> order;
  for (auto& c : fr.columns) order.push_back(c.first);
  attr_str_array(g, "column-order", order);
  write_strings(g, "_index", fr.index);
  for (auto& kv : fr.columns) {
    const Column& c = kv.second;
    switch (c.kind) {
      case Column::Kind::Numeric:
        write_numeric(g, kv.first, c.num.data(), {(hsize_t)c.num.size()}, H5T_IEEE_F64LE);
        break;
      case Column::Kind::Boolean: write_bool(g, kv.first, c.num); break;
      case Column::Kind::String: write_strings(g, kv.first, c.str); break;
      case Column::Kind::Categorical: {
        H cg = create_group(g, kv.first);
        encoding(cg, "categorical", "0.2.0");
        attr_bool(cg, "ordered", false);
        write_numeric(cg, "codes", c.codes.data(), {(hsize_t)c.codes.size()}, H5T_STD_I32LE);
        write_strings(cg, "categories", c.categories);
        break;
      }
    }
  }
}

}  // namespace

Dataset read_10x_h5(const std::string& path, const ReadOptions& opt) {
  H f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  Dataset ds;
  std::string root = "matrix";
  bool v3 = link_exists(f, "matrix");
  if (!v3) {
    H g(H5Gopen2(f, "/", H5P_DEFAULT), H5Gclose);
    auto ch = children(g);
    if (ch.empty()) throw Error(path + ": not a Cell Ranger h5 file");
    root = ch[0];
  }
  H g(H5Gopen2(f, root.c_str(), H5P_DEFAULT), H5Gclose);
  std::vector<int64_t> shape = read_numeric<int64_t>(g, "shape");  // genes, cells
  CsrMatrix X(shape[1], shape[0]);  // CSC genes x cells == CSR cells x genes
  X.indptr = read_numeric<int64_t>(g, "indptr");
  X.indices = read_numeric<int32_t>(g, "indices");
  X.data = read_numeric<float>(g, "data");
  X.sort_indices();
  X.validate();
  ds.obs.index = read_strings(g, "barcodes");
  std::vector<std::string> ids, names, types;
  if (v3) {
    ids = read_strings(g, "features/id");
    names = read_strings(g, "features/name");
    types = link_exists(g, "features/feature_type") ? read_strings(g, "features/feature_type")
                                                     : std::vector<std::string>(ids.size(), "Gene Expression");
  } else {
    ids = read_strings(g, "genes");
    names = read_strings(g, "gene_names");
    types.assign(ids.size(), "Gene Expression");
  }
  ds.var.index = opt.var_names == "gene_ids" ? ids : names;
  ds.layers["counts"] = std::move(X);
  ds.var.set_strings("gene_ids", ids);
  ds.var.set_strings("feature_types", types);
  if (opt.var_names == "gene_ids") ds.var.set_strings("gene_symbols", names);
  std::vector<int64_t> keep;
  for (size_t j = 0; j < types.size(); ++j)
    if (!opt.gex_only || types[j] == "Gene Expression") keep.push_back((int64_t)j);
  if (keep.size() != types.size()) ds.subset_vars(keep);
  make_unique(ds.var.index);
  return ds;
}

Dataset read_h5ad(const std::string& path, const ReadOptions& opt) {
  H f(H5Fopen(path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Fclose);
  Dataset ds;
  read_frame(f, "obs", ds.obs);
  read_frame(f, "var", ds.var);
  std::string src = "X";
  if (opt.h5ad_counts_layer == "auto") {
    if (link_exists(f, "layers/counts")) src = "layers/counts";
  } else if (opt.h5ad_counts_layer != "X") {
    src = "layers/" + opt.h5ad_counts_layer;
  }
  ds.layers["counts"] = read_matrix(f, src);
  if (link_exists(f, "obsm") && is_group(f, "obsm")) {
    H g(H5Gopen2(f, "obsm", H5P_DEFAULT), H5Gclose);
    for (auto& c : children(g)) {
      if (is_group(g, c)) continue;
      std::vector<hsize_t> dims;
      try {
        std::vector<float> v = read_numeric<float>(g, c, &dims);
        if (dims.size() != 2) continue;
        DenseMatrix m((int64_t)dims[0], (int64_t)dims[1]);
        m.v = std::move(v);
        ds.obsm[c] = std::move(m);
      } catch (const std::exception&) {
      }
    }
  }
  const CsrMatrix& C = ds.counts();
  if (C.nrows != ds.n_obs() || C.ncols != ds.n_vars()) throw Error(path + ": matrix shape does not match obs/var");
  return ds;
}

void write_h5ad(const Dataset& ds, const std::string& path) {
  H f(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT), H5Fclose);
  {
    H root(H5Gopen2(f, "/", H5P_DEFAULT), H5Gclose);
    encoding(root, "anndata", "0.1.0");
  }
  write_csr(f, "X", ds.expr());
  {
    H g = create_group(f, "layers");
    encoding(g, "dict", "0.1.0");
    for (auto& kv : ds.layers)
      if (kv.first != "data") write_csr(g, kv.first, kv.second);
  }
  write_frame(f, "obs", ds.obs);
  write_frame(f, "var", ds.var);
  {
    H g = create_group(f, "obsm");
    encoding(g, "dict", "0.1.0");
    for (auto& kv : ds.obsm) write_dense(g, kv.first, kv.second);
  }
  {
    H g = create_group(f, "varm");
    encoding(g, "dict", "0.1.0");
    for (auto& kv : ds.varm) write_dense(g, kv.first, kv.second);
  }
  {
    H g = create_group(f, "obsp");
    encoding(g, "dict", "0.1.0");
    for (auto& kv : ds.obsp) write_csr(g, kv.first, kv.second);
  }
  {
    H g = create_group(f, "varp");
    encoding(g, "dict", "0.1.0");
  }
  {
    H u = create_group(f, "uns");
    encoding(u, "dict", "0.1.0");
    if (ds.uns.count("pca_variance")) {
      H p = create_group(u, "pca");
      encoding(p, "dict", "0.1.0");
      auto& v = ds.uns.at("pca_variance");
      auto& r = ds.uns.at("pca_variance_ratio");
      write_numeric(p, "variance", v.data(), {(hsize_t)v.size()}, H5T_IEEE_F64LE);
      write_numeric(p, "variance_ratio", r.data(), {(hsize_t)r.size()}, H5T_IEEE_F64LE);
    }
    if (ds.obsp.count("connectivities")) {
      H nb = create_group(u, "neighbors");
      encoding(nb, "dict", "0.1.0");
      write_scalar_string(nb, "connectivities_key", "connectivities");
      write_scalar_string(nb, "distances_key", "distances");
      H pr = create_group(nb, "params");
      encoding(pr, "dict", "0.1.0");
      write_scalar_string(pr, "method", "umap");
      write_scalar_string(pr, "metric", "euclidean");
      if (ds.uns.count("neighbors_n_neighbors"))
        write_scalar_number(pr, "n_neighbors", ds.uns.at("neighbors_n_neighbors")[0]);
      if (ds.uns_str.count("neighbors_basis")) write_scalar_string(pr, "use_rep", ds.uns_str.at("neighbors_basis"));
    }
    H sg = create_group(u, "singular");
    encoding(sg, "dict", "0.1.0");
    for (auto& kv : ds.uns) {
      if (kv.first.rfind("pca_", 0) == 0) continue;
      write_numeric(sg, kv.first, kv.second.data(), {(hsize_t)kv.second.size()}, H5T_IEEE_F64LE);
    }
    for (auto& kv : ds.uns_str) write_scalar_string(sg, kv.first, kv.second);
  }
}

#endif

}  // namespace singular
