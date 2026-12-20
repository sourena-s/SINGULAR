// Text formats: Matrix Market, TSV, CSV, SVG.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <sys/stat.h>

#include "singular/io.hpp"

#ifdef SINGULAR_HAVE_ZLIB
#include <zlib.h>
#endif

namespace singular {

bool gzip_supported() {
#ifdef SINGULAR_HAVE_ZLIB
  return true;
#else
  return false;
#endif
}

namespace {

bool exists(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0;
}
bool is_dir(const std::string& p) {
  struct stat st;
  return stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}
bool ends_with(const std::string& s, const std::string& e) {
  return s.size() >= e.size() && s.compare(s.size() - e.size(), e.size(), e) == 0;
}

// Line reader for plain or gzip files.
class LineReader {
 public:
  explicit LineReader(const std::string& path) {
#ifdef SINGULAR_HAVE_ZLIB
    gz_ = gzopen(path.c_str(), "rb");
    if (!gz_) throw Error("cannot open " + path);
    gzbuffer(gz_, 1 << 20);
#else
    if (ends_with(path, ".gz")) throw Error("built without zlib; cannot read " + path + " (gunzip it first)");
    f_ = std::fopen(path.c_str(), "rb");
    if (!f_) throw Error("cannot open " + path);
#endif
    buf_.resize(1 << 16);
  }
  ~LineReader() {
#ifdef SINGULAR_HAVE_ZLIB
    if (gz_) gzclose(gz_);
#else
    if (f_) std::fclose(f_);
#endif
  }
  bool next(std::string& line) {
    line.clear();
    for (;;) {
#ifdef SINGULAR_HAVE_ZLIB
      char* r = gzgets(gz_, buf_.data(), (int)buf_.size());
#else
      char* r = std::fgets(buf_.data(), (int)buf_.size(), f_);
#endif
      if (!r) return !line.empty();
      size_t len = std::strlen(r);
      line.append(r, len);
      if (len > 0 && r[len - 1] == '\n') {
        line.pop_back();
        if (!line.empty() && line.back() == '\r') line.pop_back();
        return true;
      }
    }
  }

 private:
#ifdef SINGULAR_HAVE_ZLIB
  gzFile gz_ = nullptr;
#else
  FILE* f_ = nullptr;
#endif
  std::vector<char> buf_;
};

std::vector<std::vector<std::string>> read_tsv(const std::string& path) {
  LineReader r(path);
  std::vector<std::vector<std::string>> rows;
  std::string line;
  while (r.next(line)) {
    if (line.empty()) continue;
    std::vector<std::string> f;
    size_t s = 0;
    for (;;) {
      size_t t = line.find('\t', s);
      f.push_back(line.substr(s, t == std::string::npos ? std::string::npos : t - s));
      if (t == std::string::npos) break;
      s = t + 1;
    }
    rows.push_back(std::move(f));
  }
  return rows;
}

std::string find_file(const std::string& dir, std::initializer_list<const char*> names) {
  for (const char* n : names) {
    std::string p = dir + "/" + n;
    if (exists(p)) return p;
    if (exists(p + ".gz")) return p + ".gz";
  }
  return "";
}

std::string csv_escape(const std::string& s) {
  if (s.find_first_of(",\"\n") == std::string::npos) return s;
  std::string o = "\"";
  for (char c : s) {
    if (c == '"') o += '"';
    o += c;
  }
  return o + "\"";
}

}  // namespace

Dataset read_10x_mtx(const std::string& dir, const ReadOptions& opt) {
  std::string mtx = find_file(dir, {"matrix.mtx"});
  std::string feat = find_file(dir, {"features.tsv", "genes.tsv"});
  std::string bc = find_file(dir, {"barcodes.tsv"});
  if (mtx.empty() || feat.empty() || bc.empty())
    throw Error("'" + dir + "' is not a 10x matrix directory (need matrix.mtx, features.tsv/genes.tsv, barcodes.tsv)");
  auto frows = read_tsv(feat);
  auto brows = read_tsv(bc);
  LineReader r(mtx);
  std::string line;
  bool pattern = false, integer = false;
  int64_t nr = -1, nc = -1, nnz = -1;
  while (r.next(line)) {
    if (line.rfind("%%MatrixMarket", 0) == 0) {
      pattern = line.find("pattern") != std::string::npos;
      integer = line.find("integer") != std::string::npos;
      (void)integer;
      continue;
    }
    if (line.empty() || line[0] == '%') continue;
    std::istringstream is(line);
    is >> nr >> nc >> nnz;
    break;
  }
  if (nr < 0) throw Error("bad Matrix Market header in " + mtx);
  if ((int64_t)frows.size() != nr || (int64_t)brows.size() != nc)
    throw Error("matrix dimensions do not match features/barcodes in " + dir);
  // Entries are gene (row) x cell (col); build cells x genes CSR.
  std::vector<int64_t> cnt((size_t)nc + 1, 0);
  std::vector<int32_t> gi;
  std::vector<int32_t> ci;
  std::vector<float> vv;
  gi.reserve((size_t)nnz);
  ci.reserve((size_t)nnz);
  vv.reserve((size_t)nnz);
  while (r.next(line)) {
    if (line.empty()) continue;
    char* p = &line[0];
    char* e;
    long g = std::strtol(p, &e, 10);
    long c = std::strtol(e, &e, 10);
    double v = pattern ? 1.0 : std::strtod(e, &e);
    if (g < 1 || c < 1 || g > nr || c > nc) throw Error("entry out of range in " + mtx);
    gi.push_back((int32_t)(g - 1));
    ci.push_back((int32_t)(c - 1));
    vv.push_back((float)v);
    cnt[(size_t)c]++;
  }
  CsrMatrix X(nc, nr);
  for (int64_t i = 0; i < nc; ++i) cnt[(size_t)i + 1] += cnt[(size_t)i];
  X.indptr = cnt;
  X.indices.resize(gi.size());
  X.data.resize(gi.size());
  std::vector<int64_t> pos(cnt.begin(), cnt.end() - 1);
  for (size_t t = 0; t < gi.size(); ++t) {
    int64_t d = pos[(size_t)ci[t]]++;
    X.indices[(size_t)d] = gi[t];
    X.data[(size_t)d] = vv[t];
  }
  X.sort_indices();

  Dataset ds;
  std::vector<std::string> ids, names, types;
  for (auto& f : frows) {
    ids.push_back(f[0]);
    names.push_back(f.size() > 1 ? f[1] : f[0]);
    types.push_back(f.size() > 2 ? f[2] : "Gene Expression");
  }
  std::vector<int64_t> keep;
  for (size_t j = 0; j < types.size(); ++j)
    if (!opt.gex_only || types[j] == "Gene Expression") keep.push_back((int64_t)j);
  for (auto& b : brows) ds.obs.index.push_back(b[0]);
  ds.var.index = opt.var_names == "gene_ids" ? ids : names;
  ds.layers["counts"] = std::move(X);
  ds.var.set_strings("gene_ids", ids);
  ds.var.set_strings("feature_types", types);
  if (opt.var_names == "gene_ids") ds.var.set_strings("gene_symbols", names);
  if (keep.size() != types.size()) ds.subset_vars(keep);
  make_unique(ds.var.index);
  return ds;
}

Dataset read_auto(const std::string& path, const ReadOptions& opt) {
  if (is_dir(path)) return read_10x_mtx(path, opt);
  if (ends_with(path, ".h5ad")) return read_h5ad(path, opt);
  if (ends_with(path, ".h5")) return read_10x_h5(path, opt);
  if (ends_with(path, ".mtx") || ends_with(path, ".mtx.gz")) {
    std::string d = path.substr(0, path.find_last_of('/'));
    return read_10x_mtx(d.empty() ? "." : d, opt);
  }
  throw Error("cannot tell the format of '" + path + "' (expected a 10x directory, .h5 or .h5ad)");
}

void write_mtx(const CsrMatrix& m, const std::string& path) {
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f << "%%MatrixMarket matrix coordinate real general\n";
  f << m.ncols << ' ' << m.nrows << ' ' << m.nnz() << '\n';
  f.precision(9);
  for (int64_t i = 0; i < m.nrows; ++i)
    for (int64_t p = m.indptr[(size_t)i]; p < m.indptr[(size_t)i + 1]; ++p)
      f << m.indices[(size_t)p] + 1 << ' ' << i + 1 << ' ' << m.data[(size_t)p] << '\n';
}

void write_obs_csv(const Dataset& ds, const std::string& path, bool with_embeddings) {
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f.precision(8);
  f << "barcode";
  for (auto& c : ds.obs.columns) f << ',' << csv_escape(c.first);
  std::vector<std::pair<std::string, const DenseMatrix*>> emb;
  if (with_embeddings)
    for (auto& kv : ds.obsm)
      if (kv.first == "X_umap" || kv.first == "X_tsne") emb.emplace_back(kv.first, &kv.second);
  for (auto& e : emb)
    for (int64_t j = 0; j < e.second->ncols; ++j) f << ',' << e.first.substr(2) << '_' << j + 1;
  f << '\n';
  for (int64_t i = 0; i < ds.n_obs(); ++i) {
    f << csv_escape(ds.obs.index[(size_t)i]);
    for (auto& c : ds.obs.columns) f << ',' << csv_escape(c.second.as_string((size_t)i));
    for (auto& e : emb)
      for (int64_t j = 0; j < e.second->ncols; ++j) f << ',' << (*e.second)(i, j);
    f << '\n';
  }
}

void write_var_csv(const Dataset& ds, const std::string& path) {
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f.precision(8);
  f << "gene";
  for (auto& c : ds.var.columns) f << ',' << csv_escape(c.first);
  f << '\n';
  for (int64_t j = 0; j < ds.n_vars(); ++j) {
    f << csv_escape(ds.var.index[(size_t)j]);
    for (auto& c : ds.var.columns) f << ',' << csv_escape(c.second.as_string((size_t)j));
    f << '\n';
  }
}

void write_dense_csv(const DenseMatrix& m, const std::vector<std::string>& rownames, const std::string& prefix,
                     const std::string& path) {
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f.precision(8);
  f << "id";
  for (int64_t j = 0; j < m.ncols; ++j) f << ',' << prefix << j + 1;
  f << '\n';
  for (int64_t i = 0; i < m.nrows; ++i) {
    f << csv_escape(i < (int64_t)rownames.size() ? rownames[(size_t)i] : std::to_string(i));
    for (int64_t j = 0; j < m.ncols; ++j) f << ',' << m(i, j);
    f << '\n';
  }
}

void write_embedding_svg(const Dataset& ds, const std::string& basis, const std::string& color_key,
                         const std::string& path, int size) {
  auto it = ds.obsm.find(basis);
  if (it == ds.obsm.end() || it->second.ncols < 2) throw Error("svg: obsm['" + basis + "'] missing or not 2-D");
  const DenseMatrix& E = it->second;
  std::vector<std::string> levels;
  std::vector<int32_t> codes;
  std::vector<double> numeric;
  bool categorical = true;
  if (!color_key.empty() && ds.obs.has(color_key)) {
    const Column& c = ds.obs.get(color_key);
    if (c.kind == Column::Kind::Numeric) {
      categorical = false;
      numeric = c.num;
    } else {
      codes = ds.obs.codes_of(color_key, &levels);
    }
  }
  static const char* pal[] = {"#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2",
                              "#7f7f7f", "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896",
                              "#c5b0d5", "#c49c94", "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"};
  float x0 = 3e38f, x1 = -3e38f, y0 = 3e38f, y1 = -3e38f;
  for (int64_t i = 0; i < E.nrows; ++i) {
    x0 = std::min(x0, E(i, 0));
    x1 = std::max(x1, E(i, 0));
    y0 = std::min(y0, E(i, 1));
    y1 = std::max(y1, E(i, 1));
  }
  const int legend = categorical && !levels.empty() ? 160 : 0;
  const double pad = 20, W = size, H = size;
  const double r = std::max(0.6, std::min(3.0, 1200.0 / std::sqrt((double)std::max<int64_t>(1, E.nrows))));
  double vmin = 0, vmax = 1;
  if (!categorical) {
    vmin = *std::min_element(numeric.begin(), numeric.end());
    vmax = *std::max_element(numeric.begin(), numeric.end());
  }
  std::ofstream f(path);
  if (!f) throw Error("cannot write " + path);
  f << "<svg xmlns='http://www.w3.org/2000/svg' width='" << W + legend << "' height='" << H << "' viewBox='0 0 "
    << W + legend << ' ' << H << "'>\n<rect width='100%' height='100%' fill='white'/>\n";
  f << "<text x='" << pad << "' y='16' font-family='sans-serif' font-size='13'>" << basis
    << (color_key.empty() ? "" : " - " + color_key) << "</text>\n";
  f.precision(5);
  for (int64_t i = 0; i < E.nrows; ++i) {
    double x = pad + (E(i, 0) - x0) / std::max(1e-12f, x1 - x0) * (W - 2 * pad);
    double y = H - pad - (E(i, 1) - y0) / std::max(1e-12f, y1 - y0) * (H - 2 * pad);
    std::string col = "#555";
    if (categorical && !codes.empty() && codes[(size_t)i] >= 0) {
      col = pal[codes[(size_t)i] % 20];
    } else if (!categorical) {
      double t = vmax > vmin ? (numeric[(size_t)i] - vmin) / (vmax - vmin) : 0;
      int R = (int)(68 + t * (253 - 68)), G = (int)(1 + t * (231 - 1)), B = (int)(84 + t * (37 - 84));
      char buf[16];
      std::snprintf(buf, sizeof buf, "#%02x%02x%02x", R, G, B);
      col = buf;
    }
    f << "<circle cx='" << x << "' cy='" << y << "' r='" << r << "' fill='" << col << "' fill-opacity='0.8'/>\n";
  }
  for (size_t l = 0; l < levels.size() && legend; ++l) {
    double y = 40 + 18.0 * (double)l;
    f << "<circle cx='" << W + 12 << "' cy='" << y - 4 << "' r='5' fill='" << pal[l % 20] << "'/>"
      << "<text x='" << W + 22 << "' y='" << y << "' font-family='sans-serif' font-size='12'>" << levels[l]
      << "</text>\n";
  }
  f << "</svg>\n";
}

}  // namespace singular
