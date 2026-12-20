// singular command-line interface.
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>

#include "linalg/gemm.hpp"
#include "singular/singular.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace singular;

namespace {

const char* USAGE = R"(singular )" SINGULAR_VERSION R"( - single-cell RNA-seq analysis (Scanpy/Seurat workflows in C++, CUDA optional)

Usage:
  singular run <input> [<input> ...] -o <outdir> [options]
  singular info
  singular simulate -o <outdir> [--n-cells N] [--n-genes G] [--n-clusters K] [--n-batches B] [--seed S]
  singular bench [--n-cells N] [--n-genes G] [--device auto|cpu|cuda]

Inputs: a 10x matrix directory, a Cell Ranger .h5 or an .h5ad file. Several inputs are
concatenated (shared genes); name them with NAME=PATH, e.g. donor1=run1/filtered_feature_bc_matrix.h5.
obs["sample"] records the input of each cell.

General:
  --preset scanpy|seurat     default parameter set (default scanpy)
  --device auto|cpu|cuda     where GPU-capable steps run (default auto)
  --threads N                CPU threads (default: all)
  --seed S                   random seed (default 0)
  --obs-csv FILE             merge cell metadata (first column = barcode)
  --quiet / --verbose

QC:          --min-genes N (200) --max-genes N --min-counts X --max-counts X --max-mt PCT --min-cells N (3)
Normalise:   --normalization log|pearson (log) --target-sum X (1e4; 0 = median)
Features:    --hvg-flavor seurat|cell_ranger|seurat_v3|pearson_residuals --n-top-genes N (2000)
Scaling:     --regress-out col1,col2 --scale-max X (10)
Reduction:   --n-pcs N (50) --batch-key COL --harmony
Graph:       --n-neighbors N --neighbor-pcs N --metric euclidean|cosine
Clustering:  --cluster leiden|louvain --resolution R
UMAP:        --min-dist D --umap-epochs N
Markers:     --de-method wilcoxon|t-test|t-test_overestim_var --n-markers N (100) --no-markers
Extras:      --cell-cycle (S/G2M scores with Seurat's human gene lists)
Output:      --no-h5ad --no-svg

Writes to <outdir>: singular.h5ad (open with scanpy.read_h5ad), obs.csv, var.csv, pca.csv,
markers.csv, umap.svg, timings.tsv.
)";

struct Args {
  std::vector<std::string> pos;
  std::map<std::string, std::string> kv;
  bool has(const std::string& k) const { return kv.count(k) > 0; }
  std::string get(const std::string& k, const std::string& d = "") const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  double num(const std::string& k, double d) const { return has(k) ? std::stod(get(k)) : d; }
};

const std::vector<std::string> FLAGS = {"--harmony", "--no-markers", "--cell-cycle", "--no-h5ad", "--no-svg",
                                        "--quiet",   "--verbose",    "--help",       "-h"};

Args parse(int argc, char** argv, int start) {
  Args a;
  for (int i = start; i < argc; ++i) {
    std::string s = argv[i];
    if (s.size() > 1 && s[0] == '-') {
      if (std::find(FLAGS.begin(), FLAGS.end(), s) != FLAGS.end()) {
        a.kv[s] = "1";
      } else {
        if (i + 1 >= argc) throw Error("option " + s + " needs a value");
        a.kv[s] = argv[++i];
      }
    } else {
      a.pos.push_back(s);
    }
  }
  return a;
}

std::vector<std::string> split(const std::string& s, char c) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, c))
    if (!t.empty()) out.push_back(t);
  return out;
}

void mkdirs(const std::string& p) {
  std::string cur;
  for (auto& part : split(p, '/')) {
    cur += (cur.empty() && p[0] != '/') ? part : "/" + part;
    mkdir(cur.c_str(), 0755);
  }
}

void setup_context(Context& ctx, const Args& a) {
  ctx.device = parse_device(a.get("--device", "auto"));
  ctx.threads = (int)a.num("--threads", 0);
  ctx.seed = (uint64_t)a.num("--seed", 0);
  ctx.verbose = a.has("--quiet") ? 0 : (a.has("--verbose") ? 2 : 1);
  ctx.apply_threads();
}

void merge_obs_csv(Dataset& ds, const std::string& path) {
  std::ifstream f(path);
  if (!f) throw Error("cannot read " + path);
  std::string line;
  std::getline(f, line);
  auto header = split(line, ',');
  std::map<std::string, std::vector<std::string>> rows;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    auto v = split(line, ',');
    if (!v.empty()) rows[v[0]] = v;
  }
  for (size_t c = 1; c < header.size(); ++c) {
    std::vector<std::string> col;
    size_t matched = 0;
    for (auto& bc : ds.obs.index) {
      auto it = rows.find(bc);
      if (it != rows.end() && c < it->second.size()) {
        col.push_back(it->second[c]);
        ++matched;
      } else {
        col.push_back("NA");
      }
    }
    if (matched == 0) throw Error(path + ": no barcodes match the data");
    ds.obs.set_strings(header[c], col);
    std::vector<std::string> lv;
    std::vector<int32_t> codes = ds.obs.codes_of(header[c], &lv);
    bool numeric = true;
    for (auto& l : lv) {
      char* e;
      std::strtod(l.c_str(), &e);
      if (*e != 0 && l != "NA") numeric = false;
    }
    if (!numeric) ds.obs.set_categorical(header[c], codes, lv);
  }
}

void write_timings(const Context& ctx, const std::string& path) {
  std::ofstream f(path);
  f << "step\tbackend\tseconds\n";
  for (auto& t : ctx.timings) f << t.step << '\t' << t.backend << '\t' << t.seconds << '\n';
}

int cmd_info() {
  GpuInfo g = gpu_info();
  std::cout << "singular " << SINGULAR_VERSION << "\n";
  std::cout << "  CUDA backend : " << (g.compiled ? "built" : "not built") << "\n";
  if (g.compiled) {
    std::cout << "  GPU devices  : " << g.device_count << "\n";
    if (g.device_count > 0)
      std::cout << "  GPU 0        : " << g.name << " (" << g.total_memory / (1024 * 1024) << " MiB)\n";
    else
      std::cout << "  GPU status   : " << g.error << "\n";
  }
#ifdef _OPENMP
  std::cout << "  CPU threads  : " << omp_get_max_threads() << " (OpenMP)\n";
#else
  std::cout << "  CPU threads  : 1 (built without OpenMP)\n";
#endif
  std::cout << "  CPU GEMM     : " << (linalg::using_system_blas() ? "system BLAS" : "built-in blocked kernel") << "\n";
  std::cout << "  HDF5 (.h5ad) : " << (hdf5_supported() ? "yes" : "no") << "\n";
  std::cout << "  gzip         : " << (gzip_supported() ? "yes" : "no") << "\n";
  return 0;
}

int cmd_run(const Args& a) {
  if (a.pos.empty() || !a.has("-o")) {
    std::cerr << USAGE;
    return 2;
  }
  Context ctx;
  setup_context(ctx, a);
  const std::string out = a.get("-o");
  mkdirs(out);

  std::vector<Dataset> parts;
  std::vector<std::string> names;
  for (size_t i = 0; i < a.pos.size(); ++i) {
    std::string p = a.pos[i], name = "s" + std::to_string(i + 1);
    auto eq = p.find('=');
    if (eq != std::string::npos && eq > 0 && p.find('/') > eq) {
      name = p.substr(0, eq);
      p = p.substr(eq + 1);
    }
    ctx.log("reading " + p);
    parts.push_back(read_auto(p));
    names.push_back(name);
  }
  Dataset ds = parts.size() == 1 ? std::move(parts[0]) : concatenate(parts, names);
  if (a.has("--obs-csv")) merge_obs_csv(ds, a.get("--obs-csv"));

  PipelineConfig c;
  c.preset = a.get("--preset", "scanpy");
  c.min_genes = (int64_t)a.num("--min-genes", 200);
  c.max_genes = (int64_t)a.num("--max-genes", -1);
  c.min_counts = a.num("--min-counts", 0);
  c.max_counts = a.num("--max-counts", -1);
  c.max_pct_mt = a.num("--max-mt", -1);
  c.min_cells = (int64_t)a.num("--min-cells", 3);
  c.normalization = a.get("--normalization", "log");
  c.target_sum = a.num("--target-sum", 1e4);
  c.hvg_flavor = a.get("--hvg-flavor", "");
  c.n_top_genes = (int)a.num("--n-top-genes", 2000);
  c.regress_out = split(a.get("--regress-out", ""), ',');
  c.scale_max = (float)a.num("--scale-max", 10);
  c.n_pcs = (int)a.num("--n-pcs", 50);
  c.batch_key = a.get("--batch-key", "");
  c.harmony = a.has("--harmony");
  c.n_neighbors = (int)a.num("--n-neighbors", -1);
  c.neighbor_pcs = (int)a.num("--neighbor-pcs", -1);
  c.metric = a.get("--metric", "euclidean");
  c.cluster_algorithm = a.get("--cluster", "");
  c.resolution = a.num("--resolution", -1);
  c.min_dist = (float)a.num("--min-dist", -1);
  c.umap_epochs = (int)a.num("--umap-epochs", 0);
  c.markers = !a.has("--no-markers");
  c.de_method = a.get("--de-method", "wilcoxon");
  c.n_marker_genes = (int)a.num("--n-markers", 100);
  c.cell_cycle = a.has("--cell-cycle");

  auto t0 = std::chrono::steady_clock::now();
  std::vector<MarkerRow> markers = run_pipeline(ds, c, ctx);
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  const PipelineConfig rc = resolve_preset(c);
  const std::string ckey = rc.preset == "seurat" ? "seurat_clusters" : rc.cluster_algorithm;
  if (!a.has("--no-h5ad")) {
    if (hdf5_supported()) {
      write_h5ad(ds, out + "/singular.h5ad");
    } else {
      ctx.warn("built without HDF5: skipping singular.h5ad");
    }
  }
  write_obs_csv(ds, out + "/obs.csv");
  write_var_csv(ds, out + "/var.csv");
  write_dense_csv(ds.obsm.at("X_pca"), ds.obs.index, "PC", out + "/pca.csv");
  if (ds.obsm.count("X_pca_harmony")) write_dense_csv(ds.obsm.at("X_pca_harmony"), ds.obs.index, "harmony_", out + "/harmony.csv");
  if (!markers.empty()) write_markers_csv(markers, out + "/markers.csv");
  if (!a.has("--no-svg")) write_embedding_svg(ds, "X_umap", ckey, out + "/umap.svg");
  write_timings(ctx, out + "/timings.tsv");
  ctx.log("done in " + std::to_string(secs) + " s; results in " + out);
  return 0;
}

int cmd_simulate(const Args& a) {
  if (!a.has("-o")) {
    std::cerr << USAGE;
    return 2;
  }
  SimulationOptions o;
  o.n_cells = (int64_t)a.num("--n-cells", 5000);
  o.n_genes = (int64_t)a.num("--n-genes", 2000);
  o.n_clusters = (int)a.num("--n-clusters", 8);
  o.n_batches = (int)a.num("--n-batches", 1);
  o.batch_strength = a.num("--batch-strength", 0.3);
  o.seed = (uint64_t)a.num("--seed", 0);
  Dataset ds = simulate_counts(o);
  const std::string out = a.get("-o");
  mkdirs(out);
  write_mtx(ds.counts(), out + "/matrix.mtx");
  {
    std::ofstream f(out + "/features.tsv");
    for (int64_t j = 0; j < ds.n_vars(); ++j)
      f << ds.var.get("gene_ids").as_string((size_t)j) << '\t' << ds.var.index[(size_t)j] << "\tGene Expression\n";
  }
  {
    std::ofstream f(out + "/barcodes.tsv");
    for (auto& b : ds.obs.index) f << b << '\n';
  }
  {
    std::ofstream f(out + "/truth.csv");
    f << "barcode,true_cluster,batch\n";
    for (int64_t i = 0; i < ds.n_obs(); ++i)
      f << ds.obs.index[(size_t)i] << ',' << ds.obs.get("true_cluster").as_string((size_t)i) << ','
        << ds.obs.get("batch").as_string((size_t)i) << '\n';
  }
  std::cerr << "wrote " << ds.n_obs() << " cells x " << ds.n_vars() << " genes to " << out << "\n";
  return 0;
}

int cmd_bench(const Args& a) {
  SimulationOptions o;
  o.n_cells = (int64_t)a.num("--n-cells", 20000);
  o.n_genes = (int64_t)a.num("--n-genes", 5000);
  o.n_clusters = 10;
  o.n_batches = 2;
  std::cerr << "simulating " << o.n_cells << " cells x " << o.n_genes << " genes...\n";
  Dataset base = simulate_counts(o);
  std::vector<Device> devices;
  Device req = parse_device(a.get("--device", "auto"));
  if (req == Device::Auto) {
    devices.push_back(Device::CPU);
    if (gpu_info().device_count > 0) devices.push_back(Device::CUDA);
  } else {
    devices.push_back(req);
  }
  std::map<std::string, std::map<std::string, double>> table;
  std::vector<std::string> order;
  for (Device d : devices) {
    Dataset ds = base;
    Context ctx;
    ctx.device = d;
    ctx.verbose = 0;
    ctx.threads = (int)a.num("--threads", 0);
    ctx.apply_threads();
    PipelineConfig c;
    c.batch_key = "batch";
    c.harmony = true;
    c.markers = true;
    run_pipeline(ds, c, ctx);
    for (auto& t : ctx.timings) {
      if (!table.count(t.step)) order.push_back(t.step);
      table[t.step][device_name(d)] += t.seconds;
    }
  }
  std::cout << "step";
  for (Device d : devices) std::cout << '\t' << device_name(d);
  std::cout << '\n';
  for (auto& s : order) {
    std::cout << s;
    for (Device d : devices) std::cout << '\t' << table[s][device_name(d)];
    std::cout << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << USAGE;
    return 2;
  }
  std::string cmd = argv[1];
  try {
    if (cmd == "--help" || cmd == "-h" || cmd == "help") {
      std::cout << USAGE;
      return 0;
    }
    if (cmd == "--version") {
      std::cout << SINGULAR_VERSION << "\n";
      return 0;
    }
    Args a = parse(argc, argv, 2);
    if (a.has("--help") || a.has("-h")) {
      std::cout << USAGE;
      return 0;
    }
    if (cmd == "run") return cmd_run(a);
    if (cmd == "info") return cmd_info();
    if (cmd == "simulate") return cmd_simulate(a);
    if (cmd == "bench") return cmd_bench(a);
    std::cerr << "unknown command '" << cmd << "'\n\n" << USAGE;
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
