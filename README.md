# SINGULAR

Single-cell RNA-seq analysis in C++, porting the standard **Scanpy** and **Seurat** workflows,
with **CUDA GPU acceleration** for the heavy steps and automatic **CPU fallback**.

- One self-contained binary. The only optional dependencies are HDF5 (for .h5/.h5ad), zlib and CUDA.
  It runs on offline machines and secure research environments where installing R or Python packages is hard.
- Reads Cell Ranger output (MTX directory or `.h5`, including Flex per-sample outputs) and `.h5ad`.
  It writes `.h5ad` that opens directly in Scanpy, plus plain CSVs for R or anything else.
- Numerically equivalent to Scanpy on the same input (see [Validation](#validation)) and about 2.6× faster on CPU.

```bash
singular run sample1=run1/outs/filtered_feature_bc_matrix.h5 \
             sample2=run2/outs/filtered_feature_bc_matrix.h5 \
             -o results --batch-key sample --harmony --max-mt 5
```

## What is implemented

| Step | Scanpy | Seurat | SINGULAR | GPU |
|---|---|---|---|---|
| QC metrics | `pp.calculate_qc_metrics` | `PercentageFeatureSet` | `calculate_qc_metrics` | |
| Filtering | `pp.filter_cells/genes` | `subset`, `min.cells` | `filter_cells`, `filter_genes` | |
| Log-normalisation | `pp.normalize_total` + `log1p` | `NormalizeData` | `normalize` | |
| Pearson residuals (SCTransform-like) | `experimental.pp.normalize_pearson_residuals` | ≈ `SCTransform` v2 | `normalize_pearson_residuals` | ✅ |
| Variable genes | `pp.highly_variable_genes` (`seurat`, `cell_ranger`, `seurat_v3`, `pearson_residuals`) | `FindVariableFeatures` (`vst`) | `highly_variable_genes` (all four flavours, batch-aware v3/pearson) | ✅ (pearson) |
| Regress out + scale | `pp.regress_out` + `pp.scale` | `ScaleData(vars.to.regress)` | `scale` | ✅ |
| PCA | `pp.pca` (arpack / randomized) | `RunPCA` | `pca` (exact Gram+Lanczos, or randomized) | ✅ |
| Batch integration | `external.pp.harmony_integrate` | `RunHarmony` / `IntegrateLayers` | `harmony` | ✅ |
| Neighbours | `pp.neighbors` (UMAP connectivities) | `FindNeighbors` (SNN) | `neighbors` (both graphs) | ✅ (kNN) |
| Clustering | `tl.leiden`, `tl.louvain` | `FindClusters` | `leiden`, `louvain` | |
| UMAP | `tl.umap` | `RunUMAP` | `umap` | ✅ |
| Markers | `tl.rank_genes_groups` (wilcoxon, t-test) | `FindAllMarkers` | `rank_genes_groups` (both styles of output) | |
| Gene scores | `tl.score_genes`, `score_genes_cell_cycle` | `AddModuleScore`, `CellCycleScoring` | `score_genes`, `score_genes_cell_cycle` | |

Not yet ported: t-SNE, diffusion maps/PAGA, trajectory inference, Scrublet doublet detection,
full SCTransform regularised NB regression, CCA/RPCA integration, and plotting beyond a basic SVG UMAP.

## GPU acceleration and CPU fallback

GPU kernels are used where the arithmetic outweighs moving data to the GPU:

| Step | GPU work |
|---|---|
| PCA | Gram matrix / randomized SVD on cuBLAS |
| kNN | exact brute force: cuBLAS distance tiles + per-query top-k |
| UMAP | per-edge SGD with negative sampling (Hogwild, as in cuML) |
| Harmony | k-means init, soft clustering and MoE ridge correction (cuBLAS + kernels) |
| Scale / regress_out | least-squares residuals via GEMM, column moments, clipping |
| Pearson residuals | per-gene residual variance and dense residual matrix |

Each kernel is written once as a templated lambda (`src/kernels/*.hpp`) and instantiated
twice: with `CpuExec` (OpenMP + a blocked AVX GEMM) and with `CudaExec` (grid-stride
kernels + cuBLAS). The GPU therefore runs exactly the code that the CPU unit tests check.

The device is chosen per step (`--device auto|cpu|cuda`):

- `auto` (default) uses the GPU when SINGULAR was built with CUDA and a device is visible, and the CPU otherwise.
- `cuda` on a machine with no usable GPU prints one warning and continues on the CPU.
- If a GPU step fails at run time (for example, out of memory), that step is re-run on the CPU and the pipeline continues.
- `timings.tsv` records which backend ran each step and how long it took.

Without a GPU, kNN switches from exact brute force to NN-descent (the pynndescent algorithm)
above 20,000 cells. Clustering, QC, normalisation and markers always run on the CPU, where they take seconds.

## Building

Requirements: CMake ≥ 3.18, a C++17 compiler; optional HDF5 C library, zlib, OpenMP, CUDA ≥ 11.

```bash
git clone https://github.com/sourena-s/SINGULAR && cd SINGULAR
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release   # CUDA is used automatically if nvcc is found
cmake --build build -j
./build/singular info                            # shows backends, GPU, HDF5 support
ctest --test-dir build                           # unit tests
```

Options: `-DSINGULAR_CUDA=ON|OFF|AUTO`, `-DSINGULAR_WITH_HDF5=OFF`, `-DSINGULAR_WITH_BLAS=ON`
(use a system BLAS instead of the built-in GEMM), `-DSINGULAR_NATIVE=OFF` (portable binary),
`-DCMAKE_CUDA_ARCHITECTURES="80;86"`. On Ubuntu: `apt install libhdf5-dev zlib1g-dev`
(+ `nvidia-cuda-toolkit` for GPU).

## Command line

```text
singular run <input> [<input> ...] -o <outdir> [options]
singular info | simulate | bench
```

Inputs can be a 10x matrix directory, a Cell Ranger `.h5` or an `.h5ad`. If you give several
inputs, they are concatenated on their shared genes and `obs["sample"]` records the origin. Name
each input with `NAME=PATH`. Use `--obs-csv` to attach your own cell metadata (first column = barcode).

| Preset | `--preset scanpy` (default) | `--preset seurat` |
|---|---|---|
| HVG | `seurat` dispersion, 2000 | `seurat_v3` (vst), 2000 |
| Graph | kNN 15 → UMAP connectivities | kNN 20 → SNN (prune 1/15), 30 PCs |
| Clustering | Leiden, resolution 1.0 | Louvain, resolution 0.8, 10 starts |
| UMAP | min_dist 0.5 | own 30-NN cosine graph, min_dist 0.3 |
| Markers | Wilcoxon (no tie correction) | Wilcoxon with tie correction, min.pct 0.01, logFC 0.1 |

Common options: `--max-mt 5`, `--min-genes 200`, `--normalization pearson`, `--regress-out total_counts,pct_counts_mt`,
`--batch-key sample --harmony`, `--resolution 0.5`, `--cell-cycle`, `--threads 8`, `--seed 1`.
Run `singular --help` for all of them.

Outputs in `<outdir>`:

| File | Contents |
|---|---|
| `singular.h5ad` | everything (`X` = log-normalised, `layers/counts`, `obs`, `var`, `obsm` X_pca / X_pca_harmony / X_umap, `obsp` graphs, `uns/neighbors`); `sc.read_h5ad` works and Scanpy can carry on from it (`sc.tl.leiden`, `sc.pl.umap`, …) |
| `obs.csv` | per-cell QC, clusters, UMAP coordinates (easy to import into R: `read.csv`) |
| `var.csv` | per-gene statistics and HVG flags |
| `pca.csv`, `harmony.csv` | embeddings |
| `markers.csv` | one-vs-rest markers with Scanpy columns (`score`, `logfoldchange`, BH `pval_adj_bh`) and Seurat columns (`avg_log2FC`, `pct.1`, `pct.2`, Bonferroni `p_val_adj_bonferroni`) |
| `umap.svg` | UMAP coloured by cluster |
| `timings.tsv` | seconds per step and the backend used |

## Library use

```cpp
#include <singular/singular.hpp>
using namespace singular;

int main() {
  Context ctx;                      // ctx.device = Device::CUDA; ctx.seed = 1; ctx.threads = 8;
  Dataset ds = read_10x_h5("filtered_feature_bc_matrix.h5");

  calculate_qc_metrics(ds);
  CellFilter qc;
  qc.min_genes = 200;
  qc.max_pct_mt = 5;
  filter_cells(ds, qc, ctx);
  filter_genes(ds, 3, ctx);

  normalize(ds, NormalizeOptions{}, ctx);
  HvgOptions hvg;
  hvg.flavor = HvgFlavor::SeuratV3;
  highly_variable_genes(ds, hvg, ctx);
  scale(ds, ScaleOptions{}, ctx);
  pca(ds, PcaOptions{}, ctx);
  neighbors(ds, NeighborOptions{}, ctx);
  cluster(ds, ClusterOptions{}, ctx);   // Leiden, resolution 1
  umap(ds, UmapOptions{}, ctx);

  MarkerOptions mk;
  mk.groupby = "leiden";
  write_markers_csv(rank_genes_groups(ds, mk, ctx), "markers.csv");
  write_h5ad(ds, "out.h5ad");
}
```

Link against the `singular_lib` CMake target (`add_subdirectory(SINGULAR)` then
`target_link_libraries(app PRIVATE singular_lib)`).

## Validation

`scripts/compare_scanpy.py` runs the same workflow in Scanpy 1.12 and SINGULAR on one input
(by default, a simulated 6,000-cell × 4,000-gene dataset with 10 hierarchically related cell types) and compares each step:

| Check | Result |
|---|---|
| Highly variable genes (Jaccard) | **1.000** |
| PCA variance ratio, top 20 PCs (max relative error vs arpack) | **5×10⁻⁸** |
| PC scores, PCs 1–10 (\|correlation\|) | **1.000** |
| 15-NN graph overlap | **1.000** |
| UMAP connectivities differing by >10⁻³ | 4 of 144,456 entries (ties at the k-th neighbour) |
| Wilcoxon scores on the same groups (max abs difference) | **2×10⁻⁶** |
| Top-20 markers per cluster (overlap) | **1.000** |
| Leiden modularity on the same graph | 0.7586 (Scanpy, 5 seeds: 0.7561–0.7602) |
| Leiden ARI SINGULAR vs Scanpy | 0.90 (Scanpy vs itself across seeds: 0.86–0.90) |
| Wall time, full pipeline on 2 CPU cores | Scanpy 19.6 s, SINGULAR 7.4 s |

Larger run (CPU only, 2 cores): 50,000 cells × 2,000 genes, 3 batches, with Harmony, NN-descent kNN,
Leiden, UMAP and markers completes in **39 s** (`singular bench` prints a per-step CPU vs GPU table).

Leiden and Louvain are randomised algorithms, so different implementations, like different
seeds, give partitions of equal quality that differ in some cells.

Unit tests (`singular_tests`) cover the GEMM kernel, sparse operations, PCA against exact
eigendecomposition (including a pure-noise spectrum), kNN and NN-descent recall, UMAP graph properties
and `a`/`b` parameters, Leiden/Louvain on planted partitions, loess, Wilcoxon and Welch t-test
p-values against SciPy, Harmony batch mixing, and the full pipeline (ARI vs ground truth).
In CUDA builds they also compare GPU and CPU results when a GPU is present.

**GPU status:** the CUDA backend compiles (nvcc 12.0, sm_70/sm_80) and falls back
correctly on machines without a GPU, but it has not yet been run on GPU hardware. Run
`ctest` on a GPU machine: the `gpu_vs_cpu` test checks PCA, kNN and scaling against the CPU.

## Layout

```text
include/singular/   public API (dataset, preprocessing, embedding, cluster, markers, io, pipeline)
src/kernels/        templated kernels shared by CPU and GPU (PCA, kNN, UMAP, Harmony, scaling, Pearson)
src/exec/           execution policies: cpu_exec.hpp (OpenMP), cuda_exec.cuh (CUDA/cuBLAS)
src/linalg/         blocked SGEMM, small dense solvers, Lanczos
cuda/               CUDA instantiation of the kernels
tools/              command-line interface
tests/, scripts/    unit tests, Scanpy comparison
```
