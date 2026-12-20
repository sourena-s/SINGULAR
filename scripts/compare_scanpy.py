#!/usr/bin/env python3
"""Run the same workflow in Scanpy and SINGULAR on one dataset and compare every step.

usage: compare_scanpy.py [--input 10x_dir_or_h5] [--singular build/singular] [--out cmp_out]
Without --input a negative-binomial dataset with known clusters is simulated.
"""
import argparse
import gzip
import shutil
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmwrite
from sklearn.metrics import adjusted_rand_score as ari


def simulate(path, n_cells=6000, n_genes=4000, n_types=10, seed=0):
    """Hierarchical clusters (some pairs of types are close) with NB noise."""
    rng = np.random.default_rng(seed)
    base = rng.lognormal(0, 1.2, n_genes)
    base[:13] = base.mean() * 3  # MT- genes
    base /= base.sum()
    parent = rng.integers(0, n_types // 2, n_types)
    pfold = np.ones((n_types // 2, n_genes))
    for p in range(n_types // 2):
        idx = rng.choice(np.arange(13, n_genes), int(0.04 * n_genes), replace=False)
        pfold[p, idx] = np.exp(np.abs(rng.normal(1.0, 0.5, idx.size)))
    fold = np.ones((n_types, n_genes))
    for t in range(n_types):
        fold[t] = pfold[parent[t]]
        idx = rng.choice(np.arange(13, n_genes), int(0.015 * n_genes), replace=False)
        fold[t, idx] *= np.exp(np.abs(rng.normal(0.7, 0.3, idx.size)))
    types = rng.integers(0, n_types, n_cells)
    lib = rng.lognormal(np.log(2500), 0.5, n_cells)
    mu = lib[:, None] * base[None, :] * fold[types]
    disp = 0.15
    lam = rng.gamma(1 / disp, mu * disp)
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float32))
    os.makedirs(path, exist_ok=True)
    mmwrite(os.path.join(path, "matrix.mtx"), X.T.tocoo(), field="integer")
    genes = [f"MT-G{j}" if j < 13 else f"GENE{j}" for j in range(n_genes)]
    pd.DataFrame({"id": [f"ENSG{100000 + j}" for j in range(n_genes)], "name": genes,
                  "type": "Gene Expression"}).to_csv(os.path.join(path, "features.tsv"), sep="\t", header=False,
                                                     index=False)
    bc = [f"CELL{i}-1" for i in range(n_cells)]
    pd.Series(bc).to_csv(os.path.join(path, "barcodes.tsv"), header=False, index=False)
    for name in ("matrix.mtx", "features.tsv", "barcodes.tsv"):  # scanpy expects gzipped v3 files
        with open(os.path.join(path, name), "rb") as fi, gzip.open(os.path.join(path, name + ".gz"), "wb") as fo:
            shutil.copyfileobj(fi, fo)
        os.remove(os.path.join(path, name))
    return pd.Series(types, index=bc, name="truth")


def knn_overlap(D1, D2):
    D1, D2 = D1.tocsr(), D2.tocsr()
    tot = 0.0
    for i in range(D1.shape[0]):
        a = set(D1.indices[D1.indptr[i]:D1.indptr[i + 1]])
        b = set(D2.indices[D2.indptr[i]:D2.indptr[i + 1]])
        tot += len(a & b) / max(1, len(a))
    return tot / D1.shape[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--singular", default="build/singular")
    ap.add_argument("--out", default="cmp_out")
    ap.add_argument("--threads", default="0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    truth = None
    inp = args.input
    if inp is None:
        inp = os.path.join(args.out, "sim10x")
        truth = simulate(inp)

    res = {}
    # ---------------- Scanpy
    t0 = time.time()
    ad = sc.read_10x_mtx(inp) if os.path.isdir(inp) else sc.read_10x_h5(inp)
    ad.var_names_make_unique()
    sc.pp.filter_cells(ad, min_genes=200)
    sc.pp.filter_genes(ad, min_cells=3)
    ad.layers["counts"] = ad.X.copy()
    sc.pp.normalize_total(ad, target_sum=1e4)
    sc.pp.log1p(ad)
    sc.pp.highly_variable_genes(ad, flavor="seurat", n_top_genes=2000)
    hv_sc = set(ad.var_names[ad.var.highly_variable])
    ad.raw = ad
    adh = ad[:, ad.var.highly_variable].copy()
    sc.pp.scale(adh, max_value=10)
    sc.pp.pca(adh, n_comps=50, svd_solver="arpack")
    sc.pp.neighbors(adh, n_neighbors=15)
    sc.tl.leiden(adh, resolution=1.0, flavor="igraph", n_iterations=2, directed=False, random_state=0)
    sc.tl.umap(adh)
    t_scanpy = time.time() - t0
    res["scanpy_seconds"] = round(t_scanpy, 2)

    # ---------------- SINGULAR
    t0 = time.time()
    cmd = [args.singular, "run", inp, "-o", os.path.join(args.out, "singular"), "--preset", "scanpy",
           "--n-top-genes", "2000", "--n-pcs", "50", "--n-neighbors", "15", "--resolution", "1.0",
           "--device", "cpu", "--n-markers", "0", "--quiet"]
    if args.threads != "0":
        cmd += ["--threads", args.threads]
    subprocess.run(cmd, check=True)
    res["singular_seconds"] = round(time.time() - t0, 2)
    sg = sc.read_h5ad(os.path.join(args.out, "singular", "singular.h5ad"))
    timings = pd.read_csv(os.path.join(args.out, "singular", "timings.tsv"), sep="\t")
    res["singular_step_seconds"] = dict(zip(timings.step, timings.seconds.round(3)))

    # ---------------- Compare
    common = adh.obs_names.intersection(sg.obs_names)
    res["cells_scanpy"], res["cells_singular"] = int(adh.n_obs), int(sg.n_obs)
    hv_sg = set(sg.var_names[sg.var.highly_variable.astype(bool)])
    res["hvg_jaccard"] = round(len(hv_sc & hv_sg) / len(hv_sc | hv_sg), 4)
    vr_sc = adh.uns["pca"]["variance_ratio"]
    vr_sg = sg.uns["pca"]["variance_ratio"]
    res["pca_variance_ratio_max_rel_err_top20"] = float(np.max(np.abs(vr_sg[:20] - vr_sc[:20]) / vr_sc[:20]))
    P1 = adh[common].obsm["X_pca"]
    P2 = sg[common].obsm["X_pca"]
    res["pca_abs_corr_top10"] = [round(abs(float(np.corrcoef(P1[:, j], P2[:, j])[0, 1])), 4) for j in range(10)]
    res["knn_overlap"] = round(knn_overlap(adh[common].obsp["distances"], sg[common].obsp["distances"]), 4)
    l_sc = adh.obs.loc[common, "leiden"].astype(int).values
    l_sg = sg.obs.loc[common, "leiden"].astype(int).values
    res["n_clusters_scanpy"], res["n_clusters_singular"] = int(l_sc.max() + 1), int(l_sg.max() + 1)
    res["ari_leiden_scanpy_vs_singular"] = round(ari(l_sc, l_sg), 4)
    if truth is not None:
        t = truth.loc[common].values
        res["ari_truth_scanpy"] = round(ari(t, l_sc), 4)
        res["ari_truth_singular"] = round(ari(t, l_sg), 4)

    # Differential expression on identical input and groups.
    sg.obs["grp"] = sg.obs["leiden"].astype(str).astype("category")
    sc.tl.rank_genes_groups(sg, "grp", method="wilcoxon", use_raw=False, n_genes=sg.n_vars)
    mk = pd.read_csv(os.path.join(args.out, "singular", "markers.csv"))
    errs, overlaps = [], []
    for g in sg.obs["grp"].cat.categories:
        df = sc.get.rank_genes_groups_df(sg, group=g).set_index("names")
        m = mk[mk.group.astype(str) == g].set_index("gene")
        both = df.index.intersection(m.index)
        errs.append(float(np.nanmax(np.abs(df.loc[both, "scores"].values - m.loc[both, "score"].values))))
        overlaps.append(len(set(df.index[:20]) & set(m.index[:20])) / 20)
    res["wilcoxon_max_abs_score_diff"] = float(np.max(errs))
    res["markers_top20_overlap_mean"] = round(float(np.mean(overlaps)), 4)

    # Interop: scanpy can keep working on SINGULAR's output graph.
    sc.tl.leiden(sg, key_added="leiden_scanpy_on_singular_graph", flavor="igraph", n_iterations=2, directed=False)
    res["ari_scanpy_leiden_on_singular_graph"] = round(
        ari(sg.obs["leiden"].astype(int), sg.obs["leiden_scanpy_on_singular_graph"].astype(int)), 4)

    print(json.dumps(res, indent=2))
    with open(os.path.join(args.out, "comparison.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    sys.exit(main())
