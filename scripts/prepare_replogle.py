"""Prepare Replogle 2022 K562 essential for IWM training.

Uses perturbations with ≥ min_cells cells only (default 200).
Computes PCA from scratch (no precomputed embedding).

Outputs
-------
data_cache/replogle_train.npz
data_cache/replogle_ood_gene.npz

Usage
-----
    python scripts/prepare_replogle.py
    python scripts/prepare_replogle.py --smoke   # 5k cells / 10 perts
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

CTRL_LABEL = "control"
NEIGHBOR_K = 8
OOD_FRAC   = 0.2
MIN_CELLS  = 200
N_PCS      = 50
SEED       = 0


def _knn_within_group(z: np.ndarray, group_ids: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = len(z)
    neighbors = np.zeros((N, k), dtype=np.int64)
    for gid in np.unique(group_ids):
        mask = np.where(group_ids == gid)[0]
        for i in mask:
            pool = mask[mask != i]
            if len(pool) >= k:
                chosen = rng.choice(pool, size=k, replace=False)
            else:
                global_pool = np.delete(np.arange(N), i)
                chosen = rng.choice(global_pool, size=k, replace=False)
            neighbors[i] = chosen
    return neighbors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir",  default="data_cache")
    ap.add_argument("--min-cells",  type=int, default=MIN_CELLS)
    ap.add_argument("--n-pcs",      type=int, default=N_PCS)
    ap.add_argument("--ood-frac",   type=float, default=OOD_FRAC)
    ap.add_argument("--smoke",      action="store_true")
    ap.add_argument("--seed",       type=int, default=SEED)
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ---- load ----
    log.info("Loading Replogle 2022 K562 essential via pertpy …")
    import pertpy as pt
    import scipy.sparse as sp
    adata = pt.data.replogle_2022_k562_essential()

    perts = adata.obs["perturbation"].values
    vals = dict(adata.obs["perturbation"].value_counts())

    # keep perturbations with >= min_cells + controls
    keep_perts = {p for p, n in vals.items() if n >= args.min_cells or p == CTRL_LABEL}
    mask = np.isin(perts, list(keep_perts))
    adata = adata[mask].copy()
    perts = adata.obs["perturbation"].values
    log.info("After filtering (≥%d cells): %d cells, %d perturbations",
             args.min_cells, adata.n_obs,
             len(set(perts)) - 1)  # -1 for control

    # smoke: subsample
    if args.smoke:
        non_ctrl_perts = [p for p in np.unique(perts) if p != CTRL_LABEL]
        chosen = list(rng.choice(non_ctrl_perts, size=10, replace=False)) + [CTRL_LABEL]
        mask2 = np.isin(perts, chosen)
        idx = np.where(mask2)[0]
        if len(idx) > 5000:
            idx = rng.choice(idx, 5000, replace=False); idx.sort()
        adata = adata[idx].copy()
        perts = adata.obs["perturbation"].values
        log.info("[smoke] %d cells, %d perts", len(perts), len(set(perts)) - 1)

    # ---- normalize + PCA ----
    log.info("Computing log1p normalization …")
    X = adata.X
    if sp.issparse(X):
        X = np.asarray(X.todense(), dtype=np.float32)
    else:
        X = np.asarray(X, dtype=np.float32)

    lib = X.sum(axis=1, keepdims=True) + 1.0
    X_norm = np.log1p(X / lib * 1e4)
    log.info("X_norm shape: %s", X_norm.shape)

    # fit PCA on control cells (or random 20k subsample for speed).
    # TruncatedSVD without centering is dominated by library-size effects;
    # we subtract the control-cell mean first so components reflect
    # perturbation-driven variance.
    ctrl_idx = np.where(perts == CTRL_LABEL)[0]
    pca_fit_idx = ctrl_idx
    if len(pca_fit_idx) > 20000:
        pca_fit_idx = rng.choice(pca_fit_idx, 20000, replace=False)

    col_mean = X_norm[pca_fit_idx].mean(axis=0, keepdims=True)  # (1, genes)
    X_centered = X_norm - col_mean   # (N, genes) — centered on control mean

    log.info("Fitting TruncatedSVD (centered) on %d control cells …", len(pca_fit_idx))
    svd = TruncatedSVD(n_components=args.n_pcs, random_state=args.seed)
    svd.fit(X_centered[pca_fit_idx])
    log.info("Explained variance ratio (top %d PCs): %.3f", args.n_pcs,
             svd.explained_variance_ratio_.sum())

    z_all = svd.transform(X_centered).astype(np.float32)  # (N, n_pcs)
    log.info("z_all shape: %s", z_all.shape)

    # ---- perturbation index + gene features ----
    unique_perts = sorted(set(perts))
    pert_to_idx = {p: i for i, p in enumerate(unique_perts)}
    gene_id_all = np.array([pert_to_idx[p] for p in perts], dtype=np.int64)
    G = len(unique_perts)

    # gene features = mean z_pca per perturbation
    gene_features = np.zeros((G, args.n_pcs), dtype=np.float32)
    for p, idx_p in pert_to_idx.items():
        gene_features[idx_p] = z_all[perts == p].mean(axis=0)

    norms = np.linalg.norm(gene_features, axis=1)
    log.info("Gene feature norms — min=%.3f max=%.3f mean=%.3f",
             norms.min(), norms.max(), norms.mean())
    # control centroid is ~0 after centering — exclude from check
    non_ctrl_mask = np.array([p != CTRL_LABEL for p in unique_perts])
    assert (norms[non_ctrl_mask] > 0.01).all(), "Some non-control gene features near-zero"

    gene_feat_per_cell = gene_features[gene_id_all]

    # control centroid
    ctrl_mask = perts == CTRL_LABEL
    ctrl_centroid = z_all[ctrl_mask].mean(axis=0)
    log.info("Control centroid norm: %.3f  (%d ctrl cells)",
             np.linalg.norm(ctrl_centroid), ctrl_mask.sum())

    # ---- OOD split by perturbation identity ----
    non_ctrl = sorted(p for p in unique_perts if p != CTRL_LABEL)
    n_ood = max(1, int(len(non_ctrl) * args.ood_frac))
    rng.shuffle(non_ctrl)
    ood_perts  = set(non_ctrl[:n_ood])
    train_perts = set(non_ctrl[n_ood:]) | {CTRL_LABEL}
    log.info("Split — train: %d  OOD: %d perturbations",
             len(train_perts) - 1, len(ood_perts))
    assert len(ood_perts & train_perts) == 0

    for split_name, split_perts in [("train", train_perts), ("ood_gene", ood_perts)]:
        idx = np.where(np.isin(perts, list(split_perts)))[0]
        z_idx = z_all[idx]
        gi    = gene_id_all[idx]
        gf    = gene_feat_per_cell[idx]
        N_s   = len(idx)

        z_seq = np.stack([
            np.broadcast_to(ctrl_centroid, z_idx.shape).copy(),
            z_idx,
        ], axis=1).astype(np.float32)

        cyto = np.zeros((N_s, 1, 1), dtype=np.float32)
        drug = np.zeros((N_s, 1), dtype=np.float32)
        neighbors = _knn_within_group(z_idx, gi, k=NEIGHBOR_K, seed=args.seed)

        sample = {
            "z_seq":          z_seq,
            "gene_onehot":    np.eye(G, dtype=np.float32)[gi],
            "gene_feat":      gf.astype(np.float32),
            "drug_onehot":    drug,
            "drug_id":        np.zeros(N_s, dtype=np.int64),
            "cyto_ext_seq":   cyto,
            "cyto_total_seq": cyto,
            "secretion_seq":  np.zeros_like(cyto),
            "neighbors":      neighbors,
            "gene_id":        gi.astype(np.int64),
            "cell_type":      np.zeros(N_s, dtype=np.int64),
        }
        suffix = "_smoke" if args.smoke else ""
        out = cache / f"replogle_{split_name}{suffix}.npz"
        np.savez(out, **sample)
        log.info("Saved %s — %d cells  z_seq %s", out, N_s, z_seq.shape)

    log.info("Done.")


if __name__ == "__main__":
    main()
