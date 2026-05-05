"""Prepare Norman 2019 for IWM training.

Outputs
-------
data_cache/norman_train.npz    — 80% of perturbation identities, all their cells
data_cache/norman_ood_gene.npz — 20% of perturbation identities (held-out)

Gene features
-------------
For each perturbation, mean X_pca across its cells.
This is informative (not random) and enables OOD evaluation in the
transductive sense: at test time we provide the mean fingerprint and ask
the model to predict individual cell responses.

OOD split
---------
Split is at PERTURBATION IDENTITY level, not cell level.
Train perturbations never appear in ood_gene split and vice versa.

Usage
-----
    python scripts/prepare_norman.py          # full dataset
    python scripts/prepare_norman.py --smoke  # 5k cells / 10 perturbations
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

PERT_COL = "perturbation_name"
CTRL_LABEL = "control"
NEIGHBOR_K = 8
OOD_FRAC = 0.2
SEED = 0


def _knn_within_group(z: np.ndarray, group_ids: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """For each cell, sample K neighbours from the same perturbation group.

    Falls back to global random neighbours when a group has fewer than k+1 members.
    """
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
                # not enough same-group cells — fill from global pool
                global_pool = np.delete(np.arange(N), i)
                chosen = rng.choice(global_pool, size=k, replace=False)
            neighbors[i] = chosen
    return neighbors


def build_sample(
    z_pca: np.ndarray,              # (N, 50) individual cell PCA
    gene_feat_per_cell: np.ndarray, # (N, F) per-cell gene feature
    gene_id: np.ndarray,            # (N,) perturbation index
    n_perts: int,                   # total number of unique perturbations (G)
    ctrl_centroid: np.ndarray,      # (50,) mean of control cells
    n_cytokines: int = 1,
    k: int = NEIGHBOR_K,
    seed: int = SEED,
) -> dict:
    N = len(z_pca)
    z_seq = np.stack([
        np.broadcast_to(ctrl_centroid, z_pca.shape).copy(),
        z_pca,
    ], axis=1).astype(np.float32)                           # (N, 2, 50)

    cyto = np.zeros((N, 1, n_cytokines), dtype=np.float32)
    drug = np.zeros((N, 1), dtype=np.float32)
    neighbors = _knn_within_group(z_pca, gene_id, k=k, seed=seed)

    return {
        "z_seq":         z_seq,
        "gene_onehot":   np.eye(n_perts, dtype=np.float32)[gene_id],  # (N, G)
        "gene_feat":     gene_feat_per_cell.astype(np.float32),
        "drug_onehot":   drug,
        "drug_id":       np.zeros(N, dtype=np.int64),
        "cyto_ext_seq":  cyto,
        "cyto_total_seq": cyto,
        "secretion_seq": np.zeros_like(cyto),
        "neighbors":     neighbors,
        "gene_id":       gene_id.astype(np.int64),
        "cell_type":     np.zeros(N, dtype=np.int64),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="data_cache")
    ap.add_argument("--smoke", action="store_true",
                    help="Subsample to ~5k cells / 10 perturbations for a quick sanity check")
    ap.add_argument("--ood-frac", type=float, default=OOD_FRAC)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ load
    log.info("Loading Norman 2019 via pertpy …")
    import pertpy as pt
    adata = pt.data.norman_2019()

    # single-perturbation cells + controls only
    is_double = adata.obs[PERT_COL].str.contains(r"\+", regex=True, na=False)
    adata = adata[~is_double].copy()
    log.info("After dropping double-pert: %d cells", adata.n_obs)

    z_all = np.asarray(adata.obsm["X_pca"], dtype=np.float32)  # (N, 50)
    perts = adata.obs[PERT_COL].values

    # ------------------------------------------------------------------ smoke
    if args.smoke:
        # pick 10 non-control perturbations + control
        non_ctrl = [p for p in np.unique(perts) if p != CTRL_LABEL]
        rng2 = np.random.default_rng(args.seed)
        chosen_perts = list(rng2.choice(non_ctrl, size=10, replace=False)) + [CTRL_LABEL]
        mask = np.isin(perts, chosen_perts)
        # subsample to ~5k cells
        idx = np.where(mask)[0]
        if len(idx) > 5000:
            idx = rng2.choice(idx, size=5000, replace=False)
            idx.sort()
        adata = adata[idx].copy()
        z_all = z_all[idx]
        perts = adata.obs[PERT_COL].values
        log.info("[smoke] subsampled to %d cells, %d perturbations",
                 len(perts), len(np.unique(perts[perts != CTRL_LABEL])))

    # ------------------------------------------------------------------ gene features
    # For each perturbation: mean X_pca of all cells with that perturbation.
    # This is informative (captures where that gene pushes cells in latent space)
    # and available for OOD genes in the transductive setting.
    unique_perts = sorted(set(perts))
    pert_to_idx = {p: i for i, p in enumerate(unique_perts)}
    gene_id_all = np.array([pert_to_idx[p] for p in perts], dtype=np.int64)
    G = len(unique_perts)
    F = z_all.shape[1]  # 50

    gene_features = np.zeros((G, F), dtype=np.float32)
    for p, idx_p in pert_to_idx.items():
        mask_p = perts == p
        gene_features[idx_p] = z_all[mask_p].mean(axis=0)

    # Verify: features are distinct (not all-zero rows)
    norms = np.linalg.norm(gene_features, axis=1)
    log.info("Gene feature norms — min=%.3f  max=%.3f  mean=%.3f",
             norms.min(), norms.max(), norms.mean())
    assert (norms > 0.01).all(), "Some gene features are near-zero — check data"

    gene_feat_per_cell = gene_features[gene_id_all]  # (N, 50)

    # ------------------------------------------------------------------ ctrl centroid
    ctrl_mask = perts == CTRL_LABEL
    assert ctrl_mask.any(), "No control cells found — check CTRL_LABEL"
    ctrl_centroid = z_all[ctrl_mask].mean(axis=0)
    log.info("Control centroid norm: %.3f  (from %d ctrl cells)",
             np.linalg.norm(ctrl_centroid), ctrl_mask.sum())

    # ------------------------------------------------------------------ OOD split by perturbation identity
    non_ctrl_perts = sorted(p for p in unique_perts if p != CTRL_LABEL)
    n_ood = max(1, int(len(non_ctrl_perts) * args.ood_frac))
    rng.shuffle(non_ctrl_perts)
    ood_perts = set(non_ctrl_perts[:n_ood])
    train_perts = set(non_ctrl_perts[n_ood:]) | {CTRL_LABEL}

    log.info("Perturbation split — train: %d  OOD-gene: %d",
             len(train_perts) - 1, len(ood_perts))  # -1 for control
    assert len(ood_perts & train_perts) == 0, "OOD and train perturbations overlap!"

    train_mask = np.isin(perts, list(train_perts))
    ood_mask = np.isin(perts, list(ood_perts))
    log.info("Train cells: %d  OOD-gene cells: %d", train_mask.sum(), ood_mask.sum())

    # ------------------------------------------------------------------ build + save
    for split_name, mask in [("train", train_mask), ("ood_gene", ood_mask)]:
        idx = np.where(mask)[0]
        sample = build_sample(
            z_pca=z_all[idx],
            gene_feat_per_cell=gene_feat_per_cell[idx],
            gene_id=gene_id_all[idx],
            n_perts=G,
            ctrl_centroid=ctrl_centroid,
            k=NEIGHBOR_K,
            seed=args.seed,
        )
        suffix = "_smoke" if args.smoke else ""
        out_path = cache / f"norman_{split_name}{suffix}.npz"
        np.savez(out_path, **sample)
        log.info("Saved %s — %d cells, z_seq %s, gene_feat %s",
                 out_path, len(idx),
                 sample["z_seq"].shape, sample["gene_feat"].shape)

    log.info("Done. Run smoke test with:")
    log.info("  python scripts/train.py --config iwm/configs/norman.yaml "
             "--data real:data_cache/norman_train%s.npz --epochs 5",
             "_smoke" if args.smoke else "")


if __name__ == "__main__":
    main()
