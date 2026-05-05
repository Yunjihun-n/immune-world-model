"""Combinatorial perturbation prediction on Norman 2019 dual-pert cells.

Train setting : single-gene cells only (same as norman_train.npz).
Test setting  : dual-gene cells (A+B) — never seen during training.

Gene feature for a dual cell: gene_feat[A] + gene_feat[B]  (sum in PCA space).

Baselines
---------
  identity         — predict ctrl_centroid (zero delta)
  additive_ridge   — delta_A + delta_B where delta = ridge(single_feat)
  ridge_sum_feat   — ridge(gene_feat[A] + gene_feat[B]) trained on singles
  IWM_sum_feat     — IWM model(z_ctrl, gene_feat=gene_feat[A]+gene_feat[B])

If IWM > additive_ridge: model captures non-additive (epistatic) interactions.
If IWM > ridge_sum_feat: transformer adds value beyond linear combination.

Usage
-----
    python scripts/eval_norman_duals.py \\
        --config iwm/configs/norman.yaml \\
        --ckpt   results/norman_run/wm.pt \\
        --train-npz data_cache/norman_train.npz \\
        --out results/norman_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from iwm.evaluation.metrics import pearson_delta, deg_recall_at_k
from iwm.models.world_model import WorldModel, WorldModelCfg
from iwm.training.losses import LossConfig
from iwm.training.trainer import IWMLightningModule, TrainCfg


# ------------------------------------------------------------------ model

def _load_model(ckpt_path: str, conf: dict, gene_input_dim: int | None = None) -> WorldModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = conf["model"]
    latent_dim = m.get("latent_dim", 50)
    if gene_input_dim is None:
        gene_input_dim = latent_dim
    wm_cfg = WorldModelCfg(
        latent_dim=latent_dim,
        gene_input_dim=gene_input_dim,
        n_drugs=1, n_cytokines=1,
        gene_embed_dim=m.get("gene_embed_dim", 32),
        drug_embed_dim=m.get("drug_embed_dim", 8),
        cyto_embed_dim=m.get("cyto_embed_dim", 8),
        env_embed_dim=m.get("env_embed_dim", 16),
        n_layers=m.get("n_layers", 4),
        n_heads=m.get("n_heads", 4),
        ffn_dim=m.get("ffn_dim", 128),
        dropout=0.0,
        d_tok=m.get("d_tok", 64),
    )
    module = IWMLightningModule(TrainCfg(model=wm_cfg, loss=LossConfig()))
    module.load_state_dict(ckpt["state_dict"])
    return module.model.eval()


def _predict_iwm(model, z_ctrl, gene_feat, neighbors):
    with torch.no_grad():
        z_t = torch.from_numpy(z_ctrl)
        gf  = torch.from_numpy(gene_feat)
        drug = torch.zeros(len(z_ctrl), 1)
        cyto = torch.zeros(len(z_ctrl), 1)
        z_nbr = z_t[torch.from_numpy(neighbors.astype(np.int64))]
        out = model(z_t, gene_feat=gf, drug_onehot=drug, cyto_dose=cyto, z_nbr=z_nbr)
    return out["mu"].numpy()


def _score(pred, true, z_ctrl):
    dp = pred - z_ctrl
    dt = true - z_ctrl
    return {
        "pearson_delta": round(pearson_delta(dp, dt), 4),
        "deg_recall_20": round(deg_recall_at_k(dp, dt, k=20), 4),
    }


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",       default="iwm/configs/norman.yaml")
    ap.add_argument("--ckpt",         default="results/norman_run/wm.pt")
    ap.add_argument("--ckpt-concat",  default=None,
                    help="Optional path to concat-feature model (gene_input_dim=100)")
    ap.add_argument("--train-npz",    default="data_cache/norman_train.npz")
    ap.add_argument("--out",          default="results/norman_run")
    args = ap.parse_args()

    conf = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load single-gene training data ----
    train = dict(np.load(args.train_npz, allow_pickle=True))
    z_ctrl_train = train["z_seq"][:, 0, :]
    z_pert_train = train["z_seq"][:, 1, :]
    ctrl_centroid = z_ctrl_train[0]   # same for all cells

    # gene feature matrix: per-perturbation mean X_pca
    # We need to reconstruct gene_features_matrix from per-cell features + gene_id
    gene_id_train = train["gene_id"]
    gene_feat_train = train["gene_feat"]
    G = int(gene_id_train.max()) + 1
    gene_features = np.zeros((G, gene_feat_train.shape[1]), dtype=np.float32)
    for gid in range(G):
        mask = gene_id_train == gid
        if mask.any():
            gene_features[gid] = gene_feat_train[mask][0]   # same for all cells with same id

    # ---- build dual-pert test data from Norman 2019 ----
    print("Loading Norman 2019 dual-pert cells …")
    import pertpy as pt
    adata = pt.data.norman_2019()
    is_double = adata.obs["perturbation_name"].str.contains(r"\+", regex=True, na=False)
    adata_duals = adata[is_double].copy()

    # map gene names to indices used in training
    unique_perts_train = sorted(set(adata[~is_double].obs["perturbation_name"].values))
    pert_to_idx = {p: i for i, p in enumerate(unique_perts_train)}

    z_pca_duals = np.asarray(adata_duals.obsm["X_pca"], dtype=np.float32)
    dual_names  = adata_duals.obs["perturbation_name"].values

    # Parse A+B, compute sum features, filter out pairs where A or B not in training
    valid_idx, gene_feat_sum, z_pert_dual, combo_names = [], [], [], []
    skipped = 0
    for i, name in enumerate(dual_names):
        parts = name.split("+")
        if len(parts) != 2:
            skipped += 1; continue
        a, b = parts[0].strip(), parts[1].strip()
        if a not in pert_to_idx or b not in pert_to_idx:
            skipped += 1; continue
        fa = gene_features[pert_to_idx[a]]
        fb = gene_features[pert_to_idx[b]]
        gene_feat_sum.append(fa + fb)
        z_pert_dual.append(z_pca_duals[i])
        combo_names.append(name)
        valid_idx.append(i)

    gene_feat_sum = np.stack(gene_feat_sum, axis=0)   # (N_dual, F)
    z_pert_dual   = np.stack(z_pert_dual, axis=0)     # (N_dual, d)
    z_ctrl_dual   = np.broadcast_to(ctrl_centroid, z_pert_dual.shape).copy()
    N_dual = len(z_pert_dual)
    print(f"Valid dual cells: {N_dual}  (skipped {skipped} with unknown components)")
    print(f"Unique combos: {len(set(combo_names))}")

    # simple KNN neighbors (random within dataset)
    rng = np.random.default_rng(0)
    neighbors_dual = np.stack([
        rng.choice(N_dual, size=8, replace=False) for _ in range(N_dual)
    ], axis=0).astype(np.int64)

    # ---- fit baselines on single-gene training data ----
    from sklearn.linear_model import Ridge
    delta_train = z_pert_train - z_ctrl_train
    ridge_single = Ridge(alpha=1.0).fit(gene_feat_train, delta_train)
    ridge_sum    = Ridge(alpha=1.0).fit(gene_feat_train, delta_train)  # same fit, different input at test

    # additive ridge: predict delta_A + delta_B separately
    gene_feat_A = np.stack([gene_features[pert_to_idx[n.split("+")[0]]] for n in combo_names])
    gene_feat_B = np.stack([gene_features[pert_to_idx[n.split("+")[1]]] for n in combo_names])
    pred_additive = z_ctrl_dual + ridge_single.predict(gene_feat_A) + ridge_single.predict(gene_feat_B)

    # ridge_sum_features: ridge given A+B feature directly
    pred_ridge_sum = z_ctrl_dual + ridge_sum.predict(gene_feat_sum)

    # ---- load IWM (sum features, 50D) ----
    model_sum = _load_model(args.ckpt, conf, gene_input_dim=50)
    pred_iwm_sum = _predict_iwm(model_sum, z_ctrl_dual, gene_feat_sum, neighbors_dual)

    # ---- load concat IWM (100D) if provided ----
    pred_iwm_concat = None
    if args.ckpt_concat and Path(args.ckpt_concat).exists():
        conf_concat = yaml.safe_load(Path("iwm/configs/norman_concat.yaml").read_text())
        model_concat = _load_model(args.ckpt_concat, conf_concat, gene_input_dim=100)
        feat_concat = np.concatenate([gene_feat_A, gene_feat_B], axis=1)  # (N, 100)
        pred_iwm_concat = _predict_iwm(model_concat, z_ctrl_dual, feat_concat, neighbors_dual)

    # ---- ridge_concat: ridge trained on 100D concat features ----
    feat_concat_train = np.concatenate([
        gene_feat_train,
        np.zeros_like(gene_feat_train)  # single-gene: (feat_A, zeros)
    ], axis=1)
    ridge_concat = Ridge(alpha=1.0).fit(feat_concat_train, delta_train)
    if pred_iwm_concat is not None:
        feat_concat_test = np.concatenate([gene_feat_A, gene_feat_B], axis=1)
        pred_ridge_concat = z_ctrl_dual + ridge_concat.predict(feat_concat_test)
    else:
        pred_ridge_concat = None

    # ---- results ----
    results = {
        "identity":        _score(z_ctrl_dual,    z_pert_dual, z_ctrl_dual),
        "additive_ridge":  _score(pred_additive,  z_pert_dual, z_ctrl_dual),
        "ridge_sum_feat":  _score(pred_ridge_sum, z_pert_dual, z_ctrl_dual),
        "IWM_sum_feat":    _score(pred_iwm_sum,   z_pert_dual, z_ctrl_dual),
    }
    if pred_ridge_concat is not None:
        results["ridge_concat_feat"] = _score(pred_ridge_concat, z_pert_dual, z_ctrl_dual)
    if pred_iwm_concat is not None:
        results["IWM_concat_feat"]   = _score(pred_iwm_concat,  z_pert_dual, z_ctrl_dual)

    print(f"\n=== Dual-perturbation prediction (Norman 2019, {len(set(combo_names))} combos) ===")
    hdr = f"{'Model':<20}  {'pearson_delta':>14}  {'deg_recall_20':>14}"
    print(hdr); print("-" * len(hdr))
    for name, s in results.items():
        print(f"{name:<20}  {s['pearson_delta']:>14.4f}  {s['deg_recall_20']:>14.4f}")

    # per-combo breakdown (top/bottom 10)
    combo_scores = {}
    unique_combos = sorted(set(combo_names))
    for combo in unique_combos:
        mask = np.array([n == combo for n in combo_names])
        pd_ = pearson_delta(
            pred_iwm_sum[mask] - z_ctrl_dual[mask],
            z_pert_dual[mask] - z_ctrl_dual[mask],
        )
        combo_scores[combo] = round(pd_, 4)

    sorted_combos = sorted(combo_scores.items(), key=lambda x: -x[1])
    print(f"\nTop 10 easiest combos (IWM):")
    for c, p in sorted_combos[:10]:
        print(f"  {c:<30}  {p:.4f}")
    print(f"\nBottom 10 hardest combos (IWM):")
    for c, p in sorted_combos[-10:]:
        print(f"  {c:<30}  {p:.4f}")

    results["per_combo"] = combo_scores
    (out_dir / "eval_duals.json").write_text(json.dumps(results, indent=2))
    print(f"\n[eval] saved {out_dir}/eval_duals.json")


if __name__ == "__main__":
    main()
