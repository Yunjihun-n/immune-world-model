"""Evaluate IWM vs baselines on Norman 2019 OOD-gene split.

Baselines
---------
  identity       — predict no change (z_ctrl for every cell)
  perturbed_mean — predict the global mean of all training perturbed states
  ridge_onehot   — ridge trained on one-hot gene encoding; OOD genes get
                   all-zeros → degenerates to intercept only
  IWM            — trained world model using informative gene features

The key comparison: IWM receives the mean-X_pca gene feature for OOD
perturbations (transductive setting), while ridge gets all-zeros. This
tests whether the feature-based encoder generalises.

Usage
-----
    python scripts/eval_norman.py \\
        --config iwm/configs/norman.yaml \\
        --ckpt   results/norman_run/wm.pt \\
        --train-npz data_cache/norman_train.npz \\
        --ood-npz   data_cache/norman_ood_gene.npz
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


# ------------------------------------------------------------------ helpers

def _load_model(ckpt_path: str, conf: dict) -> WorldModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m = conf["model"]
    # Infer dims from checkpoint by loading a sample NPZ shape via conf
    # (gene_input_dim is gene_feat width = latent_dim for Norman)
    latent_dim = m.get("latent_dim", 50)
    wm_cfg = WorldModelCfg(
        latent_dim=latent_dim,
        gene_input_dim=latent_dim,          # gene_feat = mean X_pca, same width
        n_drugs=1,
        n_cytokines=1,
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
    train_cfg = TrainCfg(model=wm_cfg, loss=LossConfig())
    module = IWMLightningModule(train_cfg)
    module.load_state_dict(ckpt["state_dict"])
    return module.model.eval()


def _predict_iwm(
    model: WorldModel,
    z_ctrl: np.ndarray,      # (N, d)
    gene_feat: np.ndarray,   # (N, F)
    neighbors: np.ndarray,   # (N, K)
) -> np.ndarray:
    with torch.no_grad():
        z_t  = torch.from_numpy(z_ctrl)
        gf   = torch.from_numpy(gene_feat)
        drug = torch.zeros(len(z_ctrl), 1)
        cyto = torch.zeros(len(z_ctrl), 1)
        z_nbr = z_t[torch.from_numpy(neighbors.astype(np.int64))]
        out = model(z_t, gene_feat=gf, drug_onehot=drug, cyto_dose=cyto, z_nbr=z_nbr)
    return out["mu"].numpy()


# ------------------------------------------------------------------ baselines

def _fit_ridge(z_ctrl_train: np.ndarray, features_train: np.ndarray,
               z_pert_train: np.ndarray) -> "object":
    from sklearn.linear_model import Ridge
    delta_train = z_pert_train - z_ctrl_train
    reg = Ridge(alpha=1.0)
    reg.fit(features_train, delta_train)
    return reg


def _predict_ridge(reg, features: np.ndarray, z_ctrl: np.ndarray) -> np.ndarray:
    return z_ctrl + reg.predict(features)


def _loo_gene_feat(z_pca: np.ndarray, gene_id: np.ndarray) -> np.ndarray:
    """Leave-one-out gene features: for each cell, mean X_pca of all OTHER
    cells with the same perturbation. Prevents transductive leakage where
    the test cell contributes to its own feature vector."""
    N, F = z_pca.shape
    feat = np.zeros_like(z_pca)
    for gid in np.unique(gene_id):
        mask = gene_id == gid
        idx = np.where(mask)[0]
        group_sum = z_pca[idx].sum(axis=0)   # (F,)
        count = len(idx)
        for i in idx:
            # subtract this cell, divide by (count-1)
            if count > 1:
                feat[i] = (group_sum - z_pca[i]) / (count - 1)
            else:
                feat[i] = group_sum / count   # only cell — no choice
    return feat.astype(np.float32)


# ------------------------------------------------------------------ scoring

def _score(pred: np.ndarray, true: np.ndarray, z_ctrl: np.ndarray) -> dict:
    delta_pred = pred - z_ctrl
    delta_true = true - z_ctrl
    return {
        "pearson_delta": round(pearson_delta(delta_pred, delta_true), 4),
        "deg_recall_20": round(deg_recall_at_k(delta_pred, delta_true, k=20), 4),
    }


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",    default="iwm/configs/norman.yaml")
    ap.add_argument("--ckpt",      default="results/norman_run/wm.pt")
    ap.add_argument("--train-npz", default="data_cache/norman_train.npz")
    ap.add_argument("--ood-npz",   default="data_cache/norman_ood_gene.npz")
    ap.add_argument("--out",       default="results/norman_run")
    args = ap.parse_args()

    conf = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load data ----
    train = dict(np.load(args.train_npz, allow_pickle=True))
    ood   = dict(np.load(args.ood_npz,   allow_pickle=True))

    # z_seq: (N, 2, d) — index 0 = ctrl_centroid, index 1 = perturbed
    z_ctrl_train = train["z_seq"][:, 0, :]   # (N_train, d)
    z_pert_train = train["z_seq"][:, 1, :]
    z_ctrl_ood   = ood["z_seq"][:, 0, :]     # (N_ood, d)
    z_pert_ood   = ood["z_seq"][:, 1, :]     # ground truth

    gene_feat_ood   = ood["gene_feat"]        # (N_ood, F)  informative features
    gene_onehot_ood = ood["gene_onehot"]      # (N_ood, G)  all-zeros for OOD genes

    print(f"Train: {len(z_ctrl_train)} cells  |  OOD-gene: {len(z_ctrl_ood)} cells")
    print(f"Unique OOD perturbations: {np.unique(ood['gene_id']).shape[0]}")

    # ---- fit baselines on train data ----
    # ridge_onehot: OOD genes get all-zeros (degenerate)
    ridge_onehot = _fit_ridge(z_ctrl_train, train["gene_onehot"], z_pert_train)
    # ridge_features: same gene_feat as IWM — fair comparison isolating architecture
    ridge_features = _fit_ridge(z_ctrl_train, train["gene_feat"], z_pert_train)
    global_pert_mean = z_pert_train.mean(axis=0, keepdims=True)  # (1, d)

    # ---- leave-one-out gene features (removes transductive leakage) ----
    gene_feat_loo = _loo_gene_feat(ood["z_seq"][:, 1, :], ood["gene_id"])
    print("LOO gene feat computed — mean norm vs original: "
          f"{np.linalg.norm(gene_feat_loo, axis=1).mean():.3f} vs "
          f"{np.linalg.norm(gene_feat_ood, axis=1).mean():.3f}")

    # ---- load IWM ----
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        print(f"[eval] checkpoint not found at {ckpt_path} — skipping IWM")
        model = None
    else:
        model = _load_model(args.ckpt, conf)

    # ---- predict on OOD split ----
    neighbors_ood = ood["neighbors"].astype(np.int64)

    results = {}

    # Identity — predict control (zero delta)
    pred_identity = z_ctrl_ood.copy()
    results["identity"] = _score(pred_identity, z_pert_ood, z_ctrl_ood)

    # Perturbed mean — predict global training mean
    pred_pmean = np.broadcast_to(global_pert_mean, z_ctrl_ood.shape).copy()
    results["perturbed_mean"] = _score(pred_pmean, z_pert_ood, z_ctrl_ood)

    # Ridge with one-hot — OOD genes get zeros → degenerates to intercept
    pred_ridge_oh = _predict_ridge(ridge_onehot, gene_onehot_ood, z_ctrl_ood)
    results["ridge_onehot"] = _score(pred_ridge_oh, z_pert_ood, z_ctrl_ood)

    # Ridge with same gene_feat as IWM — isolates architecture contribution
    pred_ridge_feat = _predict_ridge(ridge_features, gene_feat_ood, z_ctrl_ood)
    results["ridge_features"] = _score(pred_ridge_feat, z_pert_ood, z_ctrl_ood)

    if model is not None:
        # IWM with mean gene features (transductive — leaks aggregate signal)
        pred_iwm = _predict_iwm(model, z_ctrl_ood, gene_feat_ood, neighbors_ood)
        results["IWM_mean_feat"] = _score(pred_iwm, z_pert_ood, z_ctrl_ood)

        # IWM with LOO gene features (leak-free — honest OOD)
        pred_iwm_loo = _predict_iwm(model, z_ctrl_ood, gene_feat_loo, neighbors_ood)
        results["IWM_loo_feat"] = _score(pred_iwm_loo, z_pert_ood, z_ctrl_ood)

    # ---- print table ----
    print("\n=== OOD-gene evaluation (Norman 2019) ===")
    header = f"{'Model':<20}  {'pearson_delta':>14}  {'deg_recall_20':>14}"
    print(header)
    print("-" * len(header))
    for name, s in results.items():
        print(f"{name:<20}  {s['pearson_delta']:>14.4f}  {s['deg_recall_20']:>14.4f}")

    # ---- per-perturbation breakdown ----
    if model is not None:
        print("\n=== Per-perturbation breakdown (IWM_loo_feat) ===")
        per_pert = {}
        gene_ids = ood["gene_id"]
        # load perturbation names from train npz metadata if available
        for gid in sorted(np.unique(gene_ids)):
            mask = gene_ids == gid
            pd_ = pearson_delta(
                pred_iwm_loo[mask] - z_ctrl_ood[mask],
                z_pert_ood[mask]   - z_ctrl_ood[mask],
            )
            per_pert[int(gid)] = round(pd_, 4)
        for gid, pd_ in sorted(per_pert.items(), key=lambda x: -x[1]):
            print(f"  gene_id={gid:3d}  pearson_delta={pd_:.4f}")
        results["per_perturbation"] = per_pert

    # ---- save ----
    out_file = out_dir / "eval_norman.json"
    out_file.write_text(json.dumps(results, indent=2))
    print(f"\n[eval] saved {out_file}")


if __name__ == "__main__":
    main()
