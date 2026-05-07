"""Cross-dataset transfer: Norman 2019 → Adamson 2016.

Both experiments used K562 cells. Norman trained IWM on CRISPRa perturbations.
Adamson 2016 used CRISPRi knockdowns of UPR pathway genes.

Test: can Norman-trained IWM predict Adamson perturbation effects?

Steps:
1. Project Adamson cells into Norman's PCA space (using shared genes)
2. For Adamson perts that overlap Norman training genes: use Norman gene features
3. Predict with Norman IWM, compare to actual Adamson projections
4. Compare to ridge baseline

Note: projection across datasets is imperfect; discrepancy may reflect
batch effects, not model failure.

Usage:
    python scripts/eval_cross_dataset.py \\
        --config iwm/configs/norman.yaml \\
        --ckpt results/norman_run/wm.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from iwm.evaluation.metrics import pearson_delta


def _parse_adamson_gene(pert_name: str) -> str:
    """Extract gene name from Adamson sgRNA label (e.g. 'SPI1_pDS255' → 'SPI1')."""
    return pert_name.split("_")[0].upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="iwm/configs/norman.yaml")
    ap.add_argument("--ckpt",   default="results/norman_run/wm.pt")
    ap.add_argument("--out",    default="results/cross_dataset")
    args = ap.parse_args()

    conf = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- load Norman data to get PCA space ----
    print("Loading Norman 2019 …")
    import pertpy as pt
    adata_n = pt.data.norman_2019()
    n_is_double = adata_n.obs["perturbation_name"].str.contains(r"\+", regex=True, na=False)
    adata_n_single = adata_n[~n_is_double].copy()
    unique_perts_n = sorted(set(adata_n_single.obs["perturbation_name"].values))
    pert_to_idx_n = {p: i for i, p in enumerate(unique_perts_n)}

    # Norman PCA rotation: (n_genes, 50)
    pcs = adata_n.varm["PCs"]  # (n_genes, 50)
    n_gene_names = list(adata_n.var_names)

    # Norman control centroid in PCA space
    ctrl_n = adata_n_single.obs["perturbation_name"] == "control"
    z_ctrl_n = np.asarray(adata_n_single[ctrl_n].obsm["X_pca"], dtype=np.float32)
    ctrl_centroid = z_ctrl_n.mean(axis=0)

    # Norman gene features (mean X_pca per perturbation)
    z_pca_n = np.asarray(adata_n_single.obsm["X_pca"], dtype=np.float32)
    perts_n = adata_n_single.obs["perturbation_name"].values
    G_n = len(unique_perts_n)
    gene_features_n = np.zeros((G_n, 50), dtype=np.float32)
    for p, idx in pert_to_idx_n.items():
        mask = perts_n == p
        if mask.any():
            gene_features_n[idx] = z_pca_n[mask].mean(axis=0)

    # ---- load Adamson 2016 ----
    print("Loading Adamson 2016 …")
    import anndata as ad
    adata_a = ad.read_h5ad("data_cache/adamson2016.h5ad")

    # Find common genes (Adamson gene names → Norman PCA space)
    common_genes = sorted(set(adata_a.var_names) & set(n_gene_names))
    print(f"Common genes: {len(common_genes)} (of {adata_a.n_vars} Adamson, {len(n_gene_names)} Norman)")

    a_gene_idx = [list(adata_a.var_names).index(g) for g in common_genes]
    n_gene_idx = [n_gene_names.index(g) for g in common_genes]
    pcs_common = pcs[n_gene_idx, :]  # (n_common, 50)

    # Project Adamson cells to Norman PCA space
    import scipy.sparse as sp
    X_a = adata_a.X
    if sp.issparse(X_a):
        X_a = np.asarray(X_a.todense(), dtype=np.float32)
    X_a_common = X_a[:, a_gene_idx]  # (N_a, n_common)

    # log1p normalize
    lib = X_a_common.sum(axis=1, keepdims=True) + 1
    X_a_norm = np.log1p(X_a_common / lib * 1e4)

    # Compute Norman PCA mean on common genes (for centering)
    n_gene_idx_arr = np.array(n_gene_idx)
    X_n_all = np.asarray(adata_n.X.todense() if sp.issparse(adata_n.X) else adata_n.X, dtype=np.float32)
    X_n_common = X_n_all[:, n_gene_idx_arr]
    lib_n = X_n_common.sum(axis=1, keepdims=True) + 1
    X_n_norm = np.log1p(X_n_common / lib_n * 1e4)

    # Center: subtract Norman control mean (from common genes)
    ctrl_n_mask = adata_n.obs["perturbation_name"] == "control"
    col_mean = X_n_norm[ctrl_n_mask.values].mean(axis=0)  # (n_common,)

    z_a = (X_a_norm - col_mean) @ pcs_common  # (N_a, 50)
    z_a = z_a.astype(np.float32)
    print(f"Adamson projected PCA shape: {z_a.shape}")
    print(f"z_a norm: {np.linalg.norm(z_a, axis=1).mean():.3f}")

    # ---- find Adamson perts that overlap Norman ----
    adm_perts = adata_a.obs["perturbation"].values
    adm_gene_names = {}
    for p in set(adm_perts):
        if p in ("*", "nan") or str(p) == "nan": continue
        gene = _parse_adamson_gene(str(p))
        adm_gene_names[p] = gene

    # Match to Norman training perts
    matched = {}
    for adm_pert, gene in adm_gene_names.items():
        for n_pert in unique_perts_n:
            if n_pert.upper() == gene:
                matched[adm_pert] = n_pert
                break

    print(f"\nMatched Adamson → Norman perts: {matched}")

    if not matched:
        print("No perturbation overlap. Cannot do cross-dataset transfer.")
        return

    # ---- evaluate on matched perts ----
    from sklearn.linear_model import Ridge
    from iwm.models.world_model import WorldModelCfg
    from iwm.training.losses import LossConfig
    from iwm.training.trainer import IWMLightningModule, TrainCfg

    # Load Norman ridge
    train_n = dict(np.load("data_cache/norman_train.npz", allow_pickle=True))
    ridge = Ridge(alpha=1.0).fit(
        train_n["gene_feat"],
        train_n["z_seq"][:, 1, :] - train_n["z_seq"][:, 0, :]
    )

    # Load IWM
    m = conf["model"]; d = 50
    wm_cfg = WorldModelCfg(latent_dim=d, gene_input_dim=d, n_drugs=1, n_cytokines=1,
        gene_embed_dim=m["gene_embed_dim"], drug_embed_dim=m["drug_embed_dim"],
        cyto_embed_dim=m["cyto_embed_dim"], env_embed_dim=m["env_embed_dim"],
        n_layers=m["n_layers"], n_heads=m["n_heads"], ffn_dim=m["ffn_dim"], dropout=0.0, d_tok=m["d_tok"])
    module = IWMLightningModule(TrainCfg(model=wm_cfg, loss=LossConfig()))
    module.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=False)["state_dict"])
    model = module.model.eval()

    results = {}
    print(f"\n{'Pert':<20}  {'n_cells':>8}  {'identity':>10}  {'ridge':>10}  {'IWM':>10}")
    print("-" * 65)

    for adm_pert, n_pert in sorted(matched.items()):
        mask = adm_perts == adm_pert
        z_pert = z_a[mask]   # actual Adamson projected cells
        N = len(z_pert)
        if N < 10: continue

        z_ctrl = np.broadcast_to(ctrl_centroid, z_pert.shape).copy()
        gf = gene_features_n[pert_to_idx_n[n_pert]]
        gf_batch = np.broadcast_to(gf, z_ctrl.shape).copy()

        # baselines
        pred_id = z_ctrl.copy()
        pred_ridge = z_ctrl + ridge.predict(gf_batch)

        # IWM
        rng = np.random.default_rng(0)
        nb = torch.from_numpy(
            np.stack([rng.choice(N, 8, replace=False) for _ in range(N)]).astype(np.int64)
        )
        with torch.no_grad():
            out = model(torch.from_numpy(z_ctrl), gene_feat=torch.from_numpy(gf_batch),
                        drug_onehot=torch.zeros(N,1), cyto_dose=torch.zeros(N,1),
                        z_nbr=torch.from_numpy(z_ctrl)[nb])
        pred_iwm = out["mu"].numpy()

        delta_true = z_pert - z_ctrl
        pd_id    = pearson_delta(pred_id    - z_ctrl, delta_true)
        pd_ridge = pearson_delta(pred_ridge - z_ctrl, delta_true)
        pd_iwm   = pearson_delta(pred_iwm   - z_ctrl, delta_true)

        key = f"{adm_pert}→{n_pert}"
        results[key] = {"n": N, "identity": round(pd_id,4), "ridge": round(pd_ridge,4), "IWM": round(pd_iwm,4)}
        print(f"{key:<20}  {N:>8}  {pd_id:>10.4f}  {pd_ridge:>10.4f}  {pd_iwm:>10.4f}")

    (out_dir / "cross_dataset.json").write_text(json.dumps(results, indent=2))
    print(f"\n[eval] saved {out_dir}/cross_dataset.json")


if __name__ == "__main__":
    main()
