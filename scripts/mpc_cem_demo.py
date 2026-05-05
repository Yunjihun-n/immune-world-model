"""MPC-CEM cytokine scheduler demo.

Compares four policies on synthetic data:
  B0  no action (zero cytokine)
  B1  random cytokine each step
  B3  fixed IL-2-like dose (dim 0 = 1.0) every step
  MPC CEM-based optimal cytokine schedule (H=5, 500 samples, 3 iter)

Output:
  results/mpc_demo/trajectory_pca.png  — PCA overlay of all four
  results/mpc_demo/results_table.txt   — goal-distance table
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA

from iwm.data.synthetic import SynthConfig, ThreePillarSynth
from iwm.models.world_model import WorldModel, WorldModelCfg
from iwm.training.losses import LossConfig
from iwm.training.trainer import IWMLightningModule, TrainCfg


# ------------------------------------------------------------------ load model

def load_wm(ckpt: str, conf: dict) -> WorldModel:
    m = conf["model"]
    d = conf["data"]
    wm_cfg = WorldModelCfg(
        latent_dim=d["latent_dim"],
        gene_input_dim=d.get("gene_feature_dim", 8),
        n_drugs=d["n_drugs"],
        n_cytokines=d["n_cytokines"],
        gene_embed_dim=m["gene_embed_dim"],
        drug_embed_dim=m["drug_embed_dim"],
        cyto_embed_dim=m["cyto_embed_dim"],
        env_embed_dim=m["env_embed_dim"],
        n_layers=m["n_layers"],
        n_heads=m["n_heads"],
        ffn_dim=m["ffn_dim"],
        dropout=m["dropout"],
        d_tok=m.get("d_tok", 64),
    )
    module = IWMLightningModule(TrainCfg(model=wm_cfg, loss=LossConfig()))
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    module.load_state_dict(state["state_dict"])
    return module.model.eval()


# ------------------------------------------------------------------ rollout utils

@torch.no_grad()
def rollout_policy(
    wm: WorldModel,
    z0: torch.Tensor,           # (N, d)
    gene_feat: torch.Tensor,    # (N, F)
    drug_onehot: torch.Tensor,  # (N, D)
    neighbors: torch.Tensor,    # (N, K)
    cyto_fn,                    # callable(t, z) -> (N, C)
    horizon: int,
) -> torch.Tensor:              # (N, H+1, d)
    z = z0.clone()
    traj = [z]
    for t in range(horizon):
        cyto_t = cyto_fn(t, z)
        z_nbr = z[neighbors]
        pred = wm(z, gene_feat=gene_feat, drug_onehot=drug_onehot,
                  cyto_dose=cyto_t, z_nbr=z_nbr)
        z = pred["mu"]
        traj.append(z)
    return torch.stack(traj, dim=1)


# ------------------------------------------------------------------ MPC-CEM

@torch.no_grad()
def cem_plan(
    wm: WorldModel,
    z_t: torch.Tensor,          # (N, d)
    gene_feat: torch.Tensor,
    drug_onehot: torch.Tensor,
    z_goal: torch.Tensor,       # (d,)
    horizon: int = 5,
    n_samples: int = 500,
    n_elite: int = 50,
    n_iter: int = 3,
    n_cytokines: int = 8,
) -> torch.Tensor:              # (N, C) best first-step action
    N, d = z_t.shape
    C = n_cytokines

    # Use mean cell state as representative for CEM planning
    z_mean = z_t.mean(0, keepdim=True)             # (1, d)
    g_mean = gene_feat.mean(0, keepdim=True)
    dr_mean = drug_onehot.mean(0, keepdim=True)

    mu = torch.zeros(horizon, C)
    std = torch.ones(horizon, C) * 0.5

    for _ in range(n_iter):
        eps = torch.randn(n_samples, horizon, C)
        seqs = mu.unsqueeze(0) + std.unsqueeze(0) * eps
        seqs = seqs.clamp(-2.0, 2.0)

        # Roll out all samples from the mean cell state
        z_rep = z_mean.expand(n_samples, -1).clone()    # (S, d)
        g_rep = g_mean.expand(n_samples, -1)
        dr_rep = dr_mean.expand(n_samples, -1)

        z_cur = z_rep
        for h in range(horizon):
            cyto_h = seqs[:, h, :]                       # (S, C)
            # Self-neighbor: each sample sees its own state as neighbor
            z_nbr_h = z_cur.unsqueeze(1)                 # (S, 1, d)
            pred = wm(z_cur, gene_feat=g_rep, drug_onehot=dr_rep,
                      cyto_dose=cyto_h, z_nbr=z_nbr_h)
            z_cur = pred["mu"]

        dist = (z_cur - z_goal.unsqueeze(0)).norm(dim=-1)   # (S,)
        elite_idx = dist.topk(n_elite, largest=False).indices
        elite_seqs = seqs[elite_idx]
        mu = elite_seqs.mean(0)
        std = elite_seqs.std(0).clamp(min=0.05)

    best_first = mu[0:1].expand(N, -1)
    return best_first


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="iwm/configs/toy.yaml")
    ap.add_argument("--ckpt", default="results/toy_run/wm.pt")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--n-cells", type=int, default=64)
    ap.add_argument("--out", default="results/mpc_demo")
    ap.add_argument("--cem-samples", type=int, default=2000)
    ap.add_argument("--cem-elite", type=int, default=200)
    ap.add_argument("--cem-iter", type=int, default=5)
    ap.add_argument("--cem-horizon", type=int, default=3)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    conf = yaml.safe_load(Path(args.config).read_text())
    d = conf["data"]
    H = args.horizon
    N = args.n_cells
    C = d["n_cytokines"]

    wm = load_wm(args.ckpt, conf)

    # Generate synthetic population
    gen_cfg = SynthConfig(
        n_cells=N, n_cell_types=d["n_cell_types"],
        n_genes_pert=d["n_genes_pert"], n_drugs=d["n_drugs"],
        n_cytokines=C, latent_dim=d["latent_dim"],
        gene_feature_dim=d.get("gene_feature_dim", 8),
        trajectory_len=H, dt=d["dt"],
        neighbor_k=d["neighbor_k"], noise_std=d["noise_std"],
        coupling_strength=d["coupling_strength"],
        nonlinearity=d.get("nonlinearity", "tanh"),
        nonlinearity_scale=d.get("nonlinearity_scale", 3.0),
        seed=42,
    )
    gen = ThreePillarSynth(gen_cfg)
    s = gen.sample("iid")

    z0 = torch.from_numpy(s["z_seq"][:, 0])
    gene_feat = torch.from_numpy(s["gene_feat"])
    drug_onehot = torch.from_numpy(s["drug_onehot"])
    neighbors = torch.from_numpy(s["neighbors"])

    # Goal state: mean of cells after H steps with strong IL-2 stimulus
    # (represents "effector-like" target state)
    strong_cyto = np.zeros((N, H, C), dtype=np.float32)
    strong_cyto[:, :, 0] = 1.0   # IL-2-like, full dose throughout
    strong_cyto[:, :, 1] = 0.5   # IFN-γ-like
    strong_traj = wm.rollout(
        z0, gene_feat, drug_onehot,
        torch.from_numpy(strong_cyto),
        z_nbr_seq=None,
    )
    z_goal = strong_traj[:, -1].mean(0)   # (d,) mean of all cells at end
    print(f"[mpc] goal state norm: {z_goal.norm():.3f}")

    # ---------- run four policies ----------
    policies = {}

    # B0: zero cytokine
    zero_cyto = lambda t, z: torch.zeros(z.shape[0], C)
    policies["B0_no_action"] = rollout_policy(
        wm, z0, gene_feat, drug_onehot, neighbors, zero_cyto, H)

    # B1: random cytokine each step
    rng = np.random.default_rng(0)
    rand_seqs = torch.from_numpy(rng.standard_normal((H, N, C)).astype(np.float32) * 0.5)
    def rand_cyto(t, z): return rand_seqs[t]
    policies["B1_random"] = rollout_policy(
        wm, z0, gene_feat, drug_onehot, neighbors, rand_cyto, H)

    # B3: fixed IL-2 heuristic (dim 0 = 1.0)
    fixed_dose = torch.zeros(N, C); fixed_dose[:, 0] = 1.0
    def fixed_cyto(t, z): return fixed_dose
    policies["B3_IL2_fixed"] = rollout_policy(
        wm, z0, gene_feat, drug_onehot, neighbors, fixed_cyto, H)

    # MPC-CEM: receding horizon
    print("[mpc] running MPC-CEM...")
    z_cur = z0.clone()
    mpc_traj = [z_cur]
    for t in range(H):
        a_star = cem_plan(
            wm, z_cur, gene_feat, drug_onehot, z_goal,
            horizon=args.cem_horizon, n_samples=args.cem_samples,
            n_elite=args.cem_elite, n_iter=args.cem_iter, n_cytokines=C,
        )
        z_nbr = z_cur[neighbors]
        pred = wm(z_cur, gene_feat=gene_feat, drug_onehot=drug_onehot,
                  cyto_dose=a_star, z_nbr=z_nbr)
        z_cur = pred["mu"]
        mpc_traj.append(z_cur)
        print(f"  step {t+1}/{H}  dist_to_goal={( z_cur - z_goal).norm(dim=-1).mean():.3f}")
    policies["MPC_CEM"] = torch.stack(mpc_traj, dim=1)

    # ---------- results table ----------
    print("\n=== Goal Distance (mean over cells, final step) ===")
    lines = [f"{'Policy':<20}  {'Final dist':>12}  {'% reduction':>12}"]
    b0_dist = (policies["B0_no_action"][:, -1] - z_goal).norm(dim=-1).mean().item()
    for name, traj in policies.items():
        dist = (traj[:, -1] - z_goal).norm(dim=-1).mean().item()
        reduction = (b0_dist - dist) / b0_dist * 100
        lines.append(f"{name:<20}  {dist:>12.4f}  {reduction:>11.1f}%")
    table = "\n".join(lines)
    print(table)
    (out_dir / "results_table.txt").write_text(table)

    # ---------- PCA visualization ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Fit PCA on all trajectories combined
        all_z = np.concatenate([
            t.detach().numpy().reshape(-1, d["latent_dim"]) for t in policies.values()
        ] + [z_goal.unsqueeze(0).numpy()], axis=0)
        pca = PCA(n_components=2)
        pca.fit(all_z)

        colors = {"B0_no_action": "#aaaaaa", "B1_random": "#f4a261",
                  "B3_IL2_fixed": "#2a9d8f", "MPC_CEM": "#e63946"}
        fig, ax = plt.subplots(figsize=(8, 6))

        for name, traj in policies.items():
            # mean trajectory over cells
            mean_traj = traj.detach().mean(0).numpy()         # (H+1, d)
            proj = pca.transform(mean_traj)
            ax.plot(proj[:, 0], proj[:, 1], "-o", color=colors[name],
                    label=name, linewidth=2, markersize=4, alpha=0.85)
            ax.annotate("▶", xy=proj[-1], color=colors[name], fontsize=12,
                        ha="center", va="center")

        # Mark start and goal
        start_proj = pca.transform(z0.mean(0, keepdim=True).numpy())
        goal_proj = pca.transform(z_goal.unsqueeze(0).numpy())
        ax.scatter(*start_proj[0], s=120, marker="o", color="black", zorder=5, label="Start (z0)")
        ax.scatter(*goal_proj[0], s=180, marker="*", color="gold",
                   edgecolors="black", zorder=5, label="Goal (effector)")

        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
        ax.set_title("IWM MPC-CEM vs Baselines — Latent Trajectory (PCA)")
        ax.legend(loc="best", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "trajectory_pca.png", dpi=150)
        print(f"\n[mpc] saved {out_dir / 'trajectory_pca.png'}")

        # ---------- distance-to-goal over time ----------
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        for name, traj in policies.items():
            dists = (traj.detach() - z_goal).norm(dim=-1).mean(0).numpy()
            ax2.plot(range(H + 1), dists, "-o", color=colors[name],
                     label=name, linewidth=2, markersize=4)
        ax2.axhline(0, color="gold", linestyle="--", linewidth=1, label="Goal")
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Mean distance to goal state")
        ax2.set_title("Distance to Goal Over Time")
        ax2.legend(fontsize=9)
        fig2.tight_layout()
        fig2.savefig(out_dir / "goal_distance.png", dpi=150)
        print(f"[mpc] saved {out_dir / 'goal_distance.png'}")

    except ImportError:
        print("[mpc] matplotlib not found — skipping plots")

    print(f"\n[mpc] done. results in {out_dir}/")


if __name__ == "__main__":
    main()
