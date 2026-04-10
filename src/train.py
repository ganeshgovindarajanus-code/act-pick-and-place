"""
train.py
Train the ACT policy on collected demonstrations.

Usage
-----
    python src/train.py --config configs/config.yaml
    python src/train.py --epochs 500 --batch_size 32 --kl_weight 5.0
"""

import argparse
import os
import sys
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.dataset import DemoDataset
from src.model   import ACT, act_loss


# ---------------------------------------------------------------------------

def build_model(cfg: dict, obs_dim: int) -> ACT:
    mc = cfg["model"]
    return ACT(
        obs_dim=obs_dim,
        action_dim=cfg["environment"]["action_dim"],
        chunk_size=mc["chunk_size"],
        d_model=mc["d_model"],
        nhead=mc["nhead"],
        num_encoder_layers=mc["num_encoder_layers"],
        num_decoder_layers=mc["num_decoder_layers"],
        latent_dim=mc["latent_dim"],
        dropout=mc["dropout"],
    )


# ---------------------------------------------------------------------------

def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, model: ACT, optimiser):
    ck = torch.load(path, map_location="cpu")
    model.load_state_dict(ck["model"])
    optimiser.load_state_dict(ck["optimiser"])
    return ck.get("epoch", 0), ck.get("best_loss", float("inf"))


# ---------------------------------------------------------------------------

def plot_losses(train_losses, val_losses, save_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for ax, key, colour in zip(
        axes,
        ["total", "l1", "kl"],
        ["steelblue", "seagreen", "tomato"]
    ):
        t = [d[key] for d in train_losses]
        v = [d[key] for d in val_losses]
        epochs = range(1, len(t) + 1)
        ax.plot(epochs, t, label="train", color=colour)
        ax.plot(epochs, v, label="val",   color=colour, linestyle="--", alpha=0.7)
        ax.set_title(f"{key.upper()} loss")
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.suptitle("ACT Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Training curves saved to: {save_path}")


# ---------------------------------------------------------------------------

def run_epoch(model, loader, optimiser, device,
              kl_weight, l1_weight, training: bool):
    model.train(training)
    tot = l1_sum = kl_sum = 0.0
    ctx = torch.enable_grad() if training else torch.no_grad()

    with ctx:
        for obs, actions in loader:
            obs     = obs.to(device)
            actions = actions.to(device)

            pred, mu, logvar = model(obs, actions)
            loss, l1, kl     = act_loss(pred, actions, mu, logvar,
                                        kl_weight, l1_weight)

            if training:
                optimiser.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimiser.step()

            tot    += loss.item()
            l1_sum += l1.item()
            kl_sum += kl.item()

    n = len(loader)
    return {"total": tot / n, "l1": l1_sum / n, "kl": kl_sum / n}


# ---------------------------------------------------------------------------

def train(cfg: dict):
    tc   = cfg["training"]
    seed = tc.get("seed", 42)
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Dataset ───────────────────────────────────────────────────────
    dataset = DemoDataset(
        hdf5_path=cfg["data_collection"]["save_path"],
        chunk_size=cfg["model"]["chunk_size"],
        obs_normalise=True,
    )
    val_size   = max(1, int(0.1 * len(dataset)))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(seed))

    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"],
                              shuffle=True,  num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=tc["batch_size"],
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"Dataset: {train_size} train, {val_size} val samples")

    # ── Model ─────────────────────────────────────────────────────────
    obs_dim = dataset[0][0].shape[0]
    model   = build_model(cfg, obs_dim).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {total_params:,}")

    optimiser = torch.optim.AdamW(
        model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=tc["num_epochs"], eta_min=tc["lr"] * 0.01)

    # ── Training loop ─────────────────────────────────────────────────
    best_val   = float("inf")
    ckpt_dir   = tc["checkpoint_dir"]
    train_hist = []
    val_hist   = []

    # Save normalisation stats alongside checkpoints
    os.makedirs(ckpt_dir, exist_ok=True)
    stats = dataset.get_stats()
    np.save(os.path.join(ckpt_dir, "obs_stats.npy"), stats)

    print(f"\nStarting training for {tc['num_epochs']} epochs …\n")
    start = time.time()

    for epoch in range(1, tc["num_epochs"] + 1):
        tr = run_epoch(model, train_loader, optimiser, device,
                       tc["kl_weight"], tc["l1_weight"], training=True)
        vl = run_epoch(model, val_loader,   optimiser, device,
                       tc["kl_weight"], tc["l1_weight"], training=False)
        scheduler.step()

        train_hist.append(tr)
        val_hist.append(vl)

        is_best = vl["total"] < best_val
        if is_best:
            best_val = vl["total"]

        # Progress print
        if epoch % 10 == 0 or epoch == 1:
            lr = optimiser.param_groups[0]["lr"]
            print(f"Epoch {epoch:4d}/{tc['num_epochs']} | "
                  f"train {tr['total']:.4f} (l1={tr['l1']:.4f} kl={tr['kl']:.4f}) | "
                  f"val {vl['total']:.4f} | lr={lr:.2e}"
                  + (" ← best" if is_best else ""))

        # Save checkpoints
        state = {
            "epoch":     epoch,
            "model":     model.state_dict(),
            "optimiser": optimiser.state_dict(),
            "best_loss": best_val,
            "cfg":       cfg,
            "obs_dim":   obs_dim,
        }
        if is_best:
            save_checkpoint(state, os.path.join(ckpt_dir, "best.pt"))
        if epoch % tc.get("save_every", 50) == 0:
            save_checkpoint(state, os.path.join(ckpt_dir, f"epoch_{epoch:04d}.pt"))

    elapsed = time.time() - start
    print(f"\nTraining finished in {elapsed/60:.1f} min. Best val loss: {best_val:.4f}")

    # ── Save final checkpoint & loss history ──────────────────────────
    save_checkpoint(state, os.path.join(ckpt_dir, "last.pt"))

    hist_path = os.path.join(ckpt_dir, "loss_history.json")
    with open(hist_path, "w") as f:
        json.dump({"train": train_hist, "val": val_hist}, f)

    plot_losses(train_hist, val_hist,
                save_path="plots/training_curves.png")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="configs/config.yaml")
    parser.add_argument("--epochs",     type=int,   default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--kl_weight",  type=float, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs:     cfg["training"]["num_epochs"]  = args.epochs
    if args.batch_size: cfg["training"]["batch_size"]  = args.batch_size
    if args.lr:         cfg["training"]["lr"]          = args.lr
    if args.kl_weight:  cfg["training"]["kl_weight"]   = args.kl_weight

    train(cfg)


if __name__ == "__main__":
    main()
