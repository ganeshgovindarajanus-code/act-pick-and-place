"""
utils.py
Miscellaneous utilities for the ACT assignment.

Functions
---------
plot_from_json(path)        – Re-plot training curves from saved JSON
sanity_check(cfg_path)      – Verify environment + model forward pass without training
stitch_videos(paths, out)   – Concatenate MP4s into a single highlight reel
count_params(model)         – Pretty-print model parameter count
"""

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------

def plot_from_json(json_path: str, save_path: str = "plots/training_curves.png"):
    """Re-generate training curve plots from a saved loss_history.json."""
    with open(json_path) as f:
        hist = json.load(f)

    train_hist = hist["train"]
    val_hist   = hist["val"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, colour in zip(axes, ["total", "l1", "kl"],
                               ["steelblue", "seagreen", "tomato"]):
        t = [d[key] for d in train_hist]
        v = [d[key] for d in val_hist]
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
    print(f"Saved: {save_path}")


# ---------------------------------------------------------------------------

def sanity_check(cfg_path: str = "configs/config.yaml"):
    """
    Quick smoke-test: instantiate env + model, run one random episode,
    and verify the model forward pass produces the correct shapes.
    """
    import yaml
    import torch

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from src.environment import PickAndPlaceEnv
    from src.model       import ACT

    print("=== Sanity Check ===")

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    # Environment
    env = PickAndPlaceEnv(render_mode="rgb_array", max_episode_steps=50)
    obs, _ = env.reset()
    print(f"✓ Environment OK  | obs shape: {obs.shape}")
    frame = env.render()
    print(f"✓ Render OK       | frame shape: {frame.shape}")

    # Expert
    from src.expert_policy import ExpertPolicy
    expert = ExpertPolicy()
    action = expert.act(obs, env.get_ee_pos(), env.get_obj_pos(),
                        env.get_goal_pos(), env.get_fingers_width())
    print(f"✓ Expert OK       | action: {action}")
    env.close()

    # Model
    mc   = cfg["model"]
    obs_dim = env.OBS_DIM
    model = ACT(
        obs_dim=obs_dim,
        action_dim=cfg["environment"]["action_dim"],
        chunk_size=mc["chunk_size"],
        d_model=mc["d_model"],
        nhead=mc["nhead"],
        num_encoder_layers=mc["num_encoder_layers"],
        num_decoder_layers=mc["num_decoder_layers"],
        latent_dim=mc["latent_dim"],
    )
    B = 4
    k = mc["chunk_size"]
    obs_t   = torch.randn(B, obs_dim)
    acts    = torch.randn(B, k, cfg["environment"]["action_dim"])
    pred, mu, logvar = model(obs_t, acts)
    assert pred.shape   == (B, k, cfg["environment"]["action_dim"]), pred.shape
    assert mu.shape     == (B, mc["latent_dim"]),                    mu.shape
    assert logvar.shape == (B, mc["latent_dim"]),                    logvar.shape
    print(f"✓ Model OK        | pred: {pred.shape}, μ: {mu.shape}")

    total = sum(p.numel() for p in model.parameters())
    print(f"  Total params: {total:,}")
    print("\nAll checks passed ✓")


# ---------------------------------------------------------------------------

def stitch_videos(input_paths: list, output_path: str, fps: int = 30):
    """Concatenate multiple MP4 files into one."""
    import imageio
    writer = imageio.get_writer(output_path, fps=fps, quality=8)
    for path in input_paths:
        reader = imageio.get_reader(path)
        for frame in reader:
            writer.append_data(frame)
        reader.close()
    writer.close()
    print(f"Stitched video saved to: {output_path}")


# ---------------------------------------------------------------------------

def count_params(model) -> int:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params     : {total:,}")
    print(f"Trainable params : {trainable:,}")
    return total


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity_check", action="store_true")
    parser.add_argument("--plot",         default=None,
                        help="Path to loss_history.json")
    args = parser.parse_args()

    if args.sanity_check:
        sanity_check()
    if args.plot:
        plot_from_json(args.plot)
