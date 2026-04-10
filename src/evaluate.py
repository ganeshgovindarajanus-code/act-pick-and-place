"""
evaluate.py
Evaluate a trained ACT policy on PandaPickAndPlace-v3.

Features
--------
• Temporal ensemble: overlapping action chunks are averaged with
  exponential weights (weight_decay controls recency bias).
• Records an MP4 video of the first `video_episodes` episodes.
• Prints a summary table: success rate, avg length, std deviation.

Usage
-----
    python src/evaluate.py --config configs/config.yaml
    python src/evaluate.py --checkpoint checkpoints/best.pt --num_episodes 50
"""

import argparse
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import yaml
import imageio

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.environment import PickAndPlaceEnv
from src.model       import ACT


# ---------------------------------------------------------------------------
# Temporal Ensemble
# ---------------------------------------------------------------------------

class TemporalEnsemble:
    """
    Maintain overlapping action chunks and return a weighted average.
    weight_decay < 1 gives more weight to more recent predictions.
    """

    def __init__(self, chunk_size: int, action_dim: int,
                 weight_decay: float = 0.01):
        self.k     = chunk_size
        self.decay = weight_decay
        # Weights for positions 0 … k-1 within a chunk
        self.weights = np.exp(-self.decay * np.arange(chunk_size))
        # Buffer: dict[future_step] → list of (weight, action)
        self.buffer: dict[int, list] = defaultdict(list)
        self.t = 0

    def reset(self):
        self.buffer.clear()
        self.t = 0

    def add_chunk(self, actions: np.ndarray):
        """Register a new chunk of k actions starting at current t."""
        for i, a in enumerate(actions):
            w = self.weights[i]
            self.buffer[self.t + i].append((w, a))

    def get_action(self) -> np.ndarray:
        """Return the ensemble action for current t, then advance t."""
        entries = self.buffer.pop(self.t, [])
        if not entries:
            raise RuntimeError("No actions in ensemble buffer")
        weights = np.array([w for w, _ in entries])
        actions = np.stack([a for _, a in entries])
        action  = (weights[:, None] * actions).sum(0) / weights.sum()
        self.t += 1
        return action


# ---------------------------------------------------------------------------
# Policy wrapper
# ---------------------------------------------------------------------------

class ACTPolicy:
    def __init__(self, model: ACT, obs_stats: dict,
                 device: torch.device,
                 use_ensemble: bool = True,
                 query_freq:   int  = 1,   # how often to re-query the model
                 weight_decay: float = 0.01):
        self.model       = model.eval()
        self.device      = device
        self.obs_mean    = torch.tensor(obs_stats["mean"], dtype=torch.float32, device=device)
        self.obs_std     = torch.tensor(obs_stats["std"],  dtype=torch.float32, device=device)
        self.use_ensemble = use_ensemble
        self.query_freq  = query_freq
        self.ensemble    = TemporalEnsemble(
            model.chunk_size, model.action_dim, weight_decay)
        self._step       = 0

    def reset(self):
        self.ensemble.reset()
        self._step = 0

    def act(self, obs_np: np.ndarray) -> np.ndarray:
        obs = torch.tensor(obs_np, dtype=torch.float32, device=self.device)
        obs = (obs - self.obs_mean) / self.obs_std

        # Query model every `query_freq` steps (or always when ensemble is empty)
        need_query = (self._step % self.query_freq == 0)
        if need_query or self._step == 0:
            with torch.no_grad():
                chunk = self.model.infer(obs)   # (k, action_dim)
            chunk_np = chunk.cpu().numpy()
            if self.use_ensemble:
                self.ensemble.add_chunk(chunk_np)
            else:
                self._last_chunk = chunk_np
                self._chunk_idx  = 0

        if self.use_ensemble:
            action = self.ensemble.get_action()
        else:
            action = self._last_chunk[self._chunk_idx]
            self._chunk_idx = min(self._chunk_idx + 1, len(self._last_chunk) - 1)

        self._step += 1
        return np.clip(action, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(cfg: dict,
             checkpoint_path:  str,
             num_episodes:     int,
             video_episodes:   int   = 10,
             video_path:       str   = "results/evaluation.mp4",
             use_ensemble:     bool  = True):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load checkpoint ───────────────────────────────────────────────
    ck = torch.load(checkpoint_path, map_location=device)

    obs_dim  = ck["obs_dim"]
    mc       = ck["cfg"]["model"]

    model = ACT(
        obs_dim=obs_dim,
        action_dim=ck["cfg"]["environment"]["action_dim"],
        chunk_size=mc["chunk_size"],
        d_model=mc["d_model"],
        nhead=mc["nhead"],
        num_encoder_layers=mc["num_encoder_layers"],
        num_decoder_layers=mc["num_decoder_layers"],
        latent_dim=mc["latent_dim"],
        dropout=0.0,  # no dropout at inference
    ).to(device)
    model.load_state_dict(ck["model"])

    stats_path = os.path.join(os.path.dirname(checkpoint_path), "obs_stats.npy")
    obs_stats  = np.load(stats_path, allow_pickle=True).item()

    policy = ACTPolicy(model, obs_stats, device,
                       use_ensemble=use_ensemble,
                       query_freq=mc["chunk_size"] // 2)

    # ── Environment ───────────────────────────────────────────────────
    max_steps = cfg["environment"]["max_episode_steps"]
    env = PickAndPlaceEnv(render_mode="rgb_array", max_episode_steps=max_steps)

    successes    = 0
    ep_lengths   = []
    record_frames = []
    recording    = 0

    print(f"\n=== Evaluating {num_episodes} episodes ===\n")
    for ep in range(num_episodes):
        obs, _  = env.reset()
        policy.reset()
        done     = False
        step     = 0
        ep_frames = []

        while not done:
            action = policy.act(obs)
            obs, _reward, done, _info = env.step(action)
            step += 1

            if recording < video_episodes:
                frame = env.render()
                if frame is not None:
                    ep_frames.append(frame)

        success = env.is_success()
        if success:
            successes += 1
        ep_lengths.append(step)

        if recording < video_episodes:
            record_frames.extend(ep_frames)
            recording += 1

        if (ep + 1) % 10 == 0:
            sr = successes / (ep + 1)
            print(f"  Episode {ep+1:3d}/{num_episodes} | "
                  f"success_rate={sr:.2%} | last={'✓' if success else '✗'}")

    env.close()

    # ── Save video ────────────────────────────────────────────────────
    if record_frames:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        fps = cfg["evaluation"].get("fps", 30)
        imageio.mimwrite(video_path, record_frames, fps=fps, quality=8)
        print(f"\nVideo saved: {video_path}")

    # ── Metrics ───────────────────────────────────────────────────────
    lengths = np.array(ep_lengths)
    print("\n" + "=" * 50)
    print("EVALUATION RESULTS")
    print("=" * 50)
    print(f"  Episodes          : {num_episodes}")
    print(f"  Success rate      : {successes/num_episodes:.2%}  ({successes}/{num_episodes})")
    print(f"  Avg episode length: {lengths.mean():.1f} steps")
    print(f"  Std episode length: {lengths.std():.1f} steps")
    print(f"  Min / Max length  : {lengths.min()} / {lengths.max()}")
    print("=" * 50)

    # Save metrics JSON
    import json
    metrics = {
        "num_episodes":    num_episodes,
        "successes":       successes,
        "success_rate":    successes / num_episodes,
        "avg_length":      float(lengths.mean()),
        "std_length":      float(lengths.std()),
        "min_length":      int(lengths.min()),
        "max_length":      int(lengths.max()),
        "episode_lengths": ep_lengths,
    }
    metrics_path = os.path.join(os.path.dirname(video_path), "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved: {metrics_path}")

    return metrics


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",       default="configs/config.yaml")
    parser.add_argument("--checkpoint",   default=None)
    parser.add_argument("--num_episodes", type=int, default=None)
    parser.add_argument("--no_ensemble",  action="store_true")
    parser.add_argument("--video_eps",    type=int, default=10,
                        help="How many episodes to record for video")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    ckpt = args.checkpoint or cfg["evaluation"]["checkpoint"]
    n    = args.num_episodes or cfg["evaluation"]["num_episodes"]
    vid  = cfg["evaluation"]["video_path"]

    evaluate(cfg, ckpt, n,
             video_episodes=args.video_eps,
             video_path=vid,
             use_ensemble=not args.no_ensemble)


if __name__ == "__main__":
    main()
