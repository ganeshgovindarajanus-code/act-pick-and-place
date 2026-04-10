"""
dataset.py
PyTorch Dataset that reads HDF5 demonstrations and returns
(observation, action_chunk) pairs for ACT training.

Each sample:
    obs       – (obs_dim,) float32 — observation at timestep t
    actions   – (chunk_size, action_dim) float32 — actions [t, t+k)
                (padded with the last action if the episode is shorter)
"""

import os
import numpy as np
import h5py
import torch
from torch.utils.data import Dataset


class DemoDataset(Dataset):
    """
    Parameters
    ----------
    hdf5_path   : path to the HDF5 file written by collect_data.py
    chunk_size  : k – number of future actions per sample
    success_only: if True, skip episodes where attrs["success"] == False
    obs_normalise: if True, standardise observations online (fit on __init__)
    """

    def __init__(self,
                 hdf5_path:    str,
                 chunk_size:   int  = 20,
                 success_only: bool = False,
                 obs_normalise: bool = True):
        super().__init__()
        self.hdf5_path    = hdf5_path
        self.chunk_size   = chunk_size
        self.obs_normalise = obs_normalise

        # Build index: list of (episode_key, timestep_index)
        self.index  = []
        self.ep_obs = {}    # cache of raw arrays
        self.ep_act = {}

        with h5py.File(hdf5_path, "r") as f:
            for ep_key in sorted(f.keys()):
                ep = f[ep_key]
                if success_only and not ep.attrs.get("success", True):
                    continue
                obs  = ep["observations"][:]  # (T, obs_dim)
                acts = ep["actions"][:]       # (T, action_dim)
                self.ep_obs[ep_key] = obs
                self.ep_act[ep_key] = acts
                T = len(obs)
                for t in range(T):
                    self.index.append((ep_key, t))

        if len(self.index) == 0:
            raise RuntimeError(f"No valid episodes found in {hdf5_path}")

        # Compute normalisation statistics over all observations
        if obs_normalise:
            all_obs = np.concatenate(
                [v for v in self.ep_obs.values()], axis=0)   # (N, obs_dim)
            self.obs_mean = all_obs.mean(0).astype(np.float32)
            self.obs_std  = (all_obs.std(0) + 1e-8).astype(np.float32)
        else:
            dummy = next(iter(self.ep_obs.values()))
            self.obs_mean = np.zeros(dummy.shape[1], dtype=np.float32)
            self.obs_std  = np.ones(dummy.shape[1],  dtype=np.float32)

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        ep_key, t = self.index[idx]
        obs   = self.ep_obs[ep_key]   # (T, obs_dim)
        acts  = self.ep_act[ep_key]   # (T, action_dim)
        T     = len(obs)

        # Normalise observation
        obs_t = (obs[t] - self.obs_mean) / self.obs_std   # (obs_dim,)

        # Build action chunk [t, t+k), padding with last action
        end    = min(t + self.chunk_size, T)
        chunk  = acts[t:end]                              # (≤k, action_dim)
        if len(chunk) < self.chunk_size:
            pad   = np.tile(acts[-1], (self.chunk_size - len(chunk), 1))
            chunk = np.concatenate([chunk, pad], axis=0)  # (k, action_dim)

        return (
            torch.from_numpy(obs_t).float(),
            torch.from_numpy(chunk).float(),
        )

    # ------------------------------------------------------------------
    def get_stats(self):
        """Return normalisation stats for use during inference."""
        return {"mean": self.obs_mean.copy(), "std": self.obs_std.copy()}
