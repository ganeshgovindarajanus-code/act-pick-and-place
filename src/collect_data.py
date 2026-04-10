"""
collect_data.py
Run the scripted expert in PandaPickAndPlace-v3 and save demonstrations
as an HDF5 file (compatible with the ACT training dataset).

Usage
-----
    python src/collect_data.py --config configs/config.yaml
    python src/collect_data.py --num_episodes 100 --success_only
"""

import argparse
import os
import sys
import time

import h5py
import numpy as np
import yaml
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src.environment  import PickAndPlaceEnv
from src.expert_policy import ExpertPolicy


# ---------------------------------------------------------------------------

def collect_episode(env: PickAndPlaceEnv,
                    expert: ExpertPolicy,
                    max_steps: int,
                    collect_images: bool = True):
    """
    Roll out one expert episode.

    Returns
    -------
    dict with keys:
        observations  – (T, obs_dim) float32
        actions       – (T, action_dim) float32
        images        – (T, H, W, 3) uint8  (if collect_images)
        success       – bool
    """
    obs, _ = env.reset()
    expert.reset()

    observations = []
    actions      = []
    images       = []

    for _ in range(max_steps):
        ee_pos       = env.get_ee_pos()
        obj_pos      = env.get_obj_pos()
        goal_pos     = env.get_goal_pos()
        fingers_w    = env.get_fingers_width()

        action = expert.act(obs, ee_pos, obj_pos, goal_pos, fingers_w)

        observations.append(obs.copy())
        actions.append(action.copy())

        if collect_images:
            frame = env.render()
            if frame is not None:
                images.append(frame)

        obs, _reward, done, info = env.step(action)

        if done or expert.done:
            break

    success = env.is_success()

    result = {
        "observations": np.array(observations, dtype=np.float32),
        "actions":      np.array(actions,      dtype=np.float32),
        "success":      success,
    }
    if collect_images and images:
        result["images"] = np.array(images, dtype=np.uint8)

    return result


# ---------------------------------------------------------------------------

def collect_dataset(cfg: dict):
    num_episodes   = cfg["data_collection"]["num_episodes"]
    save_path      = cfg["data_collection"]["save_path"]
    max_steps      = cfg["environment"]["max_episode_steps"]
    success_only   = cfg["data_collection"].get("success_only", False)
    image_size     = tuple(cfg["data_collection"]["image_size"])

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    env    = PickAndPlaceEnv(render_mode="rgb_array",
                             max_episode_steps=max_steps,
                             image_size=image_size)
    expert = ExpertPolicy()

    saved      = 0
    attempts   = 0
    successes  = 0

    print(f"\n=== Data Collection: target {num_episodes} episodes ===")
    if success_only:
        print("(success_only=True – retrying failed episodes)")

    with h5py.File(save_path, "w") as f:
        pbar = tqdm(total=num_episodes, desc="Collecting demos")

        while saved < num_episodes:
            attempts += 1
            ep = collect_episode(env, expert, max_steps,
                                 collect_images=True)

            if success_only and not ep["success"]:
                continue   # discard and retry

            if ep["success"]:
                successes += 1

            # Write episode group
            grp = f.create_group(f"episode_{saved:04d}")
            grp.create_dataset("observations", data=ep["observations"],
                               compression="gzip")
            grp.create_dataset("actions",      data=ep["actions"],
                               compression="gzip")
            grp.attrs["success"] = ep["success"]
            grp.attrs["length"]  = len(ep["observations"])

            if "images" in ep:
                grp.create_dataset("images", data=ep["images"],
                                   compression="gzip")

            saved += 1
            pbar.update(1)
            pbar.set_postfix({"success_rate": f"{successes/saved:.2%}",
                              "attempts":     attempts})

        pbar.close()

    env.close()

    print(f"\nDone. Saved {saved} episodes to '{save_path}'.")
    print(f"Success rate: {successes/saved:.2%}  ({successes}/{saved})")
    print(f"Total attempts: {attempts}")


# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Collect ACT demonstrations")
    parser.add_argument("--config",       default="configs/config.yaml")
    parser.add_argument("--num_episodes", type=int, default=None)
    parser.add_argument("--success_only", action="store_true")
    parser.add_argument("--save_path",    default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.num_episodes:
        cfg["data_collection"]["num_episodes"] = args.num_episodes
    if args.success_only:
        cfg["data_collection"]["success_only"] = True
    if args.save_path:
        cfg["data_collection"]["save_path"] = args.save_path

    collect_dataset(cfg)


if __name__ == "__main__":
    main()
