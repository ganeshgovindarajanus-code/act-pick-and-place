# ACT: Action Chunking with Transformers — Pick-and-Place

Implementation of [Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705) (Zhao et al. 2023) applied to a simulated **Franka Panda pick-and-place** task using [panda-gym](https://github.com/qgallouedec/panda-gym) (PyBullet).

---

## Overview

| Component | Description |
|-----------|-------------|
| **Environment** | `PandaPickAndPlace-v3` (panda-gym v3, PyBullet) |
| **Expert** | Phase-based IK scripted policy (end-effector displacement) |
| **Model** | ACT: CVAE encoder + Transformer decoder |
| **Action space** | 4D continuous: `[dx, dy, dz, gripper]` ∈ `[-1, 1]` |
| **Observation** | 28D: proprioception (25) + goal position (3) |
| **Chunk size** | 20 future actions per prediction |

---

## Project Structure

```
act_assignment/
├── configs/
│   └── config.yaml          # All hyperparameters
├── src/
│   ├── environment.py       # PandaPickAndPlace-v3 wrapper
│   ├── expert_policy.py     # Scripted phase-based expert
│   ├── collect_data.py      # Demonstration collection → HDF5
│   ├── dataset.py           # PyTorch Dataset for training
│   ├── model.py             # ACT model (CVAE + Transformer)
│   ├── train.py             # Training loop with checkpointing
│   ├── evaluate.py          # Evaluation + video recording
│   └── utils.py             # Plotting, sanity checks, utilities
├── data/                    # HDF5 demonstrations (generated)
├── checkpoints/             # Saved model checkpoints (generated)
├── plots/                   # Training curves (generated)
├── results/                 # Evaluation video + metrics (generated)
├── requirements.txt
└── README.md
```

---

## Setup

### 1. Clone and install

```bash
git clone https://github.com/<your-username>/act-pick-and-place.git
cd act-pick-and-place

# Create virtual environment (Python 3.10+)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Verify installation

```bash
python src/utils.py --sanity_check
```

Expected output: `All checks passed ✓`

---

## Running the Pipeline

### Step 1 — Collect Demonstrations

```bash
python src/collect_data.py --config configs/config.yaml
# Or override directly:
python src/collect_data.py --num_episodes 50 --success_only
```

This runs the scripted expert in PandaPickAndPlace-v3 for 50 episodes and saves everything (observations, actions, images) to `data/demonstrations.hdf5`.

**Expected output:**
```
=== Data Collection: target 50 episodes ===
Collecting demos: 100%|████| 50/50 [02:15<00:00]
Success rate: 86.00%  (43/50)
```

### Step 2 — Train

```bash
python src/train.py --config configs/config.yaml
# Or with overrides:
python src/train.py --epochs 1000 --batch_size 64 --kl_weight 10
```

Checkpoints are saved to `checkpoints/`. The best validation-loss checkpoint is saved as `checkpoints/best.pt`. Training curves are plotted to `plots/training_curves.png`.

**Key hyperparameters (see `configs/config.yaml`):**

| Parameter | Value | Description |
|-----------|-------|-------------|
| `chunk_size` | 20 | Actions predicted per step |
| `d_model` | 256 | Transformer hidden dim |
| `nhead` | 8 | Attention heads |
| `latent_dim` | 32 | CVAE latent dimension |
| `kl_weight` | 10.0 | β for KL loss |
| `lr` | 1e-4 | AdamW learning rate |
| `num_epochs` | 1000 | Training epochs |

### Step 3 — Evaluate

```bash
python src/evaluate.py --config configs/config.yaml \
    --checkpoint checkpoints/best.pt \
    --num_episodes 50
```

This evaluates the policy for 50 episodes with **temporal ensemble** (overlapping chunks averaged with exponential weights), records an MP4 video of the first 10 episodes, and saves metrics to `results/metrics.json`.

---

## ACT Architecture

```
                 ┌──────────────────────────────────────┐
  Training only  │  CVAE Encoder                        │
                 │  [CLS | obs | a_t … a_{t+k-1}]       │
                 │        ↓  TransformerEncoder          │
                 │       CLS → Linear → (μ, log σ²)     │
                 │              ↓ reparameterise          │
                 │              z ∈ ℝ³²                  │
                 └──────────────────────────────────────┘
                               ↓
  ┌──────────────────────────────────────────────────────┐
  │  Transformer Decoder                                  │
  │                                                       │
  │  memory = [Linear(obs) | Linear(z)]   (2 tokens)     │
  │  queries = learned action embeddings  (k tokens)      │
  │                                                       │
  │  TransformerDecoder(queries, memory)                  │
  │        ↓  Linear                                      │
  │  â_{t}, â_{t+1}, …, â_{t+k-1}                       │
  └──────────────────────────────────────────────────────┘

  Loss = L1(pred, target) + β · KL( q(z|obs,a) ‖ N(0,I) )
```

**Temporal ensemble at inference:** Each predicted chunk contributes to future timesteps with exponential weights. Actions are averaged across overlapping chunks, producing smoother trajectories.

---

## Results

| Metric | Value |
|--------|-------|
| Success rate | **XX%** (XX/50 episodes) |
| Avg episode length | **XX.X** steps |
| Std episode length | **XX.X** steps |

*(Fill in after running evaluation)*

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `pybullet` not rendering | Run headless: set `render_mode="rgb_array"` |
| CUDA out of memory | Reduce `batch_size` in config.yaml |
| Low success rate | Increase `num_episodes` to 100, set `success_only: true` |
| Training diverges | Reduce `kl_weight` to 1.0 for early epochs |

---

## Citation

```bibtex
@article{zhao2023learning,
  title   = {Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware},
  author  = {Zhao, Tony Z and Kumar, Vikash and Levine, Sergey and Finn, Chelsea},
  journal = {arXiv:2304.13705},
  year    = {2023}
}
```
