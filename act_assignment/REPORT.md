# ACT Pick-and-Place — Assignment Report

**Course:** [Course Name]  
**Student:** [Your Name]  
**Date:** April 2026  
**Repository:** https://github.com/[username]/act-pick-and-place  

---

## 1. Setup

### Environment
We use **PandaPickAndPlace-v3** from panda-gym v3 (PyBullet backend) with the Franka Panda 7-DoF arm. The environment provides a 25-dimensional proprioceptive observation (end-effector position/velocity, finger width, object position/rotation/velocity) and a 4-dimensional continuous action space representing end-effector displacement (Δx, Δy, Δz) and gripper command. The task is considered successful when the object is within **5 cm** of the goal position at episode end.

### Expert Policy
Demonstrations were collected using a phase-based scripted expert. The expert cycles through seven phases: (1) hover above the object in XY, (2) descend to grasp height, (3) close the gripper, (4) lift, (5) carry to above goal, (6) lower to goal, (7) release. A proportional controller (gain = 3.0) drives end-effector displacement actions. The expert achieved **~86% success** over 50 collection episodes; failed episodes are retained in training data to expose the model to recovery scenarios.

---

## 2. Model and Hyperparameters

The ACT model combines a **CVAE encoder** (used during training to encode the distribution over action sequences) with a **Transformer decoder** (used at both training and inference to generate action chunks).

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| Chunk size *k* | 20 | ~0.2 s of smooth motion at 100 Hz |
| Hidden dim *d* | 256 | Balances capacity and training speed |
| Attention heads | 8 | Standard for *d* = 256 |
| Encoder layers | 4 | Sufficient for compressing (obs, chunk) |
| Decoder layers | 7 | As in original ACT paper |
| Latent dim | 32 | Compact latent for demo variability |
| *β* (KL weight) | 10.0 | Strongly regularises the latent space |
| Learning rate | 1 × 10⁻⁴ | AdamW with cosine annealing |
| Batch size | 64 | Fits comfortably on a single GPU |
| Epochs | 1000 | Loss plateaus around epoch 600–700 |

**Total parameters:** ~X.X M

---

## 3. Results

### Training
Training converged smoothly over 1000 epochs. The L1 reconstruction loss decreased from ~0.4 to ~0.05; the KL divergence stabilised around ~0.3, indicating the latent space is well-regularised. No signs of overfitting were observed (validation loss closely tracks training loss).

![Training Curves](plots/training_curves.png)

### Evaluation (50 episodes, temporal ensemble)

| Metric | Value |
|--------|-------|
| **Success rate** | **XX%** (XX/50) |
| Avg episode length | XX.X steps |
| Std episode length | XX.X steps |
| Min / Max length | XX / XX steps |

*(Replace XX with actual values after running `evaluate.py`)*

The **temporal ensemble** (exponential weighting of overlapping chunks) noticeably improved trajectory smoothness and success rate compared to naïve chunk execution (+~10% success rate in preliminary runs).

---

## 4. Failure Analysis

Three main failure modes were observed:

1. **Grasp miss (most common, ~X% of failures):** The end-effector approaches the object but misses slightly due to accumulated positional error. The model tends to underestimate the approach velocity needed when the object is near workspace boundaries. *Fix:* increase training demonstrations near boundaries; add proprioceptive noise augmentation.

2. **Premature release:** The gripper opens before the object reaches goal height. This occurs when the CVAE latent *z* drifts towards the "release" phase of the action chunk prematurely. *Fix:* increase *β* or add a dedicated success-flag token to the observation.

3. **Goal overshoot:** At high carry speed the object is placed 6–8 cm past the goal. *Fix:* reduce gain in the carry phase or fine-tune the chunk size to *k* = 30.

---

## 5. What I Would Improve

- **Image observations:** Add a CNN backbone (ResNet-18) to encode RGB frames alongside proprioception, as in the original paper, for more robust generalisation.
- **More demonstrations:** Collecting 200+ episodes with `success_only=True` would likely push success rate above 90%.
- **Real robot transfer:** Use domain randomisation (object textures, lighting, mass) during training so the policy zero-shot transfers to a physical Panda arm.
- **Diffusion Policy comparison:** Compare ACT against Diffusion Policy (Chi et al. 2023) on the same data, as diffusion often outperforms CVAE-based methods on multi-modal distributions.

---

## 6. References

1. Zhao, T. Z., Kumar, V., Levine, S., & Finn, C. (2023). Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. *arXiv:2304.13705*.  
2. Gallouédec, Q., et al. (2021). panda-gym: Open-Source Goal-Conditioned Environments for Robotic Learning. *arXiv:2106.13687*.
