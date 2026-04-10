#!/usr/bin/env bash
# run_all.sh – Run the full ACT pipeline end-to-end
# Usage: bash run_all.sh [num_episodes] [num_epochs]
set -e

NUM_EPISODES=${1:-50}
NUM_EPOCHS=${2:-1000}

echo "=========================================="
echo "  ACT Pick-and-Place — Full Pipeline"
echo "  Episodes: $NUM_EPISODES | Epochs: $NUM_EPOCHS"
echo "=========================================="

# 0. Sanity check
echo -e "\n[0/4] Sanity check..."
python src/utils.py --sanity_check

# 1. Collect demonstrations
echo -e "\n[1/4] Collecting $NUM_EPISODES demonstrations..."
python src/collect_data.py \
    --config configs/config.yaml \
    --num_episodes "$NUM_EPISODES"

# 2. Train
echo -e "\n[2/4] Training ACT for $NUM_EPOCHS epochs..."
python src/train.py \
    --config configs/config.yaml \
    --epochs "$NUM_EPOCHS"

# 3. Evaluate
echo -e "\n[3/4] Evaluating trained policy (50 episodes)..."
python src/evaluate.py \
    --config configs/config.yaml \
    --checkpoint checkpoints/best.pt \
    --num_episodes 50

# 4. Plot training curves from JSON (in case you want to regenerate)
echo -e "\n[4/4] Regenerating training curves..."
python src/utils.py --plot checkpoints/loss_history.json

echo -e "\n=========================================="
echo "  Done! Check:"
echo "  • plots/training_curves.png"
echo "  • results/evaluation.mp4"
echo "  • results/metrics.json"
echo "  • checkpoints/best.pt"
echo "=========================================="
