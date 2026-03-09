#!/bin/bash
# Compare best Levenberg config vs Adam on the full OASIS test set.
# Requires tune_levenberg.py to have completed and written best_config.json.
#
# Usage:
#   bash compare_optimizers.sh [output_dir] [gpu_id]
#   e.g. bash compare_optimizers.sh outputs/compare 4

OUTPUT_DIR=${1:-"outputs/compare"}
GPU=${2:-"4"}
BEST_CONFIG="outputs/tune_levenberg/best_config.json"

if [ ! -f "$BEST_CONFIG" ]; then
    echo "ERROR: $BEST_CONFIG not found. Run tune_levenberg.py first."
    exit 1
fi

echo "=== Adam (reset_step=True) ==="
CUDA_VISIBLE_DEVICES=$GPU conda run -n fireants python ablation_optimizer.py \
    --output_dir "$OUTPUT_DIR" \
    --optimizer adam

echo ""
echo "=== Levenberg (best tuned config) ==="
CUDA_VISIBLE_DEVICES=$GPU conda run -n fireants python ablation_optimizer.py \
    --output_dir "$OUTPUT_DIR" \
    --optimizer levenberg \
    --best_config_json "$BEST_CONFIG"

echo ""
echo "=== Results ==="
conda run -n fireants python - <<'EOF'
import numpy as np, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "outputs/compare"
for tag in ["greedy_adam", "greedy_levenberg"]:
    path = os.path.join(d, f"{tag}_dice_scores.npy")
    if os.path.exists(path):
        arr = np.load(path)
        print(f"{tag}: mean={arr.mean():.4f}  std={arr.mean(1).std():.4f}  n={len(arr)}")
    else:
        print(f"{tag}: not found at {path}")
EOF
