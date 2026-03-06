#!/bin/bash
# Ablation study: reset_step True vs False on OASIS test set
# Usage: bash run_ablation.sh [output_dir]

OUTPUT_DIR=${1:-"outputs"}

echo "=== reset_step=True ==="
python register.py --output_dir "$OUTPUT_DIR" --reset_step

echo ""
echo "=== reset_step=False ==="
python register.py --output_dir "$OUTPUT_DIR" --no-reset_step

echo ""
echo "=== Results ==="
python - <<'EOF'
import numpy as np, os, sys
d = sys.argv[1] if len(sys.argv) > 1 else "outputs"
for tag in ["greedy_reset_step_True", "greedy_reset_step_False"]:
    path = os.path.join(d, f"{tag}_dice_scores.npy")
    if os.path.exists(path):
        arr = np.load(path)
        print(f"{tag}: mean={arr.mean():.4f}  std={arr.mean(1).std():.4f}  n={len(arr)}")
EOF
