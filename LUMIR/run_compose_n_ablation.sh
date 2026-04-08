#!/bin/bash
# Ablation: Adam + compose_n swept from 1 to 16.
#
# Usage:
#   bash run_compose_n_ablation.sh [output_dir] [max_n] [num_samples]
#
# Arguments:
#   output_dir   directory to write per-n .npy files (default: outputs/compose_n)
#   max_n        largest compose_n to test (default: 16)
#   num_samples  number of val pairs per run; omit or pass "" to use all 38

OUTPUT_DIR=${1:-"outputs/compose_n"}
MAX_N=${2:-16}
NUM_SAMPLES=${3:-""}

EXTRA_ARGS=""
if [ -n "$NUM_SAMPLES" ]; then
    EXTRA_ARGS="--num_samples $NUM_SAMPLES"
fi

echo "=== compose_n ablation  output_dir=$OUTPUT_DIR  max_n=$MAX_N ==="
echo ""

for n in $(seq 1 "$MAX_N"); do
    echo "--- compose_n=$n ---"
    python ablation_compose_n.py \
        --output_dir "$OUTPUT_DIR" \
        --compose_n "$n" \
        $EXTRA_ARGS
    echo ""
done

echo "=== Results ==="
python - "$OUTPUT_DIR" "$MAX_N" <<'EOF'
import numpy as np, os, sys

out_dir = sys.argv[1]
max_n   = int(sys.argv[2])

print(f"{'compose_n':>10}  {'mean':>7}  {'std':>7}  {'min':>7}  {'max':>7}  {'pairs':>6}")
print("-" * 58)
best_n, best_dice = -1, -1.0
for n in range(1, max_n + 1):
    path = os.path.join(out_dir, f"adam_compose_n{n}_dice_scores.npy")
    if not os.path.exists(path):
        print(f"{n:>10}  (missing)")
        continue
    arr = np.load(path)   # shape [pairs, n_labels]
    m   = arr.mean()
    s   = arr.std()
    lo  = arr.mean(axis=1).min()
    hi  = arr.mean(axis=1).max()
    print(f"{n:>10}  {m:.4f}  {s:.4f}  {lo:.4f}  {hi:.4f}  {len(arr):>6}")
    if m > best_dice:
        best_dice, best_n = m, n
print("-" * 58)
print(f"Best: compose_n={best_n}  mean_dice={best_dice:.4f}")
EOF
