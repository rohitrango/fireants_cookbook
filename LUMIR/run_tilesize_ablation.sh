#!/bin/bash
# Sweep tile_size 1..10 on LUMIR val set (38 pairs).
# Each run is sequential; ~15-20 min per tile_size on an A6000.
# Logs go to outputs/tilesize_ablation/tilesize_<k>.log

set -e
OUTPUT_DIR="outputs/tilesize_ablation"
mkdir -p "$OUTPUT_DIR"

cd "$(dirname "$0")"

for K in 1 2 3 4 5 6 7 8 9 10; do
    LOG="$OUTPUT_DIR/tilesize_${K}.log"
    echo "===== tile_size=${K} =====" | tee -a "$LOG"
    python ablation_tilesize.py \
        --tile_size "$K" \
        --output_dir "$OUTPUT_DIR" \
        2>&1 | tee -a "$LOG"
    echo "" | tee -a "$LOG"
done

echo "All done. Results in $OUTPUT_DIR/"
