#!/bin/bash
# Wait for register.py to finish, then run evaluation and update LOGBOOK.md
LOGFILE="run_val.log"
PID=2957341
echo "Monitoring PID $PID..."
while kill -0 $PID 2>/dev/null; do
    DONE=$(grep -c "Saved warp" $LOGFILE 2>/dev/null || echo 0)
    echo "  Pairs done: $DONE / 10"
    sleep 30
done
echo "Registration complete. Running evaluation..."
python3 evaluate.py --dataroot /mnt/rohit_data2/NLST/NLST --output_dir outputs 2>&1 | tee eval_results.txt
echo "Evaluation done."
