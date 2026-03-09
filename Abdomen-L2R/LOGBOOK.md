# Abdomen-L2R Registration — Experiment Logbook

**Dataset:** Abdomen-L2R (MR→CT cross-modal), 4 labels (spleen, R-kidney, L-kidney, liver)
**Pipeline:** MomentsRegistration → AffineRegistration (mask-based) → GreedyRegistration (Anatomix features)
**Loss:** FusedCC (`smooth_nr=smooth_dr=1e-5`), `cc_kernel_size=11`
**Affine scales/iters:** `[4,2,1]` / `[200,100,30]`, `lr=3e-2`
**Deformable scales/iters:** `[6,4,2,1]` / `[200,200,100,20]`, `lr=0.5`
**Smoothing:** `smooth_grad_sigma=2.0`, `smooth_warp_sigma=1.0`
**Metric:** Mean Dice (4 labels, eps=1e-5), averaged over all pairs

---

## Experiment 1 — Optimizer Ablation: Adam-with-reset vs Levenberg-Marquardt

**Date:** 2026-03-09
**Script:** `ablation_optimizer.py`
**Features:** Anatomix (FusedCC loss on extracted features)

Run commands:
```bash
# Adam
python ablation_optimizer.py --optimizer adam \
    --output_dir outputs/ablation --dataroot /mnt/rohit_data2/Abdomen-L2R

# Levenberg (default params: lambda_init=0.1, increase=5.0, decrease=0.7)
python ablation_optimizer.py --optimizer levenberg \
    --output_dir outputs/ablation --dataroot /mnt/rohit_data2/Abdomen-L2R

# Levenberg (LUMIR-tuned params: lambda_init=0.01, increase=1.8, decrease=0.95)
python ablation_optimizer.py --optimizer levenberg \
    --lm_lambda_init 0.01 --lm_lambda_increase 1.8 --lm_lambda_decrease 0.95 \
    --output_dir outputs/ablation_lm_tuned --dataroot /mnt/rohit_data2/Abdomen-L2R
```

### Results

**48 pairs, 4 labels** (spleen, right kidney, left kidney, liver)

| Optimizer | Mean Dice | Std | Min | Max | Pairs won vs Adam |
|---|---|---|---|---|---|
| **Adam** (`reset_step=True`) | **0.7609** | 0.1495 | 0.1279 | 0.9191 | — |
| Levenberg (default: `λ_init=0.1, inc=5.0, dec=0.7`) | 0.6168 | 0.1187 | 0.2188 | 0.8566 | 2 / 48 |
| Levenberg (tuned: `λ_init=0.01, inc=1.8, dec=0.95`) | 0.7615 | 0.1516 | 0.1099 | 0.9207 | 25 / 48 |

**Per-label mean Dice:**

| Label | Adam | LM default | LM tuned |
|---|---|---|---|
| 1 – Spleen         | 0.8344 | 0.7596 | 0.8325 |
| 2 – Right kidney   | 0.7288 | 0.5833 | 0.7211 |
| 3 – Left kidney    | 0.7594 | 0.5730 | 0.7662 |
| 4 – Liver          | 0.7208 | 0.5516 | 0.7262 |

### Takeaways

- **Adam wins on this dataset.** Default Levenberg is catastrophically worse (−0.1441 Dice,
  only 2/48 pairs won). This matches the LUMIR sensitivity finding: `lambda_increase_factor=5.0`
  is well inside the "collapsed" region (cliff at ~2.3).
- **Tuned Levenberg nearly matches Adam** (0.7615 vs 0.7609, +0.0006, 25/48 pairs). The LUMIR
  hyper-parameters (`increase=1.8`, `decrease=0.95`) transfer almost perfectly to this dataset.
- **Contrast with LUMIR:** On LUMIR, even default Levenberg beats Adam (+0.0046). Here, the
  cross-modal MR↔CT setting appears to make the loss landscape harder for LM — the larger
  gradient noise from modality mismatch may require the more robust momentum of Adam.
- **LM tuned vs LM default:** tuning recovers 0.1447 Dice (+23% relative), winning 46/48 pairs.
  The default params are severely sub-optimal regardless of dataset.

---
