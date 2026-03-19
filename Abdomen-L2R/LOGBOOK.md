# Abdomen-L2R Registration — Experiment Logbook

**Dataset:** Abdomen-L2R (MR→CT cross-modal), 4 labels (spleen, R-kidney, L-kidney, liver)
**Pipeline:** MomentsRegistration → AffineRegistration (mask-based) → GreedyRegistration (Anatomix features)
**Loss:** FusedCC (`smooth_nr=smooth_dr=1e-5`), `cc_kernel_size=11`
**Affine scales/iters:** `[4,2,1]` / `[200,100,30]`, `lr=3e-2`
**Deformable scales/iters:** `[6,4,2,1]` / `[200,200,100,20]`, `lr=0.5`
**Smoothing:** `smooth_grad_sigma=2.0`, `smooth_warp_sigma=1.0`
**Metric:** Mean Dice (4 labels, eps=1e-5), averaged over all pairs

---

## Dataset Splits — IMPORTANT

The JSON (`AbdomenMRCT_dataset.json`) contains several different pair lists. **Always use
`split="cross"` (48 pairs) for evaluation.** Using any other split will give unrepresentative
results:

| Split | Pairs | Source | Notes |
|---|---|---|---|
| `cross` | **48** | `training['0']` (MR) zipped with `training['1']` (CT) by index | **Canonical eval split. Use this.** |
| `val` | 3 | `registration_val` | Official L2R val — too few for reliable statistics |
| `train` | 6 | `training_paired_images` (same-subject explicit pairs) | 2 of 8 entries have missing `A000x` MR files; the 6 usable pairs are a subset of `cross` |
| `all` | 7 | union of `train` + `val` after dedup | Likewise too small |

The `cross` split was the original evaluation in Exp 1. Subsequent experiments mistakenly used
`split="val"` (3 pairs) or `split="all"` (7 pairs). **Do not use those for ablations.**

To invoke: `--split cross` (now the default in `ablation_rejection.py`)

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

## Experiment 2 — Rejection Ablation: Levenberg with vs without rejection ⚠️ SUPERSEDED

**Date:** 2026-03-18
**Script:** `ablation_rejection.py`
**Pairs:** 3 (official `registration_val` split: AbdomenMRCT_0006, 0007, 0008)
**⚠️ SUPERSEDED by Exp 3** — used only 3 val pairs (wrong split). Results are unreliable. See Exp 3 for the correct 48-pair evaluation.
**Base config (tuned from Exp 1):** `lambda_init=0.01`, `lambda_increase_factor=1.8`, `lambda_decrease_factor=0.95`, `tile_size=1`

### Setup

| Condition | `rejection` | `loss_tolerance_ratio` | `lambda_max` |
|---|---|---|---|
| `levenberg` | `False` | — | — |
| `levenberg-rejection` | `True` | `1.0` | `1.0` |

### Results

| Pair | No Rejection | + Rejection (tol=1, cap=1) |
|---|---|---|
| AbdomenMRCT_0006 | 0.8779 | 0.8810 |
| AbdomenMRCT_0007 | 0.8959 | 0.8994 |
| AbdomenMRCT_0008 | 0.9023 | 0.9022 |

| Stat | No Rejection | + Rejection |
|---|---|---|
| **Mean** | **0.8921** | **0.8942** |
| Std | 0.0103 | 0.0094 |
| Min | 0.8779 | 0.8810 |
| Max | 0.9023 | 0.9022 |

**Per-label mean Dice:**

| Label | No Rejection | + Rejection |
|---|---|---|
| 1 – Spleen       | 0.9017 | 0.9047 |
| 2 – Right kidney | 0.8977 | 0.8973 |
| 3 – Left kidney  | 0.8860 | 0.8929 |
| 4 – Liver        | 0.8827 | 0.8819 |

### Takeaways

- **Rejection is neutral to marginally positive** (+0.0021 Dice, all 3 pairs nearly tied). This mirrors the OASIS finding (−0.0009 Dice) at the same settings.
- **No instability with `lambda_max=1.0`** — std actually decreases slightly (0.0103 → 0.0094). The cap prevents runaway λ growth.
- The 3 val pairs are too few to draw strong conclusions, but the trend is consistent with OASIS: rejection with `tol=1.0, cap=1.0` is safe and does not harm performance.
- Note: the training split has missing files (`AbdomenMRCT_A000x` pattern), so only the 3 official val pairs could be evaluated. These pairs scored much higher (~0.89) than the original Exp 1 full-set mean (0.7615) — the val pairs are easier same-subject cases.

**⚠️ Do not cite this experiment — see Exp 3 for the correct 48-pair result.**

---

## Experiment 3 — Rejection Ablation: Levenberg with vs without rejection (48 pairs, cross split)

**Date:** 2026-03-18
**Script:** `ablation_rejection.py --split cross`
**Pairs:** 48 (`split="cross"`: training MR × CT by index — canonical eval split, matches Exp 1)
**Base config (tuned from Exp 1):** `lambda_init=0.01`, `lambda_increase_factor=1.8`, `lambda_decrease_factor=0.95`, `tile_size=1`

Run commands:
```bash
# No rejection
python ablation_rejection.py --condition levenberg --split cross \
    --output_dir outputs/ablation_rejection_full

# With rejection
python ablation_rejection.py --condition levenberg-rejection --split cross \
    --output_dir outputs/ablation_rejection_full
```

### Setup

| Condition | `rejection` | `loss_tolerance_ratio` | `lambda_max` |
|---|---|---|---|
| `levenberg` | `False` | — | — |
| `levenberg-rejection` | `True` | `1.0` | `1.0` |

### Results

| Stat | No Rejection | + Rejection (tol=1, cap=1) |
|---|---|---|
| **Mean** | **0.7615** | **0.7508** |
| Std | 0.1516 | 0.1529 |
| Min | 0.1099 | 0.1290 |
| Max | 0.9207 | 0.9184 |
| Pairs won | — | 11 / 48 |

**Per-label mean Dice:**

| Label | No Rejection | + Rejection |
|---|---|---|
| 1 – Spleen       | 0.8325 | 0.8289 |
| 2 – Right kidney | 0.7211 | 0.7021 |
| 3 – Left kidney  | 0.7662 | 0.7582 |
| 4 – Liver        | 0.7262 | 0.7139 |

### Takeaways

- **Rejection hurts on this dataset:** −0.0107 mean Dice (1.4% relative), winning only 11/48 pairs. This contrasts with the misleading 3-pair Exp 2 result (+0.0021).
- The Exp 2 val pairs (0006–0008) are near-same-subject pairs (Dice ~0.89) that are much easier than the cross-modal training pairs; rejection appeared safe there by chance.
- On the harder cross-modal pairs, the rejection mechanism is overly conservative — it frequently rejects good steps, increasing λ and slowing convergence, resulting in a systematic regression across all 4 labels.
- **Contrast with NLST:** On NLST, rejection fixes one catastrophic outlier (TRE 8.16→2.75 mm) at the cost of slightly worse performance on easy pairs. On Abdomen-L2R, there is no such outlier, so the cost dominates.
- **Conclusion:** `tol=1.0, cap=1.0` rejection is not recommended for cross-modal Abdomen-L2R registration. For datasets without catastrophic outliers, rejection with these settings adds overhead without benefit.

---
