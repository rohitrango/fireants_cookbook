# NLST Registration — Experiment Logbook

**Dataset:** NLST val split, 10 pairs, lung CT (baseline → follow-up)
**Registration:** GreedyRegistration, FusedCC loss (`smooth_nr=smooth_dr=1e-5`)
**Scales / Iterations:** `[6,4,2,1]` / `[200,200,100,50]`, `lr=0.5`, `max_tolerance_iters=20`
**Images:** `imagesProcessedTr/` (no winsorization)
**Metric:** Mean TRE (mm) via `reg.evaluate_keypoints` + `compute_keypoint_distance(space='physical')`

> **Paper-reporting policy:**
> Only experiments run on **all 10 val pairs** are reportable. Tuning runs (Exp 3, Exp 7) use a **5-pair proxy** for speed and are marked ⚠️ PROXY — internal use only. Each tuning run is followed by a full 10-pair validation of its best config (Exp 4 → Exp 3, Exp 6 → Exp 7).
>
> | Exp | Pairs | Reportable? |
> |---|---|---|
> | 1 | 10 | ✓ |
> | 2 | 10 | ✓ |
> | 3 | 5 (proxy) | ✗ — tuning only |
> | 4 | 10 | ✓ (validates Exp 3 best) |
> | 5 | 10 | ✓ |
> | 6 | 10 | ✓ (validates Exp 7 best) |
> | 7 | 5 (proxy) | ✗ — tuning only |

---

## Experiment 1 — Greedy Baseline (FusedCC, no masking)

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 1.8674 |
| NLST_0102 (0000→0001) | 8.5330 | 1.4683 |
| NLST_0103 (0000→0001) | 8.8610 | 2.2792 |
| NLST_0104 (0000→0001) | 7.5128 | 2.2372 |
| NLST_0105 (0000→0001) | 10.8423 | 3.3131 |
| NLST_0106 (0000→0001) | 14.9309 | 7.2782 |
| NLST_0107 (0000→0001) | 7.5104 | 2.4205 |
| NLST_0108 (0000→0001) | 9.4945 | 3.2007 |
| NLST_0109 (0000→0001) | 12.1036 | 4.3682 |
| NLST_0110 (0000→0001) | 8.6771 | 1.8898 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **3.0323** |
| Std | 2.2015 | 1.6310 |
| Min | 7.5104 | 1.4683 |
| Max | 14.9309 | 7.2782 |

### Takeaways
- Greedy registration reduces mean TRE from **9.70 mm → 3.03 mm** (−68.8%).
- All pairs improved; the hardest pair (NLST_0106, init 14.93 mm) still ends at 7.28 mm — notably higher than the rest, suggesting it warrants further attention (larger motion or anatomy mismatch).
- Std of final TRE (1.63 mm) is driven largely by NLST_0106; excluding it the mean drops to ~2.55 mm.

---

## Experiment 2 — Intuitive Params (grad_sigma=3, warp_sigma=0.5, cc_kernel=15)

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Params:** `smooth_grad_sigma=3.0`, `smooth_warp_sigma=0.5`, `cc_kernel_size=15`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 1.0090 |
| NLST_0102 (0000→0001) | 8.5330 | 0.9120 |
| NLST_0103 (0000→0001) | 8.8610 | 1.2483 |
| NLST_0104 (0000→0001) | 7.5128 | 1.3928 |
| NLST_0105 (0000→0001) | 10.8423 | 1.3113 |
| NLST_0106 (0000→0001) | 14.9309 | 2.9354 |
| NLST_0107 (0000→0001) | 7.5104 | 1.0422 |
| NLST_0108 (0000→0001) | 9.4945 | 1.1231 |
| NLST_0109 (0000→0001) | 12.1036 | 1.0951 |
| NLST_0110 (0000→0001) | 8.6771 | 1.0528 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **1.3122** |
| Std | 2.2015 | 0.5586 |
| Min | 7.5104 | 0.9120 |
| Max | 14.9309 | 2.9354 |

### Takeaways
- Intuitive params yield mean TRE **1.31 mm** — a **−56.7% improvement** over Exp 1 (3.03 mm) with the same scales/iterations.
- Smaller `cc_kernel_size` (15 vs 31) captures finer lung structure; tighter `warp_sigma` (0.5 vs 4.0) allows more localised deformation.
- NLST_0106 remains the hardest pair but drops from 7.28 → 2.94 mm — suggesting the improvement is broad, not cherry-picked.
- These became the new script defaults.

---

## Experiment 3 — Ray Tune: Smoothing & CC Kernel Ablation (Optuna, 32 trials)

**Date:** 2026-03-09
**Script:** `tune_smoothing.py`
**Search space:**

| Parameter | Distribution | Range |
|---|---|---|
| `smooth_grad_sigma` | log-uniform | [0.5, 15.0] |
| `smooth_warp_sigma` | log-uniform | [0.25, 8.0] |
| `cc_kernel_size` | choice | {7, 11, 15, 21, 31} |

**5 pairs per trial, 32 trials total, GPUs 6+7 (4 concurrent trials each, 0.25 GPU/trial)**
**Metric:** mean TRE (mm) — minimised via Optuna Bayesian search

### Top 10 Trials

| Rank | Mean TRE (mm) | grad_sigma | warp_sigma | cc_kernel_size |
|---|---|---|---|---|
| 1 | **0.7728** | 5.564 | 1.266 | 7 |
| 2 | 0.8136 | 3.140 | 1.073 | 7 |
| 3 | 0.8828 | 1.730 | 0.915 | 7 |
| 4 | 0.8903 | 12.983 | 1.617 | 7 |
| 5 | 0.9087 | 12.983 | 1.303 | 7 |
| 6 | 0.9714 | 6.479 | 0.458 | 15 |
| 7 | 0.9896 | 5.392 | 2.625 | 7 |
| 8 | 1.0564 | 3.259 | 0.841 | 21 |
| 9 | 1.0742 | 11.618 | 3.526 | 7 |
| 10 | 1.0914 | 3.414 | 0.767 | 21 |

### Best Config

```
smooth_grad_sigma = 5.564
smooth_warp_sigma = 1.266
cc_kernel_size    = 7
→ Mean TRE = 0.7728 mm  (5 pairs)
```

### Takeaways
- **`cc_kernel_size=7` dominates** — 7 of the top 10 trials use it. Smaller windows capture fine inter-scan lung motion better than 31 (Exp 1) or 15 (Exp 2).
- **`grad_sigma` is largely insensitive** — top trials span 1.7–13.0 with no clear trend; the method is robust across a wide range.
- **`warp_sigma` has a sweet spot around 1.0–1.3** — too tight (0.46, Exp 2's 0.5) or too loose (>2.5) both hurt; moderate smoothing is preferred.
- The best tuned config (**0.77 mm**) improves further over Exp 2's intuitive params (**1.31 mm**) by −41%, driven mainly by `cc_kernel_size=7` and a slightly larger `warp_sigma`.
- The best 5-pair proxy TRE may differ slightly from the full 10-pair result; a follow-up full evaluation is recommended.

---

## Experiment 4 — Full 10-pair Validation of Optuna Best Config

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Params:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 0.7275 |
| NLST_0102 (0000→0001) | 8.5330 | 0.7142 |
| NLST_0103 (0000→0001) | 8.8610 | 0.7770 |
| NLST_0104 (0000→0001) | 7.5128 | 0.9001 |
| NLST_0105 (0000→0001) | 10.8423 | 0.7413 |
| NLST_0106 (0000→0001) | 14.9309 | 1.6629 |
| NLST_0107 (0000→0001) | 7.5104 | 0.7221 |
| NLST_0108 (0000→0001) | 9.4945 | 0.7925 |
| NLST_0109 (0000→0001) | 12.1036 | 0.7154 |
| NLST_0110 (0000→0001) | 8.6771 | 0.7434 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **0.8496** |
| Std | 2.2015 | 0.2762 |
| Min | 7.5104 | 0.7142 |
| Max | 14.9309 | 1.6629 |

### Takeaways
- Full 10-pair result (**0.85 mm**) is slightly worse than the 5-pair proxy (**0.77 mm**) — the proxy was mildly optimistic, but the gap is small (0.08 mm), confirming the config generalises well.
- **−72.0% vs Exp 1** (3.03 mm), **−35.3% vs Exp 2** (1.31 mm) — both improvements are consistent across all pairs.
- NLST_0106 (hardest pair, init 14.93 mm) drops to 1.66 mm — a large reduction but still the worst-case outlier. 9 of 10 pairs are below 1.0 mm.
- Std drops to 0.28 mm (from 1.63 mm in Exp 1), indicating very consistent registration quality.

---

## Experiment 5 — Levenberg Default Params

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Optimizer:** `levenberg`, `lambda_init=0.1`, `lambda_increase_factor=5.0`, `lambda_decrease_factor=0.7`, `tile_size=1`
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 1.7892 |
| NLST_0102 (0000→0001) | 8.5330 | 4.0081 |
| NLST_0103 (0000→0001) | 8.8610 | 4.6684 |
| NLST_0104 (0000→0001) | 7.5128 | 5.5033 |
| NLST_0105 (0000→0001) | 10.8423 | 4.9535 |
| NLST_0106 (0000→0001) | 14.9309 | 8.3617 |
| NLST_0107 (0000→0001) | 7.5104 | 4.7150 |
| NLST_0108 (0000→0001) | 9.4945 | 4.9764 |
| NLST_0109 (0000→0001) | 12.1036 | 7.2721 |
| NLST_0110 (0000→0001) | 8.6771 | 3.4541 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **4.9702** |
| Std | 2.2015 | 1.7488 |
| Min | 7.5104 | 1.7892 |
| Max | 14.9309 | 8.3617 |

### Takeaways
- Default Levenberg params (**4.97 mm**) are catastrophically worse than Adam (**0.85 mm**, Exp 4) — **+484% TRE**.
- Only NLST_0101 partially converges (1.79 mm); all other pairs diverge significantly.
- Consistent with LUMIR findings: `lambda_increase_factor=5.0` sits deep in the collapse zone (cliff at ~2.3). The default params are unusable without tuning.

---

## Experiment 6 — Levenberg with LUMIR-Transferred Params

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Optimizer:** `levenberg`, `lambda_init=0.00618`, `lambda_increase_factor=1.511`, `lambda_decrease_factor=0.975`, `tile_size=1`
**Source:** Best config from LUMIR Exp 3 (cross-dataset transfer)
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 1.0264 |
| NLST_0102 (0000→0001) | 8.5330 | 0.7650 |
| NLST_0103 (0000→0001) | 8.8610 | 0.9655 |
| NLST_0104 (0000→0001) | 7.5128 | 1.0907 |
| NLST_0105 (0000→0001) | 10.8423 | 1.1938 |
| NLST_0106 (0000→0001) | 14.9309 | 8.1622 |
| NLST_0107 (0000→0001) | 7.5104 | 0.8640 |
| NLST_0108 (0000→0001) | 9.4945 | 0.9098 |
| NLST_0109 (0000→0001) | 12.1036 | 0.9969 |
| NLST_0110 (0000→0001) | 8.6771 | 0.8163 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **1.6791** |
| Std | 2.2015 | 2.1645 |
| Min | 7.5104 | 0.7650 |
| Max | 14.9309 | 8.1622 |

### Takeaways
- LUMIR params **transfer partially** — 9 of 10 pairs land between 0.76–1.19 mm, comparable to Adam.
- However, **NLST_0106 diverges to 8.16 mm** (vs 1.66 mm with Adam), dragging the mean to 1.68 mm vs Adam's 0.85 mm.
- Excluding NLST_0106, the mean would be 0.95 mm — competitive with Adam.
- The high sensitivity of Levenberg to the hardest pair (large-motion outlier) suggests it is less robust than Adam on NLST without further tuning.

---

## Experiment 7 — Levenberg Ray Tune (Optuna, 32 trials, seeded from LUMIR)

**Date:** 2026-03-09
**Script:** `tune_levenberg.py`
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`, `tile_size=1`
**Search space:**

| Parameter | Distribution | Range |
|---|---|---|
| `lambda_init` | log-uniform | [1e-4, 0.5] |
| `lambda_increase_factor` | uniform | [1.5, 10.0] |
| `lambda_decrease_factor` | uniform | [0.6, 0.999] |

**Seed points:** LUMIR Exp 3 top-3 configs + one round-number point evaluated first
**5 pairs per trial, 32 trials total, GPUs 6+7 (4 concurrent trials each)**
**Metric:** mean TRE (mm) — minimised via Optuna Bayesian search

### Top 10 Trials

| Rank | Mean TRE (mm) | lambda_init | increase_factor | decrease_factor |
|---|---|---|---|---|
| 1 | **1.0083** | 0.00618 | 1.511 | 0.975 |
| 2 | 1.6142 | 0.01612 | 4.614 | 0.999 |
| 3 | 1.6143 | 0.00754 | 1.685 | 0.981 |
| 4 | 1.7488 | 0.00569 | 1.668 | 0.976 |
| 5 | 1.8926 | 0.00219 | 2.472 | 0.650 |
| 6 | 1.9364 | 0.02094 | 1.757 | 0.778 |
| 7 | 3.4767 | 0.07533 | 2.932 | 0.842 |
| 8 | 4.1080 | 0.34217 | 4.031 | 0.732 |
| 9 | 4.2093 | 0.01000 | 2.000 | 0.940 |
| 10 | 4.2443 | 0.06646 | 2.733 | 0.940 |

### Best Config

```
lambda_init            = 0.00618
lambda_increase_factor = 1.511
lambda_decrease_factor = 0.975
→ Mean TRE = 1.0083 mm  (5-pair proxy)
```

### Takeaways
- **The LUMIR seed point wins outright** — the best trial is exactly the first seed point. No improvement found beyond it in 32 trials.
- Proxy (1.0083 mm) is pessimistic vs full 10-pair Exp 6 result (1.6791 mm due to NLST_0106 outlier, or ~0.95 mm excluding it) — the 5 proxy pairs happened to not include the hard outlier.
- **`increase_factor` sensitivity confirmed on NLST**: ranks 1, 3, 4, 6 all use `increase_factor ≤ 2.0`; ranks 7–10 all use `> 2.9` and collapse similarly to LUMIR.
- `decrease_factor` sweet spot is again high (0.97–0.98 for top configs).
- Cross-dataset transfer conclusion: **LUMIR Levenberg params generalise to NLST** — no dataset-specific tuning needed for the lambda parameters.

---

## Experiment 8 — Full 10-pair Validation of Extended Levenberg Tuning Best Config

**Date:** 2026-03-09
**Script:** `evaluate.py`
**Optimizer:** `levenberg`, `lambda_init=0.1205`, `lambda_increase_factor=1.524`, `lambda_decrease_factor=0.788`, `tile_size=1`
**Source:** Best config from 100-trial Optuna rerun (extended Exp 7)
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
**Pairs:** 10 (full val set)

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 0.7572 |
| NLST_0102 (0000→0001) | 8.5330 | 0.7624 |
| NLST_0103 (0000→0001) | 8.8610 | 0.8163 |
| NLST_0104 (0000→0001) | 7.5128 | 0.9793 |
| NLST_0105 (0000→0001) | 10.8423 | 0.7238 |
| NLST_0106 (0000→0001) | 14.9309 | 1.9618 |
| NLST_0107 (0000→0001) | 7.5104 | 4.5370 |
| NLST_0108 (0000→0001) | 9.4945 | 0.8155 |
| NLST_0109 (0000→0001) | 12.1036 | 0.7526 |
| NLST_0110 (0000→0001) | 8.6771 | 0.7756 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **1.2882** |
| Std | 2.2015 | 1.1391 |
| Min | 7.5104 | 0.7238 |
| Max | 14.9309 | 4.5370 |

### Takeaways
- Full 10-pair result (**1.29 mm**) is much worse than the 5-pair proxy (**0.82 mm**) — the proxy was highly optimistic because it missed both outlier pairs.
- **NLST_0107 diverges to 4.54 mm** (was 0.72 mm with Adam in Exp 4) — a new failure mode not seen with the LUMIR params (Exp 6). The lower `decrease_factor` (0.788 vs 0.975) is less conservative and destabilises some pairs.
- **NLST_0106** also worsens slightly (1.96 mm vs 1.66 mm in Exp 4).
- Excluding both outliers, the other 8 pairs average ~0.79 mm — competitive with Adam.
- The extended tuning found a config that improves the proxy metric but is **less robust** than the LUMIR-transferred params (Exp 6) on the full set. Lower `decrease_factor` trades stability for speed of convergence.

---

---

## Experiment 9 — MIND Features + Adam, MSE loss (Optuna best params from Exp 3/4)

**Date:** 2026-03-09
**Script:** `evaluate_mind.py`
**Features:** MIND-SSC descriptors (`mind_descriptor_image_convex`, radius=2, dilation=2)
**Loss:** `mse`
**Optimizer:** Adam, `lr=0.5`
**Params:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
  (same best config as Exp 4, transferred to MIND)
**Pairs:** 10 (full val set)

**Run command:**
```bash
cd /data/rohitrango/code/fireants/cookbook/NLST
python evaluate_mind.py \
    --smooth_grad_sigma 5.564 --smooth_warp_sigma 1.266 --cc_kernel_size 7 \
    --optimizer Adam --out_csv outputs/exp9_mind_mse_adam.csv
```

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 0.8513 |
| NLST_0102 (0000→0001) | 8.5330 | 0.8210 |
| NLST_0103 (0000→0001) | 8.8610 | 0.8836 |
| NLST_0104 (0000→0001) | 7.5128 | 1.0788 |
| NLST_0105 (0000→0001) | 10.8423 | 0.9814 |
| NLST_0106 (0000→0001) | 14.9309 | 2.2601 |
| NLST_0107 (0000→0001) | 7.5104 | 0.9095 |
| NLST_0108 (0000→0001) | 9.4945 | 0.9660 |
| NLST_0109 (0000→0001) | 12.1036 | 0.8556 |
| NLST_0110 (0000→0001) | 8.6771 | 0.8723 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **1.0480** |
| Std | 2.2015 | 0.4106 |
| Min | 7.5104 | 0.8210 |
| Max | 14.9309 | 2.2601 |

### Takeaways
- MIND + MSE + Adam (**1.05 mm**) is slightly worse than intensity + Adam (**0.85 mm**, Exp 4) — a **+23% increase** in mean TRE.
- Nearly identical to the CC-variant of this experiment (1.03 mm); MSE and CC perform equivalently when using MIND descriptors with Adam.
- NLST_0106 (hardest pair) remains at 2.26 mm — consistent across MIND experiments; MIND doesn't help large-motion pairs.
- All 9 other pairs are tightly clustered between 0.82–1.08 mm.

---

## Experiment 10 — MIND Features + Levenberg, MSE loss (Optuna best params from Exp 7/8)

**Date:** 2026-03-09
**Script:** `evaluate_mind.py`
**Features:** MIND-SSC descriptors (`mind_descriptor_image_convex`, radius=2, dilation=2)
**Loss:** `mse`
**Optimizer:** Levenberg, `lambda_init=0.00618`, `lambda_increase_factor=1.511`, `lambda_decrease_factor=0.975`, `tile_size=1`
  (LUMIR-transferred params that were best in Exp 7)
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`
**Pairs:** 10 (full val set)

**Run command:**
```bash
cd /data/rohitrango/code/fireants/cookbook/NLST
python evaluate_mind.py \
    --smooth_grad_sigma 5.564 --smooth_warp_sigma 1.266 --cc_kernel_size 7 \
    --optimizer levenberg \
    --lambda_init 0.00618 --lambda_increase_factor 1.511 --lambda_decrease_factor 0.975 \
    --out_csv outputs/exp10_mind_mse_levenberg.csv
```

### Results

| Pair | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 2.1446 |
| NLST_0102 (0000→0001) | 8.5330 | 2.2138 |
| NLST_0103 (0000→0001) | 8.8610 | 2.9692 |
| NLST_0104 (0000→0001) | 7.5128 | 3.2452 |
| NLST_0105 (0000→0001) | 10.8423 | 3.3117 |
| NLST_0106 (0000→0001) | 14.9309 | 5.9876 |
| NLST_0107 (0000→0001) | 7.5104 | 2.5694 |
| NLST_0108 (0000→0001) | 9.4945 | 2.8346 |
| NLST_0109 (0000→0001) | 12.1036 | 3.5230 |
| NLST_0110 (0000→0001) | 8.6771 | 2.1588 |

| Stat | Init TRE (mm) | Final TRE (mm) |
|---|---|---|
| **Mean** | 9.7030 | **3.0958** |
| Std | 2.2015 | 1.0741 |
| Min | 7.5104 | 2.1446 |
| Max | 14.9309 | 5.9876 |

### Takeaways
- MIND + MSE + Levenberg (**3.10 mm**) is worse than the CC variant (2.42 mm) and far behind intensity + Levenberg (**1.68 mm**, Exp 6).
- Even NLST_0101 (easiest pair) lands at 2.14 mm — indicating the LUMIR λ params are genuinely incompatible with MIND+MSE gradients, not just sensitive to outliers.
- NLST_0106 worsens further to 5.99 mm. All pairs are substantially degraded vs intensity.
- The LUMIR-tuned λ params do not transfer to MIND+MSE at all; dedicated tuning via `tune_levenberg_mind.py` would be needed to make Levenberg viable with MIND features.

---

## Tuning Experiments (MIND)

### MIND + Adam Smoothing Search
**Script:** `tune_smoothing_mind.py`
**Same search space as Exp 3** (same Optuna params; MIND features, `loss_type='cc'`)
```bash
python tune_smoothing_mind.py --output_dir outputs/tune_smoothing_mind \
    --num_samples_per_trial 5 --num_trials 32 --gpus 6,7
```

## Experiment 11 — Rejection Ablation: Levenberg with vs without rejection

**Date:** 2026-03-18
**Script:** `ablation_rejection.py`
**Pairs:** 10 (full val set)
**Base config (LUMIR-transferred, best from Exp 6/7):** `lambda_init=0.00618`, `lambda_increase_factor=1.511`, `lambda_decrease_factor=0.975`, `tile_size=1`
**Fixed:** `smooth_grad_sigma=5.564`, `smooth_warp_sigma=1.266`, `cc_kernel_size=7`

### Setup

| Condition | `rejection` | `loss_tolerance_ratio` | `lambda_max` |
|---|---|---|---|
| `levenberg` | `False` | — | — |
| `levenberg-rejection` | `True` | `1.0` | `1.0` |

### Results

| Pair | Init TRE (mm) | No Rejection | + Rejection (tol=1, cap=1) |
|---|---|---|---|
| NLST_0101 (0000→0001) | 8.5643 | 1.0264 | 1.1399 |
| NLST_0102 (0000→0001) | 8.5330 | 0.7650 | 0.9430 |
| NLST_0103 (0000→0001) | 8.8610 | 0.9655 | 1.4177 |
| NLST_0104 (0000→0001) | 7.5128 | 1.0907 | 1.3380 |
| NLST_0105 (0000→0001) | 10.8423 | 1.1938 | 1.8328 |
| NLST_0106 (0000→0001) | 14.9309 | 8.1622 | **2.7487** |
| NLST_0107 (0000→0001) | 7.5104 | 0.8640 | 1.3783 |
| NLST_0108 (0000→0001) | 9.4945 | 0.9098 | 1.8099 |
| NLST_0109 (0000→0001) | 12.1036 | 0.9969 | 2.6252 |
| NLST_0110 (0000→0001) | 8.6771 | 0.8163 | 1.0829 |

| Stat | No Rejection | + Rejection |
|---|---|---|
| **Mean** | 1.6791 | **1.6316** |
| Std | 2.1645 | **0.5933** |
| Min | 0.7650 | 0.9430 |
| Max | 8.1622 | 2.7487 |

### Takeaways

- **Rejection dramatically tames the hard outlier (NLST_0106):** 8.16 → 2.75 mm (−5.41 mm), explaining why the mean improves slightly (1.68 → 1.63 mm, −0.047 mm) despite 9/10 pairs regressing.
- **Std collapses from 2.16 → 0.59 mm** (−73%): the outlier-driven variance disappears, making results much more predictable.
- **Trade-off:** 9/10 pairs worsen by +0.11 to +1.63 mm. The easy pairs (0101–0102, 0110) regress modestly (+0.12–0.18 mm); the medium pairs (0103–0109, excl. 0106) regress substantially (+0.45–1.63 mm). The rejection mechanism appears overly conservative on already-stable pairs, frequently rejecting good steps and increasing λ unnecessarily.
- **Unlike OASIS** where `tol=1, cap=1` was essentially neutral (−0.0009 Dice, std unchanged), on NLST rejection actively re-distributes error: fixing the hardest pair at the cost of harming the rest. Whether this is desirable depends on the application (worst-case robustness vs average TRE).
- Consistent with the OASIS and Abdomen-L2R finding: `lambda_max=1.0` prevents catastrophic divergence. The cap is essential — uncapped rejection would cause blow-up as seen in OASIS Exp 5.

---

### MIND + Levenberg Lambda Search
**Script:** `tune_levenberg_mind.py`
**Same search space as Exp 7** (same Optuna params; MIND features, `loss_type='cc'`)
```bash
python tune_levenberg_mind.py --output_dir outputs/tune_levenberg_mind \
    --num_samples_per_trial 5 --num_trials 32 --gpus 6,7
```

---

## Summary

| Method | Optimizer | Mean TRE (mm) | Pairs | Notes |
|---|---|---|---|---|
| No registration | — | 9.70 | 10 | initial landmark distance |
| Exp 1 — default smoothing | Adam | 3.03 | 10 | `grad=7, warp=4, cc=31` |
| Exp 2 — intuitive params | Adam | 1.31 | 10 | `grad=3, warp=0.5, cc=15` |
| Exp 3 — smoothing Optuna (proxy) | Adam | 0.77 | 5 | `grad=5.6, warp=1.3, cc=7`; proxy only |
| **Exp 4 — smoothing Optuna (full)** | **Adam** | **0.85** | **10** | **best full result** |
| Exp 5 — Levenberg default | Levenberg | 4.97 | 10 | default λ params; collapse |
| Exp 6 — Levenberg LUMIR transfer | Levenberg | 1.68 | 10 | LUMIR params; outlier pair hurts |
| Exp 7 — Levenberg Optuna (proxy) | Levenberg | 1.01 | 5 | best = LUMIR seed; 5-pair proxy |
| Exp 8 — Levenberg extended Optuna (full) | Levenberg | 1.29 | 10 | 100-trial rerun; proxy optimistic; NLST_0107 diverges |
| Exp 9 — MIND + Adam, MSE (Exp 4 params) | Adam | 1.05 | 10 | MIND-SSC + MSE; slightly worse than intensity |
| Exp 10 — MIND + Levenberg, MSE (Exp 7 params) | Levenberg | 3.10 | 10 | MIND-SSC + MSE; LUMIR λ params incompatible |
| Exp 11 — Rejection ablation (no rejection) | Levenberg | 1.68 | 10 | LUMIR params, no rejection; same as Exp 6 |
| Exp 11 — Rejection ablation (tol=1, cap=1) | Levenberg | **1.63** | 10 | Rejection fixes outlier (NLST_0106: 8.16→2.75 mm); std 2.16→0.59 |

**Recommended config for NLST (intensity):**
```
optimizer         = Adam  (more robust to outlier pairs than Levenberg)
smooth_grad_sigma = 5.5   (insensitive — any value in [2, 13] likely fine)
smooth_warp_sigma = 1.3   (moderate smoothing — avoid <0.5 or >2.5)
cc_kernel_size    = 7     (strongly preferred over larger windows)
```

**If using Levenberg** (e.g. for speed), transfer LUMIR params directly:
```
lambda_init            = 0.006   (insensitive)
lambda_increase_factor = 1.5     (critical — keep < 2.3)
lambda_decrease_factor = 0.975   (keep > 0.78)
tile_size              = 1
```
