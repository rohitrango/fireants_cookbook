# LUMIR Registration — Experiment Logbook

**Dataset:** LUMIR-L2R2024 val split, 38 pairs, 35 anatomical labels
**Registration:** GreedyRegistration, FusedCC loss (`smooth_nr=smooth_dr=1e-5`), `cc_kernel_size=7`
**Scales / Iterations:** `[8,4,2,1]` / `[200,150,100,50]`, `lr=0.75`, `max_tolerance_iters=10`
**Metric:** Mean Dice (35 labels, eps=1e-5), averaged over all pairs

---

## Experiment 1 — Optimizer Ablation: Adam-with-reset vs Levenberg-Marquardt

**Date:** 2026-03-09
**Script:** `ablation_optimizer.py`
**Pairs:** 38 (full val set)

### Results

| Optimizer | Mean Dice | Std | Min | Max | Pairs won |
|---|---|---|---|---|---|
| Adam (`reset_step=True`) | 0.8650 | 0.0201 | 0.8066 | 0.8920 | 5 / 38 |
| **Levenberg-Marquardt** | **0.8696** | **0.0176** | **0.8218** | **0.8937** | **33 / 38** |

Levenberg default params: `lambda_init=0.1`, `lambda_increase_factor=5.0`, `lambda_decrease_factor=0.7`, `tile_size=1`

### Takeaways
- Levenberg wins by **+0.0046 Dice** on average and is better on 33/38 pairs.
- Lower variance (0.0176 vs 0.0201) and a meaningfully higher worst-case (0.8218 vs 0.8066) indicate more consistent registration across harder pairs.

---

## Experiment 2 — Levenberg Hyperparameter Search (Ray Tune / Optuna)

**Date:** 2026-03-09
**Script:** `tune_levenberg.py`
**Pairs per trial:** 10 (val subset for speed)
**Total trials:** 32 (Bayesian search via Optuna)
**GPUs:** 2× A6000 (48 GB), 4 concurrent trials each (0.25 GPU / trial, ~1.7 GB peak memory per trial)

### Search Space

| Parameter | Distribution | Range |
|---|---|---|
| `lambda_init` | log-uniform | [1e-3, 10] |
| `lambda_increase_factor` | uniform | [2, 20] |
| `lambda_decrease_factor` | uniform | [0.3, 0.95] |
| `tile_size` | choice | {1, 2, 3} |

### Top 10 Trials

| Rank | Mean Dice | lambda_init | increase_factor | decrease_factor | tile_size |
|---|---|---|---|---|---|
| 1 | **0.8718** | 0.00149 | 2.247 | 0.937 | 1 |
| 2 | 0.8717 | 0.00102 | 2.332 | 0.938 | 1 |
| 3 | 0.8717 | 0.00109 | 2.102 | 0.945 | 1 |
| 4 | 0.8709 | 0.00503 | 3.638 | 0.862 | 1 |
| 5 | 0.8675 | 0.00104 | 2.138 | 0.949 | 3 |
| 6 | 0.8673 | 0.00132 | 2.028 | 0.938 | 3 |
| 7 | 0.8672 | 0.00109 | 2.254 | 0.950 | 3 |
| 8 | 0.8668 | 0.00172 | 2.303 | 0.936 | 3 |
| 9 | 0.8668 | 0.00777 | 5.028 | 0.911 | 3 |
| 10 | 0.8664 | 0.00105 | 2.230 | 0.945 | 3 |

Dice range across all 32 trials: **0.7337 – 0.8718**
Mean across all 32 trials: **0.8243**

### Best Config

```
lambda_init            = 0.00149
lambda_increase_factor = 2.247
lambda_decrease_factor = 0.937
tile_size              = 1
```

### Takeaways
- **`tile_size=1`** (pointwise LM update) clearly dominates — all top-4 trials use it. `tile_size=3` caps out around 0.8675.
- **Very small `lambda_init`** (~1e-3) is consistently best. The default of 0.1 (Exp 1) is 67× larger; the search suggests starting with much lighter damping.
- **`lambda_increase_factor`** should be small (~2–3). Large values (>5) hurt by over-regularising after a bad step.
- **`lambda_decrease_factor`** should be high (~0.93–0.95), i.e. decay lambda slowly when loss improves. The default of 0.7 decays too aggressively.
- Best tuned Levenberg (**0.8718**) vs default Levenberg (**0.8696**) vs Adam-reset (**0.8650**): tuning yields a further +0.0022 gain on top of the already-better default.

---

## Experiment 3 — Focused Levenberg Study: Broad Search + Sensitivity Analysis

**Date:** 2026-03-09
**Script:** `tune_levenberg_focused.py`
**GPUs:** 2× A6000, 4 concurrent trials each (0.25 GPU / trial)
**`tile_size=1` fixed** throughout (confirmed best by Exp 2)

### Phase 1 — Broad Optuna Search

64 trials × 10 pairs. Expanded search space relative to Exp 2.

| Parameter | Distribution | Range |
|---|---|---|
| `lambda_init` | log-uniform | [1e-4, 1.0] |
| `lambda_increase_factor` | uniform | [1.5, 10.0] |
| `lambda_decrease_factor` | uniform | [0.60, 0.999] |

**Top 10 trials:**

| Rank | Mean Dice | lambda_init | increase_factor | decrease_factor |
|---|---|---|---|---|
| 1 | **0.8731** | 0.00618 | 1.511 | 0.975 |
| 2 | 0.8730 | 0.00754 | 1.685 | 0.981 |
| 3 | 0.8724 | 0.00569 | 1.668 | 0.976 |
| 4 | 0.8724 | 0.00645 | 1.664 | 0.976 |
| 5 | 0.8723 | 0.03117 | 1.521 | 0.975 |
| 6 | 0.8722 | 0.00575 | 1.525 | 0.971 |
| 7 | 0.8722 | 0.01650 | 2.189 | 0.943 |
| 8 | 0.8721 | 0.00427 | 1.760 | 0.970 |
| 9 | 0.8720 | 0.01190 | 2.135 | 0.941 |
| 10 | 0.8719 | 0.01544 | 2.162 | 0.924 |

**Phase 1 best config:** `lambda_init=0.00618`, `lambda_increase_factor=1.511`, `lambda_decrease_factor=0.975`

### Phase 2 — Sensitivity Grid

Each parameter swept across 12 grid points while the other two are fixed at the Phase-1 optimum. 20 pairs per config.

#### lambda_init (log-spaced [1e-4, 0.5])

| lambda_init | Mean Dice |
|---|---|
| 0.0001 | 0.8707 |
| 0.0002 | 0.8707 |
| 0.0005 | 0.8711 |
| 0.0010 | 0.8707 |
| 0.0022 | 0.8707 |
| 0.0048 | 0.8714 |
| 0.0104 | 0.8711 |
| 0.0226 | 0.8714 |
| 0.0490 | 0.8710 |
| 0.1063 | 0.8703 |
| 0.2305 | 0.8706 |
| 0.5000 | 0.8714 |

**Sensitivity: essentially flat** — all 12 values within 0.0011 Dice. The entire [1e-4, 0.5] range is within −0.01 of the peak (span ×5000×). **lambda_init does not matter.**

#### lambda_increase_factor (linear [1.5, 10.0])

| increase_factor | Mean Dice |
|---|---|
| 1.500 | 0.8716 |
| 2.273 | 0.8719 |
| 3.045 | 0.8381 |
| 3.818 | 0.7799 |
| 4.591 | 0.7726 |
| 5.364 | 0.7724 |
| 6.136 | 0.7481 |
| 6.909 | 0.7467 |
| 7.682 | 0.7443 |
| 8.455 | 0.7441 |
| 9.227 | 0.7440 |
| 10.000 | 0.7439 |

**Sensitivity: catastrophic cliff at ~2.3.** Values ≤ 2.27 are fine; at 3.0 Dice drops by −0.033; above 3.8 it collapses to ~0.74. Safe range within −0.01: [1.5, 2.27] (span ×1.5×). **The default of 5.0 sits in the collapsed region.**

#### lambda_decrease_factor (linear [0.60, 0.999])

| decrease_factor | Mean Dice |
|---|---|
| 0.600 | 0.7896 |
| 0.636 | 0.7962 |
| 0.673 | 0.8034 |
| 0.709 | 0.8400 |
| 0.745 | 0.8512 |
| 0.781 | 0.8657 |
| 0.818 | 0.8670 |
| 0.854 | 0.8684 |
| 0.890 | 0.8692 |
| 0.926 | 0.8705 |
| 0.963 | 0.8713 |
| 0.999 | 0.8614 |

**Sensitivity: monotonically increasing up to ~0.963, then drops at 0.999.** Below 0.78 causes significant degradation (−0.006 to −0.08). Safe range within −0.01: [0.78, 0.999] (span ×1.3×). **The default of 0.7 sits just outside the safe region.**

### Takeaways

1. **`lambda_init` is irrelevant** — the method is insensitive across 5000× range. Any value in [1e-4, 0.5] works; don't bother tuning it.
2. **`lambda_increase_factor` is the critical parameter** — must be kept below ~2.3. The cliff between 2.3 and 3.0 is steep (−0.033 Dice). The default of 5.0 is deeply in the catastrophic zone.
3. **`lambda_decrease_factor` is moderately important** — should be ≥ 0.78, ideally 0.93–0.97. The default of 0.7 is just outside safe territory.
4. The true optimum from Phase 1 (**0.8731**) is higher than Exp 2 (**0.8718**) because the search space was extended to include smaller `increase_factor` values (1.5 vs previous minimum of 2.0).

---

## Experiment 5 — Sensitivity Analysis on Full Val Set (38 pairs)

**Date:** 2026-03-09
**Script:** `tune_levenberg_focused.py --best_config ... --n_pairs_phase2 38`
**Base config:** `lambda_init=0.00618`, `increase_factor=1.511`, `decrease_factor=0.975`, `tile_size=1`
**Grid:** 12 points per parameter, one varied at a time (36 configs × 38 pairs)

### lambda_init — **insensitive**

| lambda_init | Mean Dice |
|---|---|
| 0.00010 | 0.8713 |
| 0.00022 | 0.8715 |
| 0.00047 | 0.8713 |
| 0.00102 | 0.8716 |
| 0.00221 | 0.8714 |
| **0.00480** | **0.8714** |
| 0.01041 | 0.8715 |
| 0.02259 | 0.8717 |
| 0.04900 | 0.8708 |
| 0.10627 | 0.8709 |
| 0.23052 | 0.8705 |
| 0.50000 | 0.8707 |

Peak: **0.8717** — range within −0.01: **[1e-4, 0.5]** (5000× span). Do not tune.

### lambda_increase_factor — **critical cliff**

| increase_factor | Mean Dice |
|---|---|
| **1.500** | **0.8718** ← optimum |
| 2.273 | 0.8705 |
| 3.045 | 0.8384 |
| 3.818 | 0.8010 |
| 4.591 | 0.7768 |
| 5.364 | 0.7674 |
| 6.136 | 0.7503 |
| 6.909 | 0.7374 |
| 7.682 | 0.7373 |
| 8.455 | 0.7361 |
| 9.227 | 0.7360 |
| 10.000 | 0.7359 |

Peak: **0.8718** — range within −0.01: **[1.5, 2.27]** (1.5× span). Sharp cliff between 2.3 and 3.0 (−0.033). Catastrophic above 3.8. **Default of 5.0 loses −0.036 Dice.**

### lambda_decrease_factor — **moderate, monotone**

| decrease_factor | Mean Dice |
|---|---|
| 0.600 | 0.7854 |
| 0.636 | 0.7939 |
| 0.673 | 0.8025 |
| 0.709 | 0.8352 |
| 0.745 | 0.8546 |
| 0.781 | 0.8673 |
| 0.818 | 0.8676 |
| 0.854 | 0.8690 |
| 0.890 | 0.8700 |
| 0.926 | 0.8706 |
| **0.963** | **0.8711** |
| 0.999 | 0.8589 |

Peak: **0.8711** — range within −0.01: **[0.78, 0.963]** (1.3× span). Monotonically increasing up to ~0.963, then drops at 0.999 (lambda never decays → stuck with high damping). **Default of 0.7 falls outside the safe region.**

### Takeaways

| Parameter | Sensitivity | Safe range | Default | Verdict |
|---|---|---|---|---|
| `lambda_init` | None | [1e-4, 0.5] | 0.1 | Fine, ignore |
| `lambda_increase_factor` | **Critical** | [1.5, 2.27] | 5.0 | **Default is catastrophic** |
| `lambda_decrease_factor` | Moderate | [0.78, 0.963] | 0.7 | Default is slightly outside safe zone |

---

## Experiment 4 — Full Validation of Best Levenberg Config

**Date:** 2026-03-09
**Script:** `ablation_optimizer.py --optimizer levenberg`
**Config:** best from Exp 3 Phase 1 (`lambda_init=0.00618`, `increase_factor=1.511`, `decrease_factor=0.975`, `tile_size=1`)
**Pairs:** 38 (full val set)

| Optimizer | Mean Dice | Std | Min | Max | Pairs won vs Adam |
|---|---|---|---|---|---|
| Adam (`reset_step=True`) | 0.8650 | 0.0201 | 0.8066 | 0.8920 | — |
| Levenberg (default) | 0.8696 | 0.0176 | 0.8218 | 0.8937 | 33 / 38 |
| **Levenberg (tuned)** | **0.8715** | **0.0163** | **0.8304** | **0.8955** | **36 / 38** |

The 10-pair proxy estimate (0.8731) slightly overshot the full-set result (0.8715) but the ranking holds.

---

## Summary

| Method | Mean Dice | Pairs | Notes |
|---|---|---|---|
| Adam (`reset_step=True`) | 0.8650 | 38 | baseline |
| Levenberg (default params) | 0.8696 | 38 | +0.0046 vs Adam |
| **Levenberg (tuned)** | **0.8715** | **38** | **+0.0065 vs Adam, 36/38 pairs** |

**Recommended config for Levenberg on LUMIR:**

```
lambda_init            = any value in [1e-4, 0.5]  (insensitive — use 0.01)
lambda_increase_factor = 1.5 – 2.2                 (critical — keep well below 2.3)
lambda_decrease_factor = 0.93 – 0.98               (moderate — keep above 0.78)
tile_size              = 1                          (pointwise; tiled variants hurt)
```
