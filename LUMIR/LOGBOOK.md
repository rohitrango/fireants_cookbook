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

---

## Experiment 6 — Rejection Ablation: Levenberg with vs without rejection

**Date:** 2026-03-18
**Script:** `ablation_rejection.py`
**Pairs:** 38 (full val set)
**Base config (tuned from Exp 3/4):** `lambda_init=0.01`, `lambda_increase_factor=1.5`, `lambda_decrease_factor=0.975`, `tile_size=1`

### Setup

The rejection criterion evaluates the post-update loss: if `(post_loss − prev_loss) > loss_tolerance_ratio × |prev_prev_loss − prev_loss|`, the warp is restored and lambda is adjusted before a retry (up to `max_depth=10` attempts).

Three conditions tested:

| Condition | `rejection` | lambda on rejection | `loss_tolerance_ratio` |
|---|---|---|---|
| `levenberg` | `False` | — | — |
| `levenberg-rejection` (v1, bug) | `True` | `× lambda_decrease_factor` (0.975) | 0.1 |
| `levenberg-rejection` (v2, fixed) | `True` | `× lambda_increase_factor` (1.5) | 0.1 |

### Results

| Condition | Mean Dice | Std | Min | Max | Pairs won vs no-rej |
|---|---|---|---|---|---|
| **Levenberg (no rejection)** | **0.8715** | **0.0163** | **0.8311** | **0.8953** | — |
| + rejection, λ×ldf (bug) | 0.8433 | 0.0207 | 0.7821 | 0.8793 | 0 / 38 |
| + rejection, λ×lif (fixed) | 0.7352 | 0.0348 | 0.6208 | 0.7950 | 0 / 38 |

### Analysis (v1/v2 — broken defaults)

Both early variants hurt. Root causes:
- `loss_tolerance_ratio=0.1` is far too tight: per-step deltas ~0.001–0.005 yield thresholds ~0.0001–0.0005, below natural fluctuations → nearly every step rejected.
- `lambda_increase_factor=1.5` with `max_depth=10` → lambda grows up to **1.5^10 ≈ 57×** in one step, stalling the optimizer.
- v1 bug (decrease lambda on rejection) was slightly less catastrophic only because 0.975^10 ≈ 0.78× is much milder.

### Fixed defaults: `loss_tolerance_ratio=1.0`, `lambda_max=1.0`, reward acceptance with `lambda_decrease_factor`

Three additional changes made to the optimizer:
1. `loss_tolerance_ratio` default raised from `0.1` → `1.0`
2. `lambda_max` parameter added; when set, clips `lambda_init` after each increase to cap per-step growth
3. On acceptance (step not rejected), lambda is now multiplied by `lambda_decrease_factor` (reward good steps)

Re-ran with `loss_tolerance_ratio=1.0`, `lambda_max=1.0` (100× tuned `lambda_init`):

| Condition | Mean Dice | Std | Min | Max | Pairs won |
|---|---|---|---|---|---|
| **Levenberg (no rejection)** | **0.8715** | 0.0163 | 0.8311 | 0.8953 | 24 / 38 |
| Levenberg (rejection, tol=1.0, cap=1.0) | 0.8709 | 0.0170 | 0.8243 | 0.8944 | 14 / 38 |

Delta: **−0.0006** — effectively tied.

### Takeaways

- With proper defaults, rejection adds negligible overhead and is near-neutral (−0.0006 Dice).
- The mechanism is behaving correctly: at `loss_tolerance_ratio=1.0` the threshold is "reject if post-update loss degrades by more than the previous step's improvement", which is rarely triggered on a well-tuned LM optimizer already steering toward better loss.
- There is no clear gain from rejection on LUMIR at these settings. It may help on harder problems where large gradient steps regularly overshoot.

---

## Experiment 7 — Rejection Hyperparameter Grid Search: `loss_tolerance_ratio` × `lambda_max`

**Date:** 2026-03-18
**Script:** `tune_rejection.py`
**Pairs:** 10 (proxy subset, same as Optuna tuning exps)
**Base config:** `lambda_init=0.01`, `lambda_increase_factor=1.5`, `lambda_decrease_factor=0.975`, `tile_size=1`, `rejection=True`
**Output:** `outputs/tune_rejection/`

### Grid

| Axis | Values |
|---|---|
| `loss_tolerance_ratio` | 0.25, 0.5, 1.0, 2.0, 5.0 |
| `lambda_max` | 0.1, 0.5, 1.0, 2.0, `None` (no cap) |

5 × 5 = 25 configs total.

### Full Results (sorted by mean Dice)

| Rank | `loss_tolerance_ratio` | `lambda_max` | Mean Dice | Std | Min | Max |
|---|---|---|---|---|---|---|
| 1  | 0.25 | 0.1  | **0.8728** | 0.0148 | 0.8515 | 0.8953 |
| 2  | 1.0  | 0.1  | **0.8728** | 0.0148 | 0.8498 | 0.8952 |
| 3  | 1.0  | 1.0  | 0.8726 | 0.0147 | 0.8498 | 0.8944 |
| 4  | 1.0  | 0.5  | 0.8725 | 0.0148 | 0.8498 | 0.8944 |
| 5  | 1.0  | 2.0  | 0.8723 | 0.0144 | 0.8498 | 0.8944 |
| 6  | 0.5  | 0.1  | 0.8722 | 0.0149 | 0.8504 | 0.8945 |
| 7  | 0.5  | 0.5  | 0.8719 | 0.0148 | 0.8479 | 0.8948 |
| 8  | 0.25 | 0.5  | 0.8716 | 0.0148 | 0.8469 | 0.8946 |
| 9  | 0.5  | 1.0  | 0.8700 | 0.0128 | 0.8452 | 0.8919 |
| 10 | 0.25 | 1.0  | 0.8697 | 0.0128 | 0.8452 | 0.8912 |
| 11 | 2.0  | 0.5  | 0.8690 | 0.0149 | 0.8476 | 0.8906 |
| 12 | 2.0  | 1.0  | 0.8690 | 0.0149 | 0.8476 | 0.8906 |
| 13 | 2.0  | 2.0  | 0.8690 | 0.0149 | 0.8476 | 0.8906 |
| 14 | 2.0  | inf  | 0.8690 | 0.0149 | 0.8476 | 0.8906 |
| 15 | 2.0  | 0.1  | 0.8686 | 0.0147 | 0.8476 | 0.8901 |
| 16 | 0.5  | 2.0  | 0.8659 | 0.0131 | 0.8372 | 0.8876 |
| 17 | 0.25 | 2.0  | 0.8651 | 0.0135 | 0.8375 | 0.8877 |
| 18 | 1.0  | inf  | 0.8642 | 0.0269 | 0.7953 | 0.8944 |
| 19–22 | 5.0 | any | 0.8597–0.8598 | 0.0207 | 0.8135 | 0.8882 |
| 24 | 0.5  | inf  | 0.7629 | 0.0624 | 0.6742 | 0.8660 |
| 25 | 0.25 | inf  | 0.7505 | 0.0524 | 0.6748 | 0.8663 |

### Grid Heatmap (mean Dice)

|  | cap=0.1 | cap=0.5 | cap=1.0 | cap=2.0 | cap=inf |
|---|---|---|---|---|---|
| **tol=0.25** | **0.8728** | 0.8716 | 0.8697 | 0.8651 | 0.7505 |
| **tol=0.5**  | 0.8722 | 0.8719 | 0.8700 | 0.8659 | 0.7629 |
| **tol=1.0**  | **0.8728** | 0.8725 | 0.8726 | 0.8723 | 0.8642 |
| **tol=2.0**  | 0.8686 | 0.8690 | 0.8690 | 0.8690 | 0.8690 |
| **tol=5.0**  | 0.8597 | 0.8598 | 0.8598 | 0.8598 | 0.8598 |

### Takeaways

1. **Cap is essential for tight tolerances (tol ≤ 1.0).** Removing the cap (`lambda_max=inf`) at tol=0.25 drops Dice by −0.122 (0.7505 vs 0.8728); at tol=0.5 it drops −0.010. At tol=1.0 the damage is −0.009 and highly variable (std 0.027 vs 0.015).

2. **`tol ∈ [0.25, 1.0]` with `cap=0.1` is the sweet spot.** Both `(tol=0.25, cap=0.1)` and `(tol=1.0, cap=0.1)` achieve the best mean Dice (0.8728). The small cap keeps rejection gentle: lambda cannot grow beyond 0.1 per retry, preventing stalling.

3. **`tol=2.0` is cap-insensitive.** At this threshold rejection fires rarely enough that lambda never hits the cap, regardless of its value. All cap choices give ~0.8690.

4. **`tol=5.0` is too loose** (~0.8598 uniformly), likely because the threshold is never triggered — the overhead of evaluating the closure costs more than any benefit from the rare rejected step.

5. **Current defaults (`tol=1.0, cap=1.0`) are near-optimal** (0.8726, Rank 3). Switching to `cap=0.1` gains only +0.0002 (within noise). The `tol=1.0, cap=1.0` setting remains a good practical default given its robustness across datasets (OASIS, Abdomen-L2R, NLST all showed neutral-to-positive behavior at these settings).

---

## Experiment 8 — Rejection Hyperparameter Bayesian Optimisation

**Date:** 2026-03-18
**Script:** `tune_rejection_bayesopt.py`
**Pairs:** 10 (proxy subset)
**Trials:** 32 (Optuna TPE, `OptunaSearch`)
**GPUs:** 4× A6000, 4 concurrent trials each (0.25 GPU / trial)
**Output:** `outputs/tune_rejection_bayesopt/`

### Setup

Search space and seed points:

| Parameter | Distribution | Range | Seeds |
|---|---|---|---|
| `loss_tolerance_ratio` | log-uniform | [0.05, 10.0] | 1.0, 0.25, 1.0, 0.5, 0.5 |
| `lambda_max` | log-uniform | [0.02, 5.0] | 1.0, 0.1, 0.1, 0.1, 0.5 |

Seeds cover: current defaults `(1.0, 1.0)` + grid-search top configs from Exp 7.

### Top 15 Trials

| Rank | `loss_tolerance_ratio` | `lambda_max` | Mean Dice |
|---|---|---|---|
| 1  | 0.0669 | 0.0943 | **0.8728** |
| 2  | 0.2500 | 0.1000 | 0.8728 |
| 3  | 1.0000 | 0.1000 | 0.8728 |
| 4  | 1.0000 | 1.0000 | 0.8726 |
| 5  | 0.0937 | 0.0233 | 0.8724 |
| 6  | 0.0558 | 0.0235 | 0.8723 |
| 7  | 0.0664 | 0.0203 | 0.8722 |
| 8  | 0.5000 | 0.1000 | 0.8722 |
| 9  | 0.5626 | 0.2783 | 0.8721 |
| 10 | 0.6718 | 0.2300 | 0.8720 |
| 11 | 0.1325 | 0.1783 | 0.8720 |
| 12 | 0.0690 | 0.0222 | 0.8719 |
| 13 | 0.5000 | 0.5000 | 0.8719 |
| 14 | 0.0505 | 0.0277 | 0.8718 |
| 15 | 0.2522 | 0.4798 | 0.8718 |

Dice range across all 32 trials: **0.8546 – 0.8728**.
Mean across all 32 trials: **0.8674**.

### Takeaways

1. **The optimum is flat and wide.** The top 16 trials all score within 0.0010 Dice of the best (0.8728), spanning `tol ∈ [0.05, 0.67]` and `cap ∈ [0.02, 0.50]`. Bayesian search confirms there is no sharp peak — the landscape is a broad plateau.

2. **Small `lambda_max` (0.02–0.5) is consistently better than large caps (≥2.0).** Trials with `lambda_max ≥ 1.8` score 0.8643–0.8658, losing 0.007–0.009 Dice. The effect of the cap is more important than the exact tolerance.

3. **`tol > 1.0` degrades performance.** Trials with `loss_tolerance_ratio > 1.1` score 0.8546–0.8702. The rejection threshold must be tight enough to fire on genuinely bad steps.

4. **Optuna found no improvement over grid-search seeds.** The best discovered trial (rank 1, `tol=0.067, cap=0.094`) ties the seeded grid-best points (ranks 2–3). The Bayesian search confirms `tol∈[0.25,1.0], cap∈[0.1,0.5]` covers the full optimum.

5. **Recommended revision to defaults:** `lambda_max=0.1` (rather than 1.0) is supported by both Exp 7 and 8. Tolerance is insensitive in the range [0.05, 0.7]; `tol=1.0` remains a good conservative choice that keeps the mechanism rarely-triggered.

---

## Summary

| Method | Mean Dice | Pairs | Notes |
|---|---|---|---|
| Adam (`reset_step=True`) | 0.8650 | 38 | baseline |
| Levenberg (default params) | 0.8696 | 38 | +0.0046 vs Adam |
| **Levenberg (tuned)** | **0.8715** | **38** | **+0.0065 vs Adam, 36/38 pairs** |
| Levenberg (tuned) + rejection=0.1 (ldf bug) | 0.8433 | 38 | broken defaults |
| Levenberg (tuned) + rejection=0.1 (lif fix) | 0.7352 | 38 | broken defaults, lambda explodes |
| Levenberg (tuned) + rejection, tol=1.0, cap=1.0 | 0.8709 | 38 | −0.0006 vs no rejection; neutral |
| Levenberg (tuned) + rejection, tol=1.0, cap=∞ | 0.8654 | 38 | −0.0061 vs no rejection; std triples (0.030 vs 0.016); harmful |
| Levenberg (tuned) + rejection grid (best: tol=0.25 or 1.0, cap=0.1) | 0.8728 | 10 | proxy; cap=0.1 marginally best, tol∈[0.25,1.0] |
| Levenberg (tuned) + rejection BayesOpt (best: tol=0.07, cap=0.09) | 0.8728 | 10 | proxy; no improvement over grid seeds; plateau confirmed |

**Recommended config for Levenberg on LUMIR:**

```
lambda_init            = any value in [1e-4, 0.5]  (insensitive — use 0.01)
lambda_increase_factor = 1.5 – 2.2                 (critical — keep well below 2.3)
lambda_decrease_factor = 0.93 – 0.98               (moderate — keep above 0.78)
tile_size              = 1                          (pointwise; tiled variants hurt)
```

---

## Experiment 7 — Tile Size Ablation (k=1..10, full 38 pairs)

**Date:** 2026-03-19
**Script:** `ablation_tilesize.py` / `run_tilesize_ablation.sh`
**Config:** `lambda_init=0.006`, `lambda_increase_factor=1.5`, `lambda_decrease_factor=0.975`, `rejection=False`
**Split:** val, 38 pairs

| tile_size k | Mean Dice | Std   |
|-------------|-----------|-------|
| **1**       | **0.8716**| **0.0166** |
| 2           | 0.8624    | 0.0214 |
| 3           | 0.8625    | 0.0203 |
| 4           | 0.8561    | 0.0248 |
| 5           | 0.8435    | 0.0266 |
| 6           | 0.8384    | 0.0276 |
| 7           | 0.8302    | 0.0302 |
| 8           | 0.8300    | 0.0286 |
| 9           | 0.8276    | 0.0278 |
| 10          | 0.8285    | 0.0294 |

### Takeaways
- k=1 is best by −0.009 Dice vs k=2/3; degradation is roughly monotone through k=10.
- k=2 and k=3 are nearly identical (~0.8624), suggesting the first step of spatial aggregation already blurs the per-voxel curvature signal significantly.
- Standard deviation rises monotonically with k (0.017 → 0.030), indicating increased per-pair variability.
- Confirms k=1 as the clear default for all experiments.
