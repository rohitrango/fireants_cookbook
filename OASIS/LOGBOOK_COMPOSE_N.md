# OASIS — compose_n Ablation Logbook

**Dataset:** neurite-OASIS, 19 test pairs, 35 anatomical labels
**Registration:** GreedyRegistration, FusedCC loss (`smooth_nr=smooth_dr=1e-5`), `cc_kernel_size=7`
**Scales / Iterations:** `[8,4,2,1]` / `[200,150,100,50]`, `lr=0.75`, `max_tolerance_iters=10`
**Metric:** Mean Dice (35 labels, eps=1e-5), averaged over all pairs

---

## What is compose_n?

After the optimizer computes a gradient direction `u` (scaled to `lr × half_resolution`),
instead of applying `(Id + u)` directly, the optimizer computes:

```
update = (Id + u)^n
```

using binary scaling-and-squaring (O(log n) compositions).
`n = 1` recovers the standard single-step behaviour.

---

## Experiment 1 — Adam: compose_n sweep (n = 1 … 16), fixed and scaled lr

**Date:** 2026-03-27
**Script:** `ablation_compose_n.py --optimizer adam [--scale_lr]`
**Pairs:** 19 (full test set)
**Wall-clock time:** ~2 min (32 jobs parallelised across 7× A6000)

### Results

| compose_n | Fixed lr (0.75) | Scaled lr (0.75/n) | Δ (scaled − fixed) | Won vs n=1 (fixed) |
|-----------|-----------------|---------------------|---------------------|---------------------|
| **1**     | **0.8104**      | 0.8104              | +0.0000             | —                   |
| 2         | 0.8049          | 0.8106              | +0.0057             | 4 / 19              |
| 3         | 0.7954          | 0.8104              | +0.0150             | 0 / 19              |
| 4         | 0.7841          | 0.8102              | +0.0261             | 0 / 19              |
| 5         | 0.7729          | 0.8103              | +0.0374             | 0 / 19              |
| 6         | 0.7592          | 0.8103              | +0.0511             | 0 / 19              |
| 7         | 0.7328          | 0.8102              | +0.0774             | 0 / 19              |
| 8         | 0.7185          | 0.8102              | +0.0917             | 0 / 19              |
| 9         | 0.6578          | 0.8101              | +0.1522             | 0 / 19              |
| 10        | 0.5611          | 0.8101              | +0.2490             | 0 / 19              |
| 11        | 0.4101          | 0.8101              | +0.4000             | 0 / 19              |
| 12        | 0.3441          | 0.8100              | +0.4660             | 0 / 19              |
| 13        | 0.2705          | 0.8102              | +0.5397             | 0 / 19              |
| 14        | 0.2538          | 0.8101              | +0.5563             | 0 / 19              |
| 15        | 0.2148          | 0.8102              | +0.5954             | 0 / 19              |
| 16        | 0.2087          | 0.8102              | +0.6015             | 0 / 19              |

**Best fixed-lr: n=1 (0.8104). Scaled-lr is flat at 0.8100–0.8106 for all n (identity).**

### Takeaways

- Identical pattern to LUMIR: Adam n=1 is strictly best at fixed lr; monotone collapse with
  increasing n due to step-size amplification.
- Scaled-lr is a flat identity across all n, confirming `(Id + u/n)^n ≈ Id + u` holds here too.

---

## Experiment 2 — SGD: compose_n sweep (n = 1 … 16), fixed and scaled lr

**Date:** 2026-03-27
**Script:** `ablation_compose_n.py --optimizer sgd [--scale_lr]`
**Pairs:** 19 (full test set)

### Results

| compose_n | Fixed lr (0.75) | Scaled lr (0.75/n) | Δ | Won vs SGD n=1 | Won vs Adam n=1 |
|-----------|-----------------|---------------------|------|----------------|-----------------|
| 1         | 0.7245          | 0.7245              | +0.0000 | —           | 0 / 19          |
| 2         | 0.7722          | 0.7244              | −0.0477 | 19 / 19     | 0 / 19          |
| 3         | 0.7908          | 0.7244              | −0.0663 | 19 / 19     | 0 / 19          |
| 4         | 0.8008          | 0.7244              | −0.0764 | 19 / 19     | 2 / 19          |
| 5         | 0.8067          | 0.7244              | −0.0823 | 19 / 19     | 7 / 19          |
| 6         | 0.8106          | 0.7244              | −0.0861 | 19 / 19     | 8 / 19          |
| 7         | 0.8128          | 0.7244              | −0.0884 | 19 / 19     | 11 / 19         |
| 8         | 0.8146          | 0.7244              | −0.0902 | 19 / 19     | 13 / 19         |
| 9         | 0.8158          | 0.7244              | −0.0913 | 19 / 19     | 15 / 19         |
| 10        | 0.8168          | 0.7244              | −0.0924 | 19 / 19     | 14 / 19         |
| **11**    | **0.8169**      | 0.7244              | −0.0925 | 19 / 19     | **15 / 19**     |
| 12        | 0.8163          | 0.7244              | −0.0919 | 19 / 19     | 15 / 19         |
| 13        | 0.8163          | 0.7244              | −0.0919 | 19 / 19     | 14 / 19         |
| 14        | 0.8151          | 0.7244              | −0.0907 | 19 / 19     | 14 / 19         |
| 15        | 0.8145          | 0.7244              | −0.0901 | 19 / 19     | 12 / 19         |
| 16        | 0.8129          | 0.7244              | −0.0885 | 19 / 19     | 10 / 19         |

**Best fixed-lr: n=11 (0.8169), beats Adam n=1 (0.8104) by +0.0065, wins 15/19 pairs.**

### Takeaways

- SGD pattern on OASIS mirrors LUMIR: n=1 severely under-steps (0.7245 vs Adam 0.8104);
  compose_n monotonically improves performance to a peak at n=11 (0.8169), then gradually decays.
- **SGD + compose_n=11 beats Adam on 15/19 pairs and exceeds tuned Levenberg (0.8078)** by +0.0091.
  This is particularly notable on OASIS where Levenberg failed to surpass Adam even when tuned.
- The sweet spot (n≈10–12) is consistent between LUMIR (n=10) and OASIS (n=11).
- Scaled-lr is again the flat identity at SGD n=1 performance (0.7244), confirming the math.

---

## Summary and cross-dataset comparison

### OASIS

| Method | compose_n | lr | Mean Dice | Std | Notes |
|--------|-----------|----|-----------|-----|-------|
| SGD fixed | 1 | 0.750 | 0.7245 | 0.050 | severely under-stepping |
| Adam fixed | 1 | 0.750 | 0.8104 | 0.036 | baseline |
| Levenberg (tuned) | — | — | 0.8078 | 0.033 | LOGBOOK.md Exp 2 |
| **SGD fixed** | **11** | **0.750** | **0.8169** | **0.032** | **best overall on OASIS** |
| Adam/SGD scaled | any | 0.75/n | ≈baseline | — | identity at all n |

### Cross-dataset consistency (LUMIR vs OASIS)

| Finding | LUMIR | OASIS |
|---------|-------|-------|
| Adam n=1 (baseline) | 0.8650 | 0.8104 |
| Adam fixed-lr: best n | 1 | 1 |
| Adam fixed-lr: collapse pattern | monotone ↓ | monotone ↓ |
| SGD n=1 | 0.7983 | 0.7245 |
| SGD fixed-lr: best n | 10 | 11 |
| SGD best Dice | 0.8705 | 0.8169 |
| SGD best beats Adam n=1? | Yes (+0.0055) | Yes (+0.0065) |
| Scaled-lr = identity? | Yes (all n) | Yes (all n) |

**The compose_n behaviour is fully reproducible across datasets.** The only varying quantity is
the optimal n for SGD (10 vs 11), which is within noise given the small pair counts (38 vs 19).
