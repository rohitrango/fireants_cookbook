# LUMIR — compose_n Ablation Logbook

**Dataset:** LUMIR-L2R2024 val split, 38 pairs, 35 anatomical labels
**Registration:** GreedyRegistration, FusedCC loss (`smooth_nr=smooth_dr=1e-5`), `cc_kernel_size=7`
**Scales / Iterations:** `[8,4,2,1]` / `[200,150,100,50]`, `lr=0.75`, `max_tolerance_iters=10`
**Optimizer:** Adam (`reset_step=True`), `compose_n` swept 1 → 16
**Metric:** Mean Dice (35 labels, eps=1e-5), averaged over all pairs

---

## What is compose_n?

After the Adam update step computes a gradient direction `u` (scaled to `lr × half_resolution`),
instead of applying `(Id + u)` directly, the optimizer computes:

```
update = (Id + u)^n
```

using binary scaling-and-squaring (O(log n) compositions).
For `n = 13 = 8 + 4 + 1`:

```
update = (Id + u)^8  ∘  (Id + u)^4  ∘  (Id + u)^1
```

This `update` is then composed with the existing warp in the usual way.
`n = 1` recovers the standard single-step behaviour.

**Motivation:** a single step of size `lr` may produce a diffeomorphic map,
but self-composing it `n` times produces a larger diffeomorphism with the
same guaranteed regularity while keeping individual substeps small.
This is analogous to scaling-and-squaring in stationary-velocity-field (SVF)
methods, but applied to the discrete Adam update rather than a velocity field.

---

## Experiment — compose_n sweep (n = 1 … 16)

**Date:** 2026-03-26
**Script:** `ablation_compose_n.py`
**Runner:** `run_compose_n_ablation.sh`
**Pairs:** 38 (full val set)
**Wall-clock time:** ~4 min total (16 jobs parallelised across 7× A6000)

### How to run

```bash
# Full 38-pair run
bash run_compose_n_ablation.sh outputs/compose_n 16

# Quick proxy with 10 pairs
bash run_compose_n_ablation.sh outputs/compose_n_proxy 16 10
```

### Results

| compose_n | Mean Dice | Std    | Worst pair | Best pair | Won vs n=1 |
|-----------|-----------|--------|------------|-----------|------------|
| **1**     | **0.8650**| 0.0201 | 0.8066     | 0.8920    | —          |
| 2         | 0.8530    | 0.0306 | 0.7688     | 0.8969    | 2 / 38     |
| 3         | 0.8391    | 0.0417 | 0.7264     | 0.8952    | 1 / 38     |
| 4         | 0.8240    | 0.0508 | 0.7009     | 0.8922    | 1 / 38     |
| 5         | 0.8046    | 0.0701 | 0.6427     | 0.8860    | 0 / 38     |
| 6         | 0.7917    | 0.0745 | 0.6362     | 0.8841    | 0 / 38     |
| 7         | 0.7699    | 0.0866 | 0.5767     | 0.8828    | 0 / 38     |
| 8         | 0.7302    | 0.1089 | 0.4898     | 0.8694    | 0 / 38     |
| 9         | 0.6602    | 0.1328 | 0.4225     | 0.8401    | 0 / 38     |
| 10        | 0.5377    | 0.1370 | 0.2707     | 0.8130    | 0 / 38     |
| 11        | 0.4517    | 0.1168 | 0.2680     | 0.7756    | 0 / 38     |
| 12        | 0.3683    | 0.1011 | 0.2157     | 0.6666    | 0 / 38     |
| 13        | 0.3324    | 0.0874 | 0.1872     | 0.5812    | 0 / 38     |
| 14        | 0.3038    | 0.0946 | 0.1494     | 0.5136    | 0 / 38     |
| 15        | 0.2821    | 0.0895 | 0.1595     | 0.4771    | 0 / 38     |
| 16        | 0.2570    | 0.0660 | 0.1580     | 0.4594    | 0 / 38     |

### Progression relative to n=1

| n  | Δ Mean Dice | Std ratio (vs n=1) |
|----|-------------|---------------------|
| 1  | 0.0000      | 1.00×               |
| 2  | −0.0120     | 1.52×               |
| 4  | −0.0410     | 2.53×               |
| 8  | −0.1348     | 5.42×               |
| 16 | −0.6080     | 3.28× (collapsed)   |

### Takeaways

1. **n=1 is strictly best.** Dice decreases monotonically with n; no value of n > 1 ever improves
   the per-pair mean for more than 2/38 pairs, and those marginal wins at n=2 are overwhelmed by
   severe losses on other pairs.

2. **The collapse is caused by step-size amplification.** The current `lr=0.75` is tuned so that a
   single `(Id + u)` step is diffeomorphic and well-scaled. Composing it n times multiplies the
   effective displacement by roughly n, causing large-n updates to massively overshoot.  To make
   compose_n useful at n > 1 the learning rate must be rescaled by approximately `1/n`; at
   constant lr the method is equivalent to inflating lr by ×n.

3. **Variance explodes before collapse.** Std rises from 0.020 (n=1) to 0.137 (n=10) before
   falling again at n=12–16 — by that point registration has collapsed uniformly rather than
   variably, so variance decreases again.  The worst pair reaches Dice 0.27 at n=10 and 0.15 at
   n=14.

4. **Recommendation:** Keep `compose_n=1` (the default) for all LUMIR experiments at the current
   lr=0.75.  If compose_n > 1 is to be explored, pair it with `lr = 0.75 / n` to keep the
   effective step size constant, and re-run this ablation.

---

## Experiment — compose_n sweep with lr scaled by 1/n

**Date:** 2026-03-26
**Script:** `ablation_compose_n.py --scale_lr`
**Pairs:** 38 (full val set)
**lr schedule:** `lr = 0.75 / n` for each n
**Wall-clock time:** ~2 min (16 jobs parallelised across 7× A6000)

### Motivation

The fixed-lr ablation showed monotone collapse — diagnosed as step-size amplification by ×n.
This experiment holds the effective displacement constant by dividing lr by n, so
`(Id + u)^n` with `lr/n` makes the same total move as `(Id + u)^1` with `lr`.

### Results

| compose_n | Fixed lr (0.75) | Scaled lr (0.75/n) | Δ (scaled − fixed) |
|-----------|-----------------|---------------------|---------------------|
| 1         | 0.8650          | 0.8650              | +0.0000             |
| 2         | 0.8530          | 0.8651              | +0.0121             |
| 3         | 0.8391          | 0.8650              | +0.0258             |
| 4         | 0.8240          | 0.8650              | +0.0410             |
| 5         | 0.8046          | 0.8649              | +0.0604             |
| 6         | 0.7917          | 0.8650              | +0.0733             |
| 7         | 0.7699          | 0.8649              | +0.0950             |
| 8         | 0.7302          | 0.8649              | +0.1348             |
| 9         | 0.6602          | 0.8649              | +0.2047             |
| 10        | 0.5377          | 0.8650              | +0.3274             |
| 11        | 0.4517          | 0.8649              | +0.4132             |
| 12        | 0.3683          | 0.8651              | +0.4968             |
| 13        | 0.3324          | 0.8650              | +0.5326             |
| 14        | 0.3038          | 0.8650              | +0.5612             |
| 15        | 0.2821          | 0.8651              | +0.5830             |
| 16        | 0.2570          | 0.8651              | +0.6081             |

All scaled-lr runs: std ≈ 0.0199–0.0201, worst pair ≈ 0.8068, best pair ≈ 0.8919.

### Takeaways

1. **Scaling lr by 1/n perfectly recovers n=1 performance across every value of n.**
   Mean Dice is 0.8649–0.8651 for all n=1..16, within rounding noise of the n=1 baseline (0.8650).
   Std, worst-pair, and best-pair are also identical within noise.

2. **compose_n at matched step size is a mathematical identity, not an improvement.**
   `(Id + u/n)^n ≈ Id + u` for small u (first-order Taylor expansion), so for the step sizes
   used here — where `u ≈ lr × half_resolution ≈ 0.75/max_dim` is already small — the
   n-fold self-composition converges to the same displacement as a single step.
   The result confirms this analytically: there is no Dice gain at any n.

3. **compose_n adds O(log n) extra warp-compositions per optimizer step with zero benefit.**
   For n=16, this is 4 extra `warp_composer` calls per iteration (binary decomposition:
   log₂16 = 4 squarings) with no accuracy gain.  The feature is computationally wasteful at the
   step sizes typical of multi-scale deformable registration.

4. **When could compose_n help?** The feature would only be beneficial if the single-step
   update `(Id + u)` is *not* a good first-order approximation of a large diffeomorphism — i.e.,
   when individual steps are large enough that linearisation breaks down.  At the default lr and
   normalization in FireANTs this condition is never met.  A potential use case would be very
   coarse-scale initialisation steps with large lr, but that is not the LUMIR regime.

5. **Recommendation: keep `compose_n=1` (default).** The feature has no practical value at
   typical FireANTs step sizes and should not be used unless paired with lr >> 0.75 / half_res.

---

---

## Experiment — SGD: compose_n sweep, fixed lr and scaled lr

**Date:** 2026-03-26
**Script:** `ablation_compose_n.py --optimizer sgd [--scale_lr]`
**Pairs:** 38 (full val set)
**lr:** fixed=0.75, scaled=0.75/n
**Wall-clock time:** ~8 min (32 jobs parallelised across 7× A6000)

### SGD fixed lr=0.75

| compose_n | Mean Dice | Std    | Worst pair | Best pair | Δ vs SGD n=1 | Won vs Adam n=1 |
|-----------|-----------|--------|------------|-----------|--------------|-----------------|
| 1         | 0.7983    | 0.0364 | 0.6540     | 0.8451    | +0.0000      | 0 / 38          |
| 2         | 0.8340    | 0.0282 | 0.7136     | 0.8689    | +0.0357      | 2 / 38          |
| 3         | 0.8495    | 0.0232 | 0.7524     | 0.8796    | +0.0512      | 5 / 38          |
| 4         | 0.8578    | 0.0206 | 0.7738     | 0.8844    | +0.0595      | 10 / 38         |
| 5         | 0.8629    | 0.0190 | 0.7886     | 0.8874    | +0.0645      | 16 / 38         |
| 6         | 0.8661    | 0.0180 | 0.7992     | 0.8890    | +0.0678      | 18 / 38         |
| 7         | 0.8682    | 0.0174 | 0.8078     | 0.8907    | +0.0699      | 19 / 38         |
| 8         | 0.8696    | 0.0169 | 0.8154     | 0.8924    | +0.0713      | 24 / 38         |
| 9         | 0.8702    | 0.0167 | 0.8206     | 0.8937    | +0.0719      | 27 / 38         |
| **10**    | **0.8705**| **0.0165** | **0.8246** | **0.8931** | **+0.0721** | **29 / 38** |
| 11        | 0.8702    | 0.0162 | 0.8277     | 0.8936    | +0.0719      | 28 / 38         |
| 12        | 0.8696    | 0.0159 | 0.8304     | 0.8928    | +0.0712      | 25 / 38         |
| 13        | 0.8685    | 0.0158 | 0.8305     | 0.8916    | +0.0702      | 24 / 38         |
| 14        | 0.8674    | 0.0155 | 0.8298     | 0.8910    | +0.0691      | 20 / 38         |
| 15        | 0.8661    | 0.0156 | 0.8271     | 0.8906    | +0.0678      | 17 / 38         |
| 16        | 0.8647    | 0.0158 | 0.8260     | 0.8900    | +0.0663      | 14 / 38         |

**Best: n=10, mean Dice = 0.8705** (+0.0721 over SGD n=1; beats Adam n=1 on 29/38 pairs)

### SGD scaled lr=0.75/n

Flat across all n: mean = 0.7982–0.7983, std ≈ 0.036, min ≈ 0.654. Identical to SGD n=1 at every value of n, confirming the mathematical identity `(Id + u/n)^n ≈ Id + u`.

### Takeaways

1. **SGD and Adam behave in opposite directions.** For Adam, compose_n=1 is best and larger n
   causes monotone collapse. For SGD, compose_n=1 is the *worst* and performance rises
   monotonically to a peak at n=10 before gradually falling.

2. **SGD n=1 is severely under-stepping.** At lr=0.75, SGD gives only 0.7983 Dice — far below
   Adam's 0.8650. The per-pixel gradient normalization in SGD (each pixel scaled independently)
   produces a much smaller effective displacement field than Adam's global-max normalization.
   Compose_n compensates by amplifying the total displacement ~n-fold.

3. **The sweet spot is n≈10, where SGD (0.8705) surpasses Adam (0.8650) by +0.0055 and
   wins 29/38 pairs.** This is within 0.001 of tuned Levenberg (0.8715), and noticeably better
   than default Levenberg (0.8696). The result suggests that SGD with enough self-composition
   is a competitive optimizer for this task, without any momentum or second-moment estimation.

4. **Variance decreases monotonically with n for SGD.** Std falls from 0.036 (n=1) to 0.016
   (n=10+), and worst-pair Dice improves from 0.654 to 0.825. Compose_n acts as a de-facto
   step-size normalizer for the per-pixel SGD, pushing the distribution of per-pair Dice
   upward and compressing its spread.

5. **The scaled-lr result is again a flat identity.** `(Id + u/n)^n ≈ Id + u` holds — scaling
   by 1/n exactly counteracts the amplification, recovering SGD n=1 performance at all n.
   There is no free lunch: the benefit of compose_n with SGD arises entirely from the larger
   effective step size it provides, not from any richer diffeomorphic structure.

6. **Why does compose_n help SGD but not Adam?** Adam already computes a well-scaled step via
   bias-corrected second-moment normalization with global-max rescaling. Its n=1 step is
   calibrated to move the image by `~lr × half_resolution` in the worst-case pixel. SGD's
   per-pixel normalization produces steps that are on average much smaller; compose_n restores
   the missing effective amplitude.

---

## Reference: full results summary

| Method | compose_n | lr | Mean Dice | Std | Notes |
|--------|-----------|-----|-----------|-----|-------|
| SGD, fixed lr | 1 | 0.750 | 0.7983 | 0.036 | severely under-stepping |
| SGD, fixed lr | 10 | 0.750 | **0.8705** | 0.017 | **best SGD; beats Adam n=1** |
| Adam, fixed lr | 1 | 0.750 | 0.8650 | 0.020 | LOGBOOK.md Exp 1 baseline |
| Adam, fixed lr | 2–16 | 0.750 | 0.257–0.853 | — | monotone collapse |
| Adam, scaled lr | any | 0.75/n | 0.8650 | 0.020 | identity at all n |
| SGD, scaled lr | any | 0.75/n | 0.7983 | 0.036 | identity at all n |
| Levenberg (default) | — | — | 0.8696 | 0.018 | LOGBOOK.md Exp 1 |
| Levenberg (tuned) | — | — | 0.8715 | 0.016 | LOGBOOK.md Exp 4 |
