# Results

Replication of Christophe Beney and Damir Filipović, *Kernel conditional factor models*,
[arXiv:2612.39817](https://arxiv.org/abs/2612.39817), 2026.

All data are simulated from the models of Section 7. Every experiment ran in the configuration of
the paper: T = 200 periods, 20 panels per case, all six pairs (s, M), tolerance 10⁻⁶ of the duality
gap, five folds and five values of λ.

## Summary

- **Tables 1 to 4.** All 78 median errors of Tables 1 to 3 and all 90 entries of Table 4 are within
  10% of the paper. The kernel factor estimator has a smaller median error than IPCA with every K in
  all cases. Two average numbers of factors, one in Table 1 and one in Table 3, are off by 13% and
  15% (partially reproduced).
- **Statements in the text.** Most hold. Those that do not are two limits missed by a small margin,
  three counts over the 18 cases of Table 4, the growth of one ratio with M in model 3, and the one
  table entry that changes with six starts of IPCA.
- **Appendix E.** The warm start usually saves iterations, but the largest counts from G⁰ are above
  the paper's. In one of the 24 runs it needs more iterations than the start 0. The larger counts for
  T' = 201 have no identified cause.

## How to read the tables

- Cells show the value found here, with the paper's value in parentheses. Errors are medians of err_T
  (Eq. 31) over 20 panels.
- A number is *reproduced* within 10% of the paper's value, *not reproduced* if it differs by more
  than 50%, and *partially reproduced* in between.
- For a range, the smallest and the largest value are compared with the range. A value inside it is
  reproduced; outside it, the same percentages apply to the distance from the nearer end.
- Counts must be equal and stated upper limits must hold; otherwise they are not reproduced.
- As in Section 7.1, a median error counts as below another one only if the two differ by more than
  the standard error of each.

The unrounded comparisons are in `exp1_comparison.csv` to `exp4_comparison.csv`, and the statements
in `exp1_claims.csv` to `exp5_claims.csv`.

## Model 1 simulation: kernel factor estimator vs IPCA (K=1,2,3) vs oracle-loading benchmark, nonlinear loading y(1)y(2)

Reproduces Table 1. The return function has four factors, and the loading y(1)y(2) is not linear in
the characteristics, so IPCA cannot represent it. The benchmark regresses the returns of each period
on the four true loadings.

| s | M | Kernel: λ/λ_max | d̂_T | error | IPCA K=1 | IPCA K=2 | IPCA K=3 | Benchmark | Verdict |
|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 25 | 0.10 (0.10) | 8.8 (8.1) | 0.243 (0.247) | 0.558 (0.552) | 0.469 (0.460) | 0.381 (0.377) | 0.199 (0.203) | all reproduced |
| 0.5 | 100 | 0.03 (0.03) | 22.1 (22.3) | 0.149 (0.145) | 0.562 (0.544) | 0.473 (0.453) | 0.377 (0.359) | 0.100 (0.099) | all reproduced |
| 0.5 | 400 | 0.03 (0.03) | 5.2 (6.0) | 0.091 (0.090) | 0.556 (0.547) | 0.465 (0.460) | 0.374 (0.366) | 0.050 (0.050) | d̂_T: partially reproduced; others reproduced |
| 2 | 25 | 0.30 (0.30) | 11.8 (11.1) | 0.647 (0.634) | 0.687 (0.679) | 0.730 (0.730) | 0.774 (0.772) | 0.804 (0.797) | all reproduced |
| 2 | 100 | 0.30 (0.30) | 4.0 (4.0) | 0.465 (0.448) | 0.595 (0.589) | 0.546 (0.541) | 0.509 (0.499) | 0.401 (0.399) | all reproduced |
| 2 | 400 | 0.10 (0.10) | 10.7 (9.9) | 0.249 (0.249) | 0.563 (0.566) | 0.481 (0.488) | 0.408 (0.412) | 0.198 (0.200) | all reproduced |

| Statement | Here | Paper | Verdict |
|---|---|---|---|
| cases with kernel below IPCA for every K | 6 | 6 | reproduced |
| smallest IPCA median error / kernel (min) | 1.062 | 1.071 to 4.067 | reproduced |
| smallest IPCA median error / kernel (max) | 4.100 | 1.071 to 4.067 | reproduced |
| values of s for which this ratio grows with M, kernel | 2 | 2 | reproduced |
| values of s for which the error falls with M, kernel | 2 | 2 | reproduced |
| largest standard error / median error | 0.022 | at most 0.02 | not reproduced |

- The error of the best IPCA relative to the kernel factor estimator grows with M, as in the paper.
- For s = 0.5 and M = 400 the average number of factors is 5.2 instead of 6.0. With the λ implied by
  Table 4 it is 5.55, within 10% of the paper (`sensitivity_lambda.csv`).
- The largest standard error is 2.2% of its median, above the paper's 2%. Over 20 further sets of 20
  panels, this maximum over the IPCA entries of Table 1 lies between 1.3% and 2.4% and is at most 2%
  in 85% of the sets (`sensitivity_standard_error.csv`). The miss is within the variation between
  random draws.

Figure: `exp1_median_errors.png`.

## Model 2 simulation: kernel factor estimator vs IPCA (K=1,2) with a return function that has infinitely many factors

Reproduces Table 2. Each asset has one characteristic, and the random location of the bump gives the
return function infinitely many factors.

| s | M | Kernel: λ/λ_max | d̂_T | error | IPCA K=1 | IPCA K=2 | Verdict |
|---|---|---|---|---|---|---|---|
| 0.5 | 25 | 0.03 (0.03) | 7.0 (6.7) | 0.189 (0.190) | 0.405 (0.412) | 0.292 (0.293) | all reproduced |
| 0.5 | 100 | 0.03 (0.03) | 5.0 (5.0) | 0.117 (0.120) | 0.414 (0.410) | 0.283 (0.278) | all reproduced |
| 0.5 | 400 | 0.01 (0.01) | 6.3 (6.1) | 0.060 (0.061) | 0.411 (0.405) | 0.278 (0.268) | all reproduced |
| 2 | 25 | 0.30 (0.30) | 3.0 (2.9) | 0.533 (0.529) | 0.572 (0.566) | 0.625 (0.619) | all reproduced |
| 2 | 100 | 0.10 (0.10) | 5.0 (5.0) | 0.323 (0.330) | 0.456 (0.459) | 0.390 (0.398) | all reproduced |
| 2 | 400 | 0.03 (0.03) | 7.2 (7.3) | 0.197 (0.195) | 0.417 (0.416) | 0.302 (0.303) | all reproduced |

| Statement | Here | Paper | Verdict |
|---|---|---|---|
| cases with kernel below IPCA for every K | 6 | 6 | reproduced |
| smallest IPCA median error / kernel (min) | 1.073 | 1.07 to 4.393 | reproduced |
| smallest IPCA median error / kernel (max) | 4.641 | 1.07 to 4.393 | reproduced |
| values of s for which this ratio grows with M, kernel | 2 | 2 | reproduced |
| values of s for which the error falls with M, kernel | 2 | 2 | reproduced |
| largest standard error / median error | 0.021 | at most 0.02 | not reproduced |
| average number of factors of kernel (min) | 2.950 | 2.9 to 7.3 | reproduced |
| average number of factors of kernel (max) | 7.150 | 2.9 to 7.3 | reproduced |

- The estimated number of factors stays between 2.95 and 7.15 although the true number is infinite.
- The largest standard error is 2.1% of its median. In the 20 further sets of panels the maximum over
  the IPCA entries of Table 2 lies between 1.1% and 2.0% and is at most 2% in 95% of the sets, so
  this miss is also within the variation between random draws.

Figure: `exp2_median_errors.png`.

## Model 3 simulation: kernel factor estimator with a common component (kernels k(1)k(2) vs k(1)) vs IPCA (K=1,2,3)

Reproduces Table 3. The second loading depends on the common component χ of the period. The loadings
can depend on χ with the kernel k(1)k(2), but not with k(1).

| s | M | k(1)k(2): λ/λ_max | d̂_T | error | k(1): λ/λ_max | d̂_T | error | IPCA K=1 | IPCA K=2 | IPCA K=3 | Verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.5 | 25 | 0.10 (0.10) | 3.0 (3.1) | 0.239 (0.235) | 0.10 (0.10) | 3.8 (3.5) | 0.251 (0.253) | 0.387 (0.390) | 0.298 (0.294) | 0.309 (0.306) | all reproduced |
| 0.5 | 100 | 0.03 (0.03) | 11.3 (11.1) | 0.121 (0.121) | 0.03 (0.03) | 11.6 (11.5) | 0.130 (0.129) | 0.389 (0.389) | 0.280 (0.286) | 0.284 (0.289) | all reproduced |
| 0.5 | 400 | 0.01 (0.01) | 20.4 (21.0) | 0.073 (0.074) | 0.01 (0.01) | 22.0 (21.2) | 0.077 (0.076) | 0.391 (0.389) | 0.279 (0.277) | 0.280 (0.278) | all reproduced |
| 2 | 25 | 0.30 (0.30) | 4.7 (4.3) | 0.518 (0.517) | 0.30 (0.30) | 4.8 (4.8) | 0.540 (0.541) | 0.553 (0.552) | 0.629 (0.634) | 0.739 (0.744) | all reproduced |
| 2 | 100 | 0.10 (0.10) | 15.2 (13.2) | 0.373 (0.354) | 0.10 (0.10) | 14.6 (13.3) | 0.382 (0.369) | 0.433 (0.431) | 0.393 (0.395) | 0.438 (0.438) | k(1)k(2) d̂_T: partially reproduced; others reproduced |
| 2 | 400 | 0.10 (0.10) | 3.0 (3.3) | 0.230 (0.230) | 0.10 (0.10) | 3.7 (3.7) | 0.246 (0.249) | 0.397 (0.400) | 0.309 (0.309) | 0.324 (0.325) | all reproduced |

| Statement | Here | Paper | Verdict |
|---|---|---|---|
| cases with kernel_k1k2 below IPCA for every K | 6 | 6 | reproduced |
| smallest IPCA median error / kernel_k1k2 (min) | 1.053 | 1.068 to 3.743 | reproduced |
| smallest IPCA median error / kernel_k1k2 (max) | 3.805 | 1.068 to 3.743 | reproduced |
| values of s for which this ratio grows with M, kernel_k1k2 | 1 | 2 | not reproduced |
| values of s for which the error falls with M, kernel_k1k2 | 2 | 2 | reproduced |
| cases with kernel_k1 below IPCA for every K | 6 | 6 | reproduced |
| smallest IPCA median error / kernel_k1 (min) | 1.025 | 1.02 to 3.645 | reproduced |
| smallest IPCA median error / kernel_k1 (max) | 3.619 | 1.02 to 3.645 | reproduced |
| values of s for which this ratio grows with M, kernel_k1 | 2 | 2 | reproduced |
| values of s for which the error falls with M, kernel_k1 | 2 | 2 | reproduced |
| largest standard error / median error | 0.012 | at most 0.02 | reproduced |
| panels with kernel_k1k2 below kernel_k1 | 120 | 120 | reproduced |
| reduction of the median error by k(2) (min) | 0.023 | 0.02 to 0.08 | reproduced |
| reduction of the median error by k(2) (max) | 0.067 | 0.02 to 0.08 | reproduced |

- The kernel k(1)k(2) has the smaller error in each of the 120 panels, as in the paper.
- For s = 2 the ratio of the best IPCA error to the error of k(1)k(2) is 1.068, 1.053 and 1.342 for
  M = 25, 100 and 400, so it does not grow from M = 25 to M = 100. The cause is the level of the
  chosen λ. The cross-validation chooses the same fraction as in the paper, but the threshold of the
  separate panel varies between draws. With the λ implied by Table 4, the same panels give 1.064,
  1.097 and 1.357, which grows with M (`sensitivity_lambda.csv`).
- The same λ moves the average number of factors for s = 2 and M = 100 from 15.2 to 13.7, against
  13.2 in the paper.

Figure: `exp3_median_errors.png`.

## Kernel factor estimator with lambda equal to the estimated noise level lambda_* and verification of the Corollary 6.4 bound (Table 4)

Reproduces Table 4 and the statements on the noise level in Section 7.3 and Appendix C. λ\* and δ_G are
averages over 4200 periods per case. "ratio" is the λ chosen by cross-validation divided by λ\*.

| Model | s | M | λ\* | ratio | bound | error | d̂_T | Verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 25 | 0.0268 (0.0268) | 0.65 (0.68) | 0.696 (0.695) | 0.291 (0.291) | 4.0 (4.0) | all reproduced |
| 1 | 0.5 | 100 | 0.0134 (0.0134) | 0.39 (0.39) | 0.495 (0.495) | 0.176 (0.173) | 4.0 (4.0) | all reproduced |
| 1 | 0.5 | 400 | 0.0067 (0.0067) | 0.83 (0.81) | 0.354 (0.354) | 0.101 (0.100) | 4.0 (4.0) | all reproduced |
| 1 | 2 | 25 | 0.1073 (0.1073) | 0.53 (0.55) | 1.377 (1.377) | 0.651 (0.646) | 3.8 (3.9) | all reproduced |
| 1 | 2 | 100 | 0.0537 (0.0536) | 1.00 (0.92) | 0.978 (0.978) | 0.466 (0.468) | 4.0 (4.0) | all reproduced |
| 1 | 2 | 400 | 0.0268 (0.0268) | 0.63 (0.65) | 0.695 (0.695) | 0.297 (0.297) | 4.0 (4.0) | all reproduced |
| 2 | 0.5 | 25 | 0.0518 (0.0519) | 0.29 (0.30) | 0.632 (0.632) | 0.245 (0.246) | 3.0 (3.0) | all reproduced |
| 2 | 0.5 | 100 | 0.0259 (0.0259) | 0.57 (0.61) | 0.447 (0.447) | 0.150 (0.150) | 4.0 (4.0) | all reproduced |
| 2 | 0.5 | 400 | 0.0130 (0.0130) | 0.37 (0.39) | 0.316 (0.316) | 0.089 (0.089) | 4.8 (4.8) | all reproduced |
| 2 | 2 | 25 | 0.2073 (0.2071) | 0.78 (0.82) | 1.264 (1.263) | 0.585 (0.574) | 2.0 (2.0) | all reproduced |
| 2 | 2 | 100 | 0.1036 (0.1037) | 0.49 (0.48) | 0.894 (0.894) | 0.397 (0.403) | 3.0 (2.9) | all reproduced |
| 2 | 2 | 400 | 0.0518 (0.0518) | 0.30 (0.28) | 0.632 (0.632) | 0.250 (0.245) | 3.0 (3.0) | all reproduced |
| 3 | 0.5 | 25 | 0.0221 (0.0220) | 1.07 (1.03) | 0.717 (0.713) | 0.230 (0.232) | 3.1 (3.2) | all reproduced |
| 3 | 0.5 | 100 | 0.0110 (0.0111) | 0.60 (0.60) | 0.504 (0.504) | 0.144 (0.144) | 3.5 (3.6) | all reproduced |
| 3 | 0.5 | 400 | 0.0056 (0.0055) | 0.42 (0.41) | 0.360 (0.360) | 0.086 (0.087) | 4.2 (4.2) | all reproduced |
| 3 | 2 | 25 | 0.0884 (0.0881) | 0.82 (0.84) | 1.416 (1.411) | 0.551 (0.550) | 2.4 (2.2) | all reproduced |
| 3 | 2 | 100 | 0.0442 (0.0441) | 0.49 (0.53) | 0.999 (0.998) | 0.362 (0.359) | 2.9 (3.0) | all reproduced |
| 3 | 2 | 400 | 0.0221 (0.0221) | 1.01 (0.99) | 0.709 (0.708) | 0.229 (0.231) | 3.1 (3.1) | all reproduced |

| Statement | Here | Paper | Verdict |
|---|---|---|---|
| trace norm of Q h0, model 1 | 8.682 | 8.68 | reproduced |
| trace norm of Q h0, model 2 | 3.852 | 3.85 | reproduced |
| trace norm of Q h0, model 3 | 11.049 | 11.05 | reproduced |
| largest delta_G | 0.018 | at most 0.017 | not reproduced |
| median error / bound (34) (min) | 0.240 | 0.24 to 0.48 | reproduced |
| median error / bound (34) (max) | 0.476 | 0.24 to 0.48 | reproduced |
| cases with the error at lambda_* below every IPCA | 15 | 15 | reproduced |
| cases with the chosen lambda below lambda_* | 16 | 17 | not reproduced |
| cases with a smaller error at the chosen lambda | 13 | 16 | not reproduced |
| cases with more factors at the chosen lambda | 15 | 16 | not reproduced |

- The median error is between 24% and 48% of the bound (34) in all 18 cases, as in the paper.
- **Three counts differ because of the level of the chosen λ.** The ratio is above 1 in two cases of
  model 3. One is the case that is also above 1 in the paper (1.07, paper 1.03). The other is s = 2,
  M = 400 (1.01, paper 0.99). With the λ implied by Table 4 on the same panels, the counts are 17, 16
  and 16, equal to the paper's (`sensitivity_lambda.csv`).
- **The limit on δ_G is missed in model 3 with M = 25**, where δ_G is 0.0180 for s = 0.5 and 0.0179
  for s = 2. Over 20 further sets of 4200 periods it lies between 0.0149 and 0.0184 and is at most
  0.017 in 70% of the sets (`sensitivity_delta.csv`). The miss is within the variation between
  random draws.

Figure: `exp4_error_and_bound.png`.

## Warm start for an expanding window: iteration counts of Algorithm 1 from G^0 versus the zero start (Appendix E)

A matrix computed for 200 periods is extended to T' = 201 and T' = 220 periods with the rows (66) and
used as the start G⁰. The paper reports only ranges over the twelve cases, so the cases have no
values to compare with.

| Model | s | M | T' | Iterations from 0 | Iterations from G⁰ | Share | Error of rows (66) vs full matrix |
|---|---|---|---|---|---|---|---|
| 1 | 0.5 | 25 | 201 | 101 | 39 | 39% | +3.8% |
| 1 | 0.5 | 25 | 220 | 106 | 61 | 58% | +3.1% |
| 1 | 0.5 | 100 | 201 | 119 | 77 | 65% | -1.7% |
| 1 | 0.5 | 100 | 220 | 117 | 158 | 135% | -1.6% |
| 1 | 0.5 | 400 | 201 | 84 | 35 | 42% | +1.2% |
| 1 | 0.5 | 400 | 220 | 86 | 56 | 65% | +3.7% |
| 1 | 2 | 25 | 201 | 107 | 28 | 26% | -4.4% |
| 1 | 2 | 25 | 220 | 66 | 31 | 47% | -3.3% |
| 1 | 2 | 100 | 201 | 29 | 13 | 45% | +1.8% |
| 1 | 2 | 100 | 220 | 29 | 15 | 52% | +1.5% |
| 1 | 2 | 400 | 201 | 39 | 20 | 51% | -1.3% |
| 1 | 2 | 400 | 220 | 39 | 25 | 64% | +2.0% |
| 2 | 0.5 | 25 | 201 | 84 | 58 | 69% | -0.1% |
| 2 | 0.5 | 25 | 220 | 85 | 58 | 68% | -0.6% |
| 2 | 0.5 | 100 | 201 | 65 | 26 | 40% | -0.3% |
| 2 | 0.5 | 100 | 220 | 65 | 37 | 57% | +0.7% |
| 2 | 0.5 | 400 | 201 | 89 | 48 | 54% | +0.4% |
| 2 | 0.5 | 400 | 220 | 86 | 59 | 69% | +0.6% |
| 2 | 2 | 25 | 201 | 28 | 10 | 36% | +2.5% |
| 2 | 2 | 25 | 220 | 28 | 14 | 50% | -0.2% |
| 2 | 2 | 100 | 201 | 30 | 11 | 37% | -1.0% |
| 2 | 2 | 100 | 220 | 30 | 18 | 60% | +0.1% |
| 2 | 2 | 400 | 201 | 66 | 23 | 35% | -0.5% |
| 2 | 2 | 400 | 220 | 42 | 32 | 76% | -1.1% |

| Statement | Here | Paper | Verdict |
|---|---|---|---|
| iterations_zero, T'=201 (min) | 28 | 17 to 116 | reproduced |
| iterations_zero, T'=201 (max) | 119 | 17 to 116 | reproduced |
| iterations_warm, T'=201 (min) | 10 | 11 to 57 | reproduced |
| iterations_warm, T'=201 (max) | 77 | 11 to 57 | partially reproduced |
| share, T'=201 (min) | 0.262 | 0.23 to 0.71 | reproduced |
| share, T'=201 (max) | 0.690 | 0.23 to 0.71 | reproduced |
| iterations_zero, T'=220 (min) | 28 | 23 to 132 | reproduced |
| iterations_zero, T'=220 (max) | 117 | 23 to 132 | reproduced |
| iterations_warm, T'=220 (min) | 14 | 13 to 94 | reproduced |
| iterations_warm, T'=220 (max) | 158 | 13 to 94 | not reproduced |
| share, T'=220 (min) | 0.470 | 0.5 to 0.86 | reproduced |
| share, T'=220 (max) | 1.350 | 0.5 to 0.86 | not reproduced |
| error of the rows (66) relative to the full matrix, minus 1 (min) | -0.033 | -0.04 to 0.02 | reproduced |
| error of the rows (66) relative to the full matrix, minus 1 (max) | 0.037 | -0.04 to 0.02 | not reproduced |

- The start G⁰ needs fewer iterations in 23 of the 24 runs. The exception is model 1 with s = 0.5,
  M = 100 and T' = 220 (158 against 117 iterations). Both starts reach the same objective.
- The experiment was repeated on ten panels per case, the panel above and nine more
  (`sensitivity_warm_start.csv`, variant `main`). The table shows the lowest and the highest result
  over the ten draws.

| Quantity over the twelve cases | Ten draws | Paper | Paper's value inside |
|---|---|---|---|
| Largest count from G⁰, T' = 201 | 65 to 114 | 57 | no |
| Largest count from G⁰, T' = 220 | 85 to 163 | 94 | yes |
| Largest share, T' = 220 | 74% to 135% | 86% | yes |
| Smallest share, T' = 220 | 29% to 47% | 50% | no |
| Largest error difference, T' = 220 | +2.3% to +5.0% | +2% | no |

- The random draw can therefore account for the largest count and the largest share at T' = 220. It
  does not account for the other three rows.
- Two alternatives were run on the same ten draws: restarting from the matrix before the increase of
  the objective, and the λ implied by Table 4. The largest count at T' = 201 stays between 65 and 114
  with both, so neither explains the difference. **Its cause was not identified.**

Figure: `exp5_iterations.png`.

## Deviations from the paper

None of the items below changes a parameter that the paper states. They are choices where the paper
gives no value, equivalent computations, and differences in the results.

**Details the paper does not specify**

- *Restart of the accelerated Algorithm 1.* The paper names the acceleration and a restart by the
  value of the objective. Here the momentum is reset when the objective increases, and the next
  iteration starts at the current matrix. Starting at the matrix before the increase gives similar
  iteration counts (variant `discard_increased_iterate` in `sensitivity_warm_start.csv`).
- *Counting iterations.* One pass through steps 3 to 5 is one iteration, including the last one.
- *Rank of K_m.* Eigenvalues of at most 10⁻¹⁰ times the largest one would be dropped. None is that
  small for these kernels and grids, so p equals the number of Nyström points.
- *Alternating least squares.* Γ is orthonormalized after each alternation and the factors are
  transformed accordingly. The products Γ F_t, and with them the fit and the stopping rule, do not
  change.
- *Random numbers.* The paper gives no seeds. The seed is in `src/config.py`.
- *λ implied by Table 4.* The paper does not print the chosen λ. The sensitivity runs use the printed
  ratio times the printed λ\*, both rounded.

**Equivalent computations**

- For the kernel k(1)k(2) the basis is the product of the bases for k(1) and k(2), because the 2025
  Nyström points form a product grid. It spans the same subspace as the full Gram matrix.
- Singular values are computed from the eigendecomposition of the smaller Gram matrix.

**Differences in the results**

| Difference | Cause |
|---|---|
| Three counts for Table 4, growth of the ratio in model 3, two average numbers of factors | Level of the chosen λ, which depends on the draw of the separate panel; they agree with the paper at the λ implied by Table 4 |
| Largest standard error above 2% in models 1 and 2 | Within the variation over sets of panels |
| δ_G above 0.017 in model 3, M = 25 | Within the variation over sets of periods |
| Largest count and largest share from G⁰ at T' = 220 | Within the variation over panels |
| Largest count from G⁰ at T' = 201; smallest share at T' = 220 below 50% in all ten draws; error of the rows (66) up to 3.7% above that of the full matrix | Not identified |

With six starts of IPCA, the paper reports one changed table entry, from 0.634 to 0.637 (Table 3,
K = 2, s = 2, M = 25). Here no entry changes (`exp1_ipca_starts.csv` to `exp3_ipca_starts.csv`), so
this statement is not reproduced. A better start is rare: on 400 further panels of this case, six
starts change the error of 5 panels, and the rounded median of 3 of the 20 sets of 20 panels
(`sensitivity_ipca_starts.csv`). Whether an entry changes therefore depends on the draw.

## Not reproduced

Tables 1 to 4 and the experiment of Appendix E were all run, and none of their results is missing. The
paper's theoretical results (Sections 2 to 6) and its discussion of the choice of the kernel
(Appendix D) are not covered, as they are not part of the simulation study.
