# Weekly projection backtest (ppr, scoring hash f45df7205b)

Walk-forward: test seasons [2021, 2022, 2023, 2024, 2025]; each model fitted on regular-season rows 2012..S-1 (S-1 held out for tuning / early stopping, then refit on all), predicting every regular-season week of S.
Total compute 14.6 min (per season: 2021: 2.4 min, 2022: 2.6 min, 2023: 3.0 min, 2024: 3.2 min, 2025: 3.1 min).

Compute budget: `fast=True` — tuning grid reduced to 2 LightGBM configurations (num_leaves 15/31, lr 0.04, objective l2), feature selection to the top-gain features per position, XGBoost on the selected features.

Metrics on played rows (`y_played == 1`): MAE / RMSE / Spearman of `mean_if_play`; `Sp(wk)` = mean weekly Spearman, `Sp(pool)` = pooled. `top12` / `top24` = share of the actual top-N scorers of the week (among players with model `p_play > 0.5`) that the candidate ranked top-N. Baselines: **last4** = mean fantasy points of the previous 4 played games; **ytd** = season-to-date mean (previous games of the season); **prev_season** = previous season fantasy points per played game; **xfp_l4** = ffopportunity expected fantasy points (PPR), previous 4 games; **market_prior** = season-start ADP -> FP/G isotonic curve fitted on the training seasons. Baseline NaNs are filled with the position mean of the training seasons (`native` = share of rows with a real value).

## QB — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 3366 | 5.813 | 7.292 | 0.347 | 0.580 | 0.590 | 0.553 | 0.849 | 1.00 |
| lgb_only | 3366 | 5.827 | 7.306 | 0.367 | 0.577 | 0.588 | 0.543 | 0.842 | 1.00 |
| xgb_only | 3366 | 5.806 | 7.294 | 0.348 | 0.582 | 0.590 | 0.561 | 0.844 | 1.00 |
| last4 | 3366 | 6.502 | 8.308 | 0.322 | 0.483 | 0.492 | 0.518 | 0.830 | 0.93 |
| ytd | 3366 | 6.623 | 8.477 | 0.329 | 0.465 | 0.459 | 0.523 | 0.826 | 0.68 |
| prev_season | 3366 | 7.171 | 8.970 | 0.695 | 0.368 | 0.376 | 0.485 | 0.800 | 0.76 |
| xfp_l4 | 3366 | 6.588 | 8.267 | 1.348 | 0.493 | 0.494 | 0.529 | 0.831 | 0.92 |
| market_prior | 3366 | 7.278 | 8.768 | 2.539 | 0.462 | 0.446 | 0.530 | 0.810 | 0.29 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 1.096 |
| pinball q25 | 2.116 |
| pinball q50 | 2.852 |
| pinball q75 | 2.426 |
| pinball q90 | 1.431 |
| coverage [q10,q90] | 0.754 |
| coverage [q25,q75] | 0.443 |
| mean width q90-q10 | 17.63 |
| MAE of `mean` on all rows (unconditional) | 3.310 |
| p_play AUC / logloss / Brier | 0.937 / 0.291 / 0.095 |
| played base rate | 0.493 |

## RB — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 9470 | 3.865 | 5.555 | 0.147 | 0.760 | 0.760 | 0.450 | 0.619 | 1.00 |
| lgb_only | 9470 | 3.876 | 5.570 | 0.159 | 0.759 | 0.757 | 0.450 | 0.617 | 1.00 |
| xgb_only | 9470 | 3.871 | 5.562 | 0.136 | 0.760 | 0.759 | 0.454 | 0.620 | 1.00 |
| last4 | 9470 | 4.130 | 6.101 | 0.134 | 0.708 | 0.705 | 0.406 | 0.587 | 0.97 |
| ytd | 9470 | 4.146 | 6.110 | -0.113 | 0.714 | 0.686 | 0.392 | 0.581 | 0.89 |
| prev_season | 9470 | 4.816 | 6.600 | 0.547 | 0.576 | 0.577 | 0.413 | 0.537 | 0.78 |
| xfp_l4 | 9470 | 4.579 | 6.137 | 0.971 | 0.655 | 0.650 | 0.404 | 0.584 | 0.94 |
| market_prior | 9470 | 5.623 | 6.731 | 2.014 | 0.635 | 0.581 | 0.430 | 0.577 | 0.41 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 0.557 |
| pinball q25 | 1.190 |
| pinball q50 | 1.793 |
| pinball q75 | 1.738 |
| pinball q90 | 1.139 |
| coverage [q10,q90] | 0.798 |
| coverage [q25,q75] | 0.472 |
| mean width q90-q10 | 11.15 |
| MAE of `mean` on all rows (unconditional) | 3.356 |
| p_play AUC / logloss / Brier | 0.991 / 0.056 / 0.014 |
| played base rate | 0.867 |

## WR — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 14044 | 4.125 | 5.763 | 0.230 | 0.704 | 0.705 | 0.356 | 0.476 | 1.00 |
| lgb_only | 14044 | 4.124 | 5.765 | 0.219 | 0.703 | 0.704 | 0.346 | 0.481 | 1.00 |
| xgb_only | 14044 | 4.135 | 5.772 | 0.237 | 0.703 | 0.704 | 0.352 | 0.475 | 1.00 |
| last4 | 14044 | 4.370 | 6.270 | 0.183 | 0.644 | 0.644 | 0.304 | 0.450 | 0.97 |
| ytd | 14044 | 4.425 | 6.329 | 0.133 | 0.643 | 0.619 | 0.305 | 0.444 | 0.90 |
| prev_season | 14044 | 5.082 | 6.660 | 0.926 | 0.513 | 0.512 | 0.322 | 0.438 | 0.78 |
| xfp_l4 | 14044 | 4.860 | 6.313 | 1.130 | 0.590 | 0.591 | 0.315 | 0.452 | 0.93 |
| market_prior | 14044 | 5.861 | 6.907 | 2.467 | 0.543 | 0.487 | 0.331 | 0.450 | 0.35 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 0.584 |
| pinball q25 | 1.257 |
| pinball q50 | 1.920 |
| pinball q75 | 1.843 |
| pinball q90 | 1.190 |
| coverage [q10,q90] | 0.804 |
| coverage [q25,q75] | 0.485 |
| mean width q90-q10 | 12.08 |
| MAE of `mean` on all rows (unconditional) | 3.610 |
| p_play AUC / logloss / Brier | 0.987 / 0.053 / 0.011 |
| played base rate | 0.876 |

## TE — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 8417 | 2.877 | 4.287 | 0.060 | 0.683 | 0.681 | 0.504 | 0.642 | 1.00 |
| lgb_only | 8417 | 2.893 | 4.306 | 0.088 | 0.680 | 0.678 | 0.498 | 0.635 | 1.00 |
| xgb_only | 8417 | 2.869 | 4.278 | 0.059 | 0.682 | 0.680 | 0.497 | 0.643 | 1.00 |
| last4 | 8417 | 3.043 | 4.676 | 0.059 | 0.622 | 0.620 | 0.444 | 0.604 | 0.97 |
| ytd | 8417 | 3.023 | 4.631 | -0.163 | 0.623 | 0.595 | 0.444 | 0.601 | 0.89 |
| prev_season | 8417 | 3.446 | 4.859 | 0.357 | 0.502 | 0.498 | 0.431 | 0.555 | 0.81 |
| xfp_l4 | 8417 | 3.623 | 4.754 | 1.110 | 0.547 | 0.546 | 0.450 | 0.613 | 0.92 |
| market_prior | 8417 | 4.114 | 5.071 | 1.376 | 0.463 | 0.312 | 0.456 | 0.500 | 0.16 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 0.377 |
| pinball q25 | 0.843 |
| pinball q50 | 1.324 |
| pinball q75 | 1.302 |
| pinball q90 | 0.882 |
| coverage [q10,q90] | 0.807 |
| coverage [q25,q75] | 0.514 |
| mean width q90-q10 | 7.87 |
| MAE of `mean` on all rows (unconditional) | 2.550 |
| p_play AUC / logloss / Brier | 0.994 / 0.038 / 0.009 |
| played base rate | 0.886 |

## K — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 2716 | 3.687 | 4.633 | -0.227 | 0.149 | 0.149 | 0.464 | 0.820 | 1.00 |
| lgb_only | 2716 | 3.695 | 4.638 | -0.206 | 0.149 | 0.147 | 0.455 | 0.819 | 1.00 |
| xgb_only | 2716 | 3.686 | 4.634 | -0.257 | 0.148 | 0.149 | 0.454 | 0.821 | 1.00 |
| last4 | 2716 | 4.070 | 5.132 | 0.019 | 0.070 | 0.065 | 0.442 | 0.810 | 0.99 |
| ytd | 2716 | 4.039 | 5.102 | 0.174 | 0.067 | 0.058 | 0.428 | 0.806 | 0.92 |
| prev_season | 2716 | 3.845 | 4.832 | -0.013 | 0.025 | 0.034 | 0.421 | 0.800 | 0.85 |
| xfp_l4 | 2716 | 4.426 | 5.627 | -1.587 | -0.017 | 0.014 | 0.405 | 0.790 | 0.21 |
| market_prior | 2716 | 3.749 | 4.669 | 0.055 | 0.075 | 0.077 | 0.431 | 0.809 | 0.36 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 0.720 |
| pinball q25 | 1.374 |
| pinball q50 | 1.851 |
| pinball q75 | 1.552 |
| pinball q90 | 0.903 |
| coverage [q10,q90] | 0.762 |
| coverage [q25,q75] | 0.473 |
| mean width q90-q10 | 11.02 |
| MAE of `mean` on all rows (unconditional) | 3.590 |
| p_play AUC / logloss / Brier | 0.987 / 0.017 / 0.003 |
| played base rate | 0.968 |

## DST — pooled over test seasons

| candidate | n | MAE | RMSE | bias | Sp(wk) | Sp(pool) | top12 | top24 | native |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model | 2718 | 4.675 | 5.936 | 0.205 | 0.249 | 0.257 | 0.509 | 0.828 | 1.00 |
| lgb_only | 2718 | 4.669 | 5.936 | 0.190 | 0.254 | 0.260 | 0.504 | 0.834 | 1.00 |
| xgb_only | 2718 | 4.676 | 5.929 | 0.211 | 0.251 | 0.259 | 0.504 | 0.827 | 1.00 |
| last4 | 2718 | 5.236 | 6.699 | -0.019 | 0.092 | 0.096 | 0.431 | 0.809 | 1.00 |
| ytd | 2718 | 5.151 | 6.633 | 0.034 | 0.073 | 0.074 | 0.421 | 0.808 | 0.94 |
| prev_season | 2718 | 4.922 | 6.252 | -0.028 | 0.078 | 0.089 | 0.432 | 0.809 | 1.00 |
| xfp_l4 | 2718 | 4.883 | 6.164 | 0.562 | - | 0.011 | 0.409 | 0.804 | 0.00 |
| market_prior | 2718 | 4.940 | 6.191 | 0.814 | 0.048 | 0.036 | 0.424 | 0.803 | 0.41 |

| quantile metrics (model) | value |
|---|---:|
| pinball q10 | 0.847 |
| pinball q25 | 1.653 |
| pinball q50 | 2.299 |
| pinball q75 | 2.040 |
| pinball q90 | 1.223 |
| coverage [q10,q90] | 0.778 |
| coverage [q25,q75] | 0.469 |
| mean width q90-q10 | 14.20 |
| MAE of `mean` on all rows (unconditional) | 4.675 |
| p_play AUC / logloss / Brier | - / 0.000 / 0.000 |
| played base rate | 1.000 |

## By test season (model MAE / Sp(wk) / top12 on played rows; best baseline MAE in brackets)

| season | QB | RB | WR | TE | K | DST |
|---|---|---|---|---|---|---|
| 2021 | 5.87 / 0.58 / 0.56 [6.55] | 4.09 / 0.73 / 0.45 [4.37] | 4.27 / 0.70 / 0.34 [4.48] | 2.91 / 0.70 / 0.51 [3.08] | 3.58 / 0.20 / 0.47 [3.73] | 4.76 / 0.25 / 0.50 [4.92] |
| 2022 | 5.47 / 0.60 / 0.58 [6.12] | 3.87 / 0.74 / 0.44 [4.19] | 4.20 / 0.70 / 0.35 [4.55] | 2.94 / 0.64 / 0.51 [3.10] | 3.55 / 0.13 / 0.45 [3.57] | 4.41 / 0.18 / 0.50 [4.53] |
| 2023 | 5.81 / 0.57 / 0.56 [6.22] | 3.73 / 0.77 / 0.44 [3.90] | 4.11 / 0.71 / 0.40 [4.30] | 2.77 / 0.69 / 0.53 [2.93] | 3.63 / 0.13 / 0.49 [3.68] | 4.93 / 0.20 / 0.48 [5.02] |
| 2024 | 5.88 / 0.60 / 0.53 [6.48] | 3.79 / 0.77 / 0.46 [4.02] | 4.13 / 0.71 / 0.33 [4.33] | 2.87 / 0.69 / 0.48 [2.92] | 3.87 / 0.13 / 0.48 [3.89] | 4.62 / 0.28 / 0.53 [4.88] |
| 2025 | 6.03 / 0.55 / 0.54 [6.95] | 3.82 / 0.78 / 0.46 [4.05] | 3.92 / 0.69 / 0.35 [4.15] | 2.90 / 0.70 / 0.49 [3.06] | 3.80 / 0.15 / 0.43 [3.87] | 4.66 / 0.33 / 0.54 [4.94] |

## Tuning summary (holdout = S-1 inside each fit)

| test season | position | features | rounds | blend_w(lgb) | holdout MAE | holdout Sp | clf AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| 2021 | QB | 300 | 88 | 0.60 | 5.974 | 0.637 | 0.933 |
| 2021 | RB | 350 | 98 | 0.40 | 3.972 | 0.747 | 0.984 |
| 2021 | WR | 350 | 140 | 0.50 | 4.436 | 0.692 | 0.990 |
| 2021 | TE | 300 | 125 | 0.00 | 3.096 | 0.679 | 0.991 |
| 2021 | K | 120 | 52 | 0.30 | 3.527 | 0.215 | 0.953 |
| 2021 | DST | 150 | 37 | 0.80 | 4.743 | 0.262 | - |
| 2022 | QB | 300 | 89 | 0.60 | 5.847 | 0.612 | 0.942 |
| 2022 | RB | 350 | 86 | 0.40 | 4.127 | 0.733 | 0.992 |
| 2022 | WR | 350 | 147 | 0.70 | 4.263 | 0.702 | 0.991 |
| 2022 | TE | 300 | 81 | 1.00 | 2.939 | 0.692 | 0.996 |
| 2022 | K | 120 | 47 | 0.60 | 3.573 | 0.200 | 0.929 |
| 2022 | DST | 150 | 50 | 0.70 | 4.726 | 0.278 | - |
| 2023 | QB | 300 | 78 | 0.30 | 5.431 | 0.614 | 0.942 |
| 2023 | RB | 350 | 296 | 0.50 | 3.838 | 0.746 | 0.995 |
| 2023 | WR | 350 | 110 | 0.40 | 4.216 | 0.702 | 0.992 |
| 2023 | TE | 300 | 102 | 0.70 | 2.925 | 0.636 | 0.989 |
| 2023 | K | 120 | 122 | 0.60 | 3.523 | 0.143 | 0.997 |
| 2023 | DST | 150 | 24 | 0.20 | 4.403 | 0.209 | - |
| 2024 | QB | 300 | 81 | 0.80 | 5.794 | 0.578 | 0.936 |
| 2024 | RB | 350 | 120 | 0.60 | 3.709 | 0.774 | 0.991 |
| 2024 | WR | 350 | 118 | 0.60 | 4.107 | 0.706 | 0.991 |
| 2024 | TE | 300 | 116 | 0.20 | 2.763 | 0.687 | 0.991 |
| 2024 | K | 120 | 49 | 0.90 | 3.623 | 0.132 | 0.978 |
| 2024 | DST | 150 | 51 | 0.20 | 4.903 | 0.223 | - |
| 2025 | QB | 300 | 95 | 0.50 | 5.814 | 0.602 | 0.927 |
| 2025 | RB | 350 | 184 | 0.90 | 3.781 | 0.771 | 0.993 |
| 2025 | WR | 350 | 117 | 1.00 | 4.143 | 0.713 | 0.985 |
| 2025 | TE | 300 | 84 | 0.50 | 2.874 | 0.687 | 0.996 |
| 2025 | K | 120 | 58 | 0.10 | 3.848 | 0.150 | 0.999 |
| 2025 | DST | 150 | 74 | 0.60 | 4.618 | 0.302 | - |
