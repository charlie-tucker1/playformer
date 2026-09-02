# Season projection backtest (ppr, scoring hash f45df7205b)

Walk-forward: test seasons [2019, 2020, 2021, 2022, 2023, 2024, 2025]; each SeasonProjector fitted on season-matrix rows 2006..S-1 (S-1 held out for early stopping / tuning, then refit). Total compute 4.2 min.

`model` = fppg x games from the LightGBM models; `adp` = isotonic ADP -> points curve fitted on the training seasons (FFC ADP, 2015+); `blend` = w_model x model + w_market x adp on rows with an ADP.
Fitted blend weights (non-negative least squares on the pooled out-of-fold ADP rows): **w_model = 0.295, w_market = 0.705** (weights fitted on the pooled out-of-fold ADP rows (model vs ADP-implied total); blend metrics are therefore in-sample for the 2 weights).

## QB — pooled (776 rows, 174 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 776 | 43.1 | 66.6 | 0.686 | -5.2 |
| FP/G, rows with >= 1 game | model | 566 | 4.1 | 5.1 | 0.698 | 0.6 |
| games played, all rows | model | 776 | 3.1 | 3.9 | 0.657 | -0.1 |
| season total, ADP rows | model | 174 | 80.8 | 100.2 | 0.207 | -19.6 |
| season total, ADP rows | adp | 174 | 71.7 | 91.0 | 0.336 | 4.2 |
| season total, ADP rows | blend | 174 | 73.4 | 91.4 | 0.328 | -2.8 |
| FP/G, ADP rows with >= 1 game | model | 173 | 3.1 | 4.3 | 0.360 | 0.1 |
| FP/G, ADP rows with >= 1 game | adp | 173 | 3.0 | 3.9 | 0.428 | 0.3 |
| season total, top-150 ADP | model | 144 | 79.0 | 97.9 | 0.185 | -19.8 |
| season total, top-150 ADP | adp | 144 | 70.1 | 89.6 | 0.311 | 7.1 |
| season total, top-150 ADP | blend | 144 | 71.6 | 89.7 | 0.299 | -0.8 |

## RB — pooled (1531 rows, 426 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 1531 | 31.8 | 48.3 | 0.717 | -2.2 |
| FP/G, rows with >= 1 game | model | 1204 | 2.4 | 3.2 | 0.777 | 0.4 |
| games played, all rows | model | 1531 | 4.5 | 5.4 | 0.567 | -0.3 |
| season total, ADP rows | model | 426 | 59.7 | 75.2 | 0.545 | -12.4 |
| season total, ADP rows | adp | 426 | 59.1 | 73.7 | 0.556 | -8.6 |
| season total, ADP rows | blend | 426 | 58.7 | 73.5 | 0.563 | -9.7 |
| FP/G, ADP rows with >= 1 game | model | 421 | 3.1 | 3.9 | 0.672 | 0.1 |
| FP/G, ADP rows with >= 1 game | adp | 421 | 3.1 | 3.8 | 0.689 | -0.0 |
| season total, top-150 ADP | model | 373 | 60.6 | 76.4 | 0.547 | -12.0 |
| season total, top-150 ADP | adp | 373 | 60.0 | 74.9 | 0.557 | -8.6 |
| season total, top-150 ADP | blend | 373 | 59.7 | 74.7 | 0.565 | -9.6 |

## WR — pooled (2252 rows, 490 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 2252 | 30.6 | 45.7 | 0.737 | -1.6 |
| FP/G, rows with >= 1 game | model | 1763 | 2.3 | 3.0 | 0.754 | 0.4 |
| games played, all rows | model | 2252 | 4.3 | 5.2 | 0.611 | -0.1 |
| season total, ADP rows | model | 490 | 56.3 | 70.7 | 0.518 | -3.8 |
| season total, ADP rows | adp | 490 | 56.9 | 70.8 | 0.515 | -3.8 |
| season total, ADP rows | blend | 490 | 56.0 | 69.7 | 0.534 | -3.8 |
| FP/G, ADP rows with >= 1 game | model | 486 | 2.8 | 3.6 | 0.640 | 0.2 |
| FP/G, ADP rows with >= 1 game | adp | 486 | 2.9 | 3.6 | 0.624 | 0.1 |
| season total, top-150 ADP | model | 420 | 58.2 | 72.5 | 0.458 | -3.8 |
| season total, top-150 ADP | adp | 420 | 58.4 | 72.4 | 0.454 | -4.5 |
| season total, top-150 ADP | blend | 420 | 57.7 | 71.4 | 0.477 | -4.3 |

## TE — pooled (1242 rows, 141 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 1242 | 22.9 | 34.7 | 0.719 | -1.5 |
| FP/G, rows with >= 1 game | model | 994 | 1.7 | 2.3 | 0.739 | 0.2 |
| games played, all rows | model | 1242 | 4.5 | 5.4 | 0.582 | -0.1 |
| season total, ADP rows | model | 141 | 50.5 | 63.5 | 0.281 | -12.9 |
| season total, ADP rows | adp | 141 | 44.5 | 58.1 | 0.323 | -2.8 |
| season total, ADP rows | blend | 141 | 45.1 | 57.8 | 0.368 | -5.8 |
| FP/G, ADP rows with >= 1 game | model | 139 | 2.6 | 3.2 | 0.445 | -0.0 |
| FP/G, ADP rows with >= 1 game | adp | 139 | 2.5 | 3.1 | 0.470 | 0.1 |
| season total, top-150 ADP | model | 110 | 49.6 | 61.0 | 0.287 | -15.1 |
| season total, top-150 ADP | adp | 110 | 43.1 | 56.8 | 0.231 | -4.4 |
| season total, top-150 ADP | blend | 110 | 43.8 | 56.1 | 0.318 | -7.5 |

## K — pooled (372 rows, 96 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 372 | 40.4 | 49.1 | 0.541 | -1.1 |
| FP/G, rows with >= 1 game | model | 303 | 1.6 | 2.2 | 0.261 | 0.0 |
| games played, all rows | model | 372 | 4.8 | 5.9 | 0.531 | 0.4 |
| season total, ADP rows | model | 96 | 32.3 | 39.8 | 0.390 | -8.8 |
| season total, ADP rows | adp | 96 | 30.1 | 41.7 | 0.345 | 5.5 |
| season total, ADP rows | blend | 96 | 29.5 | 39.6 | 0.408 | 1.3 |
| FP/G, ADP rows with >= 1 game | model | 92 | 1.1 | 1.4 | 0.217 | -0.2 |
| FP/G, ADP rows with >= 1 game | adp | 92 | 1.1 | 1.4 | 0.263 | 0.2 |
| season total, top-150 ADP | model | 32 | 30.8 | 38.7 | 0.150 | -12.9 |
| season total, top-150 ADP | adp | 32 | 24.5 | 37.1 | -0.010 | 10.5 |
| season total, top-150 ADP | blend | 32 | 24.1 | 35.5 | 0.160 | 3.6 |

## DST — pooled (224 rows, 97 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 224 | 26.2 | 32.4 | 0.279 | 2.2 |
| FP/G, rows with >= 1 game | model | 224 | 1.6 | 1.9 | 0.277 | 0.2 |
| games played, all rows | model | 224 | 0.2 | 0.4 | 0.646 | -0.2 |
| season total, ADP rows | model | 97 | 26.9 | 32.7 | 0.126 | 3.7 |
| season total, ADP rows | adp | 97 | 28.0 | 34.3 | -0.211 | 7.6 |
| season total, ADP rows | blend | 97 | 27.5 | 33.5 | -0.004 | 6.5 |
| FP/G, ADP rows with >= 1 game | model | 97 | 1.6 | 2.0 | 0.161 | 0.3 |
| FP/G, ADP rows with >= 1 game | adp | 97 | 1.7 | 2.2 | -0.013 | 0.7 |
| season total, top-150 ADP | model | 54 | 27.2 | 31.8 | 0.148 | 6.1 |
| season total, top-150 ADP | adp | 54 | 28.7 | 34.1 | -0.350 | 11.1 |
| season total, top-150 ADP | blend | 54 | 28.1 | 33.1 | -0.102 | 9.6 |

## ALL — pooled (6397 rows, 1424 with ADP)

| target / rows | candidate | n | MAE | RMSE | Spearman | bias |
|---|---|---:|---:|---:|---:|---:|
| season total, all rows | model | 6397 | 31.3 | 47.4 | 0.741 | -2.0 |
| FP/G, rows with >= 1 game | model | 5054 | 2.4 | 3.2 | 0.775 | 0.4 |
| games played, all rows | model | 6397 | 4.1 | 5.1 | 0.646 | -0.1 |
| season total, ADP rows | model | 1424 | 56.1 | 72.2 | 0.554 | -9.0 |
| season total, ADP rows | adp | 1424 | 54.4 | 69.9 | 0.569 | -2.8 |
| season total, ADP rows | blend | 1424 | 54.1 | 69.5 | 0.581 | -4.6 |
| FP/G, ADP rows with >= 1 game | model | 1408 | 2.7 | 3.5 | 0.712 | 0.1 |
| FP/G, ADP rows with >= 1 game | adp | 1408 | 2.7 | 3.5 | 0.719 | 0.1 |
| season total, top-150 ADP | model | 1133 | 58.6 | 74.4 | 0.542 | -9.4 |
| season total, top-150 ADP | adp | 1133 | 56.5 | 72.2 | 0.550 | -3.2 |
| season total, top-150 ADP | blend | 1133 | 56.4 | 71.7 | 0.567 | -5.0 |

## By test season — Spearman of the season total on ADP rows (model / adp / blend)

| season | QB | RB | WR | TE | K | DST | ALL |
|---|---|---|---|---|---|---|---|
| 2019 | -0.35 / 0.35 / 0.10 | 0.49 / 0.65 / 0.63 | 0.51 / 0.47 / 0.51 | 0.33 / 0.45 / 0.43 | 0.59 / 0.42 / 0.55 | 0.30 / -0.13 / 0.23 | 0.55 / 0.61 / 0.62 |
| 2020 | 0.17 / 0.49 / 0.45 | 0.56 / 0.58 / 0.58 | 0.42 / 0.46 / 0.45 | 0.24 / 0.38 / 0.33 | 0.31 / 0.46 / 0.43 | 0.40 / -0.25 / 0.29 | 0.58 / 0.59 / 0.61 |
| 2021 | 0.43 / 0.64 / 0.64 | 0.67 / 0.60 / 0.64 | 0.34 / 0.43 / 0.42 | 0.22 / 0.32 / 0.35 | -0.11 / 0.18 / 0.08 | 0.16 / -0.08 / 0.14 | 0.53 / 0.55 / 0.56 |
| 2022 | 0.17 / 0.47 / 0.51 | 0.49 / 0.54 / 0.51 | 0.74 / 0.58 / 0.64 | 0.40 / 0.38 / 0.40 | -0.50 / 0.95 / 1.00 | -0.49 / - / -0.49 | 0.64 / 0.58 / 0.61 |
| 2023 | 0.23 / 0.30 / 0.26 | 0.42 / 0.41 / 0.42 | 0.66 / 0.70 / 0.70 | 0.23 / 0.14 / 0.19 | 0.18 / 0.21 / 0.23 | 0.08 / 0.48 / 0.13 | 0.51 / 0.51 / 0.53 |
| 2024 | 0.26 / 0.31 / 0.28 | 0.57 / 0.56 / 0.56 | 0.40 / 0.48 / 0.46 | 0.18 / 0.49 / 0.38 | 0.40 / 0.29 / 0.27 | 0.29 / 0.26 / 0.39 | 0.52 / 0.57 / 0.56 |
| 2025 | 0.14 / 0.08 / 0.13 | 0.61 / 0.66 / 0.64 | 0.53 / 0.54 / 0.53 | 0.18 / 0.44 / 0.35 | 0.56 / 0.20 / 0.41 | 0.15 / -0.35 / -0.24 | 0.57 / 0.58 / 0.59 |
