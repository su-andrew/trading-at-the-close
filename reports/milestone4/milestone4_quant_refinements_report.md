# Milestone 4: Quant Refinements

## Setup

- Data rows loaded: rows with `date_id >= 360`
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Baseline: `lgbm_m2_lags`, the selected Milestone 3 model

## Tested Ideas

- `zero_sum_postprocess`: subtract the cross-sectional mean prediction for each `date_id, seconds_in_bucket`.
- `regime`: encode auction information regimes around near/far-price availability and the final minute.
- `cross_section`: compare each stock's state to the market cross-section at the same second.

These use only contemporaneously observable features, not target leakage.

## Summary

| model | features | mean_mae | mean_delta_vs_m2_lags | folds_better_than_m2_lags | folds | n_features |
| --- | --- | --- | --- | --- | --- | --- |
| lgbm_m2_lags_quant_zero_sum | all_m2+lags+regime+cross_section+zero_sum_postprocess | 5.730116 | -0.004308 | 2 | 3 | 71 |
| lgbm_m2_lags_quant | all_m2+lags+regime+cross_section | 5.731966 | -0.002458 | 2 | 3 | 71 |
| lgbm_m2_lags_cross_section | all_m2+lags+cross_section | 5.732386 | -0.002038 | 2 | 3 | 65 |
| lgbm_m2_lags_zero_sum | all_m2+lags+zero_sum_postprocess | 5.732664 | -0.001760 | 3 | 3 | 47 |
| lgbm_m2_lags_regime | all_m2+lags+regime | 5.732707 | -0.001717 | 3 | 3 | 53 |
| lgbm_m2_lags | all_m2+lags | 5.734424 | 0.000000 | 0 | 3 | 47 |

Negative `mean_delta_vs_m2_lags` is better than the Milestone 3 baseline.

## Fold MAE

| fold | lgbm_m2_lags | lgbm_m2_lags_cross_section | lgbm_m2_lags_quant | lgbm_m2_lags_quant_zero_sum | lgbm_m2_lags_regime | lgbm_m2_lags_zero_sum |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 5.415814 | 5.417422 | 5.415726 | 5.413450 | 5.413617 | 5.412526 |
| 2 | 5.819083 | 5.818258 | 5.823186 | 5.822272 | 5.817674 | 5.818404 |
| 3 | 5.968375 | 5.961480 | 5.956987 | 5.954626 | 5.966829 | 5.967061 |

## Decision Notes

- Prefer additions that improve mean MAE and at least 2 of 3 folds.
- Treat tiny deltas as inconclusive unless they survive the final holdout.
- The example test CSV should remain a plumbing check only; these results come from labeled training-date validation.
