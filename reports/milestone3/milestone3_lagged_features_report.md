# Milestone 3: Lagged Observable Features

## Setup

- Data rows loaded: full training file
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM
- Baseline: `lgbm_all_m2`
- Lag groups: 10 seconds (`lag_1`), 30 seconds (`lag_3`), 60 seconds (`lag_6`)

Lagged features are computed within `stock_id` and `date_id` only, sorted by `seconds_in_bucket`, so lags do not cross day boundaries and use only prior observable auction state.

## Summary

| model | features | mean_mae | std_mae | mean_delta_vs_all_m2 | mean_improvement_vs_all_m2 | folds_better_than_all_m2 | folds | n_features |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_all_m2_all_lags | all_m2+lags_1_3_6 | 6.120831 | 0.249674 | -0.011793 | 0.011793 | 3 | 3 | 47 |
| lgbm_all_m2_lag_1 | all_m2+lag_1 | 6.121925 | 0.249392 | -0.010700 | 0.010700 | 3 | 3 | 35 |
| lgbm_all_m2_lag_3 | all_m2+lag_3 | 6.122953 | 0.246991 | -0.009672 | 0.009672 | 3 | 3 | 35 |
| lgbm_all_m2_lag_6 | all_m2+lag_6 | 6.125270 | 0.245917 | -0.007355 | 0.007355 | 3 | 3 | 35 |
| lgbm_all_m2 | all_m2 | 6.132625 | 0.247393 | 0.000000 | 0.000000 | 0 | 3 | 29 |

Positive `mean_delta_vs_all_m2` is worse than the all-M2 baseline. Negative is better.

## Fold MAE

| fold | lgbm_all_m2 | lgbm_all_m2_all_lags | lgbm_all_m2_lag_1 | lgbm_all_m2_lag_3 | lgbm_all_m2_lag_6 |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.982314 | 5.973115 | 5.973010 | 5.974912 | 5.978325 |
| 2 | 6.418157 | 6.409101 | 6.409842 | 6.408084 | 6.409172 |
| 3 | 5.997403 | 5.980279 | 5.982923 | 5.985862 | 5.988312 |

## Decision Notes

- Keep lagged features only if they improve mean MAE and at least 2 of 3 folds.
- Lagged target values are intentionally excluded.
- These features should be reproducible in the live `iter_test()` loop by accumulating previous test batches.
