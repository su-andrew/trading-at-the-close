# Milestone 2: Robustness Check

## Setup

- Data rows loaded: full training file
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM with all accepted Milestone 2 feature groups
- Check: remove `date_id`, `stock_id`, or both

## Summary

| model | features | mean_mae | std_mae | mean_delta_vs_all_m2 | folds_better_than_all_m2 | folds | n_features |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_all_m2 | all_m2 | 6.132054 | 0.247345 | 0.000000 | 0 | 3 | 29 |
| lgbm_all_m2_no_stock_id | all_m2_without_stock_id | 6.133312 | 0.247052 | 0.001258 | 1 | 3 | 28 |
| lgbm_all_m2_no_stock_or_date | all_m2_without_stock_id_date_id | 6.133461 | 0.249277 | 0.001407 | 1 | 3 | 27 |
| lgbm_all_m2_no_date_id | all_m2_without_date_id | 6.135680 | 0.252533 | 0.003626 | 0 | 3 | 28 |

Positive `mean_delta_vs_all_m2` is worse than the full all-M2 model. Negative is better.

## Fold MAE

| fold | lgbm_all_m2 | lgbm_all_m2_no_date_id | lgbm_all_m2_no_stock_id | lgbm_all_m2_no_stock_or_date |
| --- | --- | --- | --- | --- |
| 1 | 5.982060 | 5.982156 | 5.980800 | 5.983241 |
| 2 | 6.417541 | 6.427141 | 6.418349 | 6.421208 |
| 3 | 5.996562 | 5.997744 | 6.000788 | 5.995933 |

## Interpretation Guide

- If removing `date_id` helps, the model may have been using date identity in a way that does not generalize across validation windows.
- If removing `stock_id` hurts, stock identity contains stable cross-sectional information.
- If removing both barely changes performance, the engineered market-state features are carrying most of the signal.
