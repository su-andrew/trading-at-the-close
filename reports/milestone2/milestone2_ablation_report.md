# Milestone 2: Feature Ablations

## Setup

- Data rows loaded: full training file
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM only
- Baseline: `lgbm_raw`

## Summary

| model | features | mean_mae | std_mae | mean_delta_vs_lgbm_raw | folds_improved | folds | n_features |
| --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_all_m2 | raw+all_milestone2 | 6.132054 | 0.247345 | -0.030724 | 3 | 3 | 29 |
| lgbm_relative_prices | raw+relative_prices | 6.143702 | 0.250271 | -0.019076 | 3 | 3 | 22 |
| lgbm_book_liquidity | raw+book_liquidity | 6.146023 | 0.249653 | -0.016754 | 3 | 3 | 19 |
| lgbm_auction_imbalance | raw+auction_imbalance | 6.159715 | 0.247701 | -0.003063 | 3 | 3 | 16 |
| lgbm_raw | raw | 6.162778 | 0.248307 | 0.000000 | 0 | 3 | 14 |

Positive `mean_delta_vs_lgbm_raw` is worse than raw LightGBM. Negative is better.

## Fold MAE

| fold | lgbm_all_m2 | lgbm_auction_imbalance | lgbm_book_liquidity | lgbm_raw | lgbm_relative_prices |
| --- | --- | --- | --- | --- | --- |
| 1 | 5.982060 | 6.007912 | 5.993898 | 6.010312 | 5.989937 |
| 2 | 6.417541 | 6.445552 | 6.434147 | 6.449301 | 6.432488 |
| 3 | 5.996562 | 6.025681 | 6.010025 | 6.028721 | 6.008682 |

## Decision Notes

- Keep a feature group only if it improves mean MAE and improves at least 2 of 3 folds.
- Treat very small deltas as noise unless the direction is stable and economically interpretable.
- These ablations test incremental value over raw columns, not univariate correlation with target.
