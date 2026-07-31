# Final Holdout Check

## Setup

- Data rows loaded: full training file
- Train dates: `0..455`
- Holdout dates: `456..480`
- Holdout fraction: `5.00%`
- Metric: mean absolute error

## Results

| model | features | mae | n_features | train_dates | holdout_dates | train_rows | holdout_rows | delta_vs_zero | improvement_vs_zero | relative_improvement_vs_zero | delta_vs_chosen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_all_m2_all_lags_noise | all_m2+lags_1_3_6+10_noise | 5.872884 | 57 | 0..455 | 456..480 | 4962892 | 275000 | -0.099689 | 0.099689 | 0.016691 | -0.001197 |
| lgbm_all_m2_all_lags | all_m2+lags_1_3_6 | 5.874081 | 47 | 0..455 | 456..480 | 4962892 | 275000 | -0.098492 | 0.098492 | 0.016491 | 0.000000 |
| lgbm_all_m2 | all_m2 | 5.891214 | 29 | 0..455 | 456..480 | 4962892 | 275000 | -0.081359 | 0.081359 | 0.013622 | 0.017133 |
| lgbm_raw | raw | 5.914074 | 14 | 0..455 | 456..480 | 4962892 | 275000 | -0.058499 | 0.058499 | 0.009795 | 0.039993 |
| zero | none | 5.972573 | 0 | 0..455 | 456..480 | 4962892 | 275000 | 0.000000 | 0.000000 | 0.000000 | 0.098492 |

## Interpretation Guide

- This holdout block was intentionally not used for Milestone 1-3 feature selection.
- The chosen model is `lgbm_all_m2_all_lags`.
- The random-noise model should not materially beat the chosen model; if it does, the result may be noisy or overfit.
- If the chosen model beats `lgbm_all_m2` and `lgbm_raw`, the lagged-feature result survives a cleaner local test.
