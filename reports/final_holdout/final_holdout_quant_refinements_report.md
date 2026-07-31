# Final Holdout: Quant Refinements

## Setup

- Data rows loaded: full training file
- Train dates: `0..455`
- Holdout dates: `456..480`
- Holdout fraction: `5.00%`
- Metric: mean absolute error
- Baseline: `lgbm_m2_lags`

## Results

| model | features | mae | n_features | zero_sum | train_dates | holdout_dates | train_rows | holdout_rows | delta_vs_m2_lags | improvement_vs_m2_lags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| lgbm_m2_lags_quant_zero_sum | all_m2+lags+regime+cross_section+zero_sum_postprocess | 5.867629 | 71 | True | 0..455 | 456..480 | 4962892 | 275000 | -0.006452 | 0.006452 |
| lgbm_m2_lags_quant | all_m2+lags+regime+cross_section | 5.869488 | 71 | False | 0..455 | 456..480 | 4962892 | 275000 | -0.004594 | 0.004594 |
| lgbm_m2_lags_zero_sum | all_m2+lags+zero_sum_postprocess | 5.871994 | 47 | True | 0..455 | 456..480 | 4962892 | 275000 | -0.002087 | 0.002087 |
| lgbm_m2_lags | all_m2+lags | 5.874081 | 47 | False | 0..455 | 456..480 | 4962892 | 275000 | 0.000000 | 0.000000 |

## Interpretation

- Negative `delta_vs_m2_lags` means the quant refinement improved over the selected Milestone 3 model.
- This is the cleaner gate for whether to update the Kaggle notebook, because these holdout dates were not used in the Milestone 4 recent-date ablation.
