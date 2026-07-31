# Experiment Index

The scripts and report folders were created incrementally, so some filenames still use `milestone`. This index maps those files to the natural project sections.

## Data Understanding

| Artifact | Purpose |
| --- | --- |
| `notebooks/01_eda.ipynb` | Explore target behavior, missingness, spread, depth, and feature correlations |
| `figures/target_by_seconds_in_bucket.png` | Target mean and standard deviation by auction time |
| `scripts/plot_target_by_seconds.py` | Reproducible target-time plot |

## Baselines And Validation

Question: how much signal exists before feature engineering?

| Artifact | Purpose |
| --- | --- |
| `notebooks/03_model_validation.ipynb` | Interactive validation notebook |
| `scripts/run_milestone1_validation.py` | Expanding-window zero, Ridge, and raw LightGBM validation |
| `reports/milestone1/milestone1_report.md` | Baseline report |
| `reports/milestone1/milestone1_summary.csv` | Baseline summary table |

Headline result:

| Model | Mean MAE |
| --- | ---: |
| Zero | `6.223835` |
| Ridge | `6.176117` |
| Raw LightGBM | `6.162778` |

## Auction And Book Features

Question: do economically motivated auction and order-book features add signal beyond raw columns?

| Artifact | Purpose |
| --- | --- |
| `scripts/summarize_milestone2_intuition.py` | Compact relationship summaries for feature intuition |
| `scripts/run_milestone2_ablations.py` | Feature group ablations |
| `scripts/run_milestone2_robustness.py` | Identifier robustness check |
| `reports/milestone2/milestone2_ablation_report.md` | Auction/book feature report |
| `reports/milestone2/milestone2_robustness_report.md` | Identifier robustness report |

Headline result:

| Model | Mean MAE |
| --- | ---: |
| Raw LightGBM | `6.162778` |
| Auction imbalance features | `6.159715` |
| Book/liquidity features | `6.146023` |
| Relative price features | `6.143702` |
| All economic features | `6.132054` |

## Observable Auction Dynamics

Question: does the recent path of observable auction state matter?

| Artifact | Purpose |
| --- | --- |
| `scripts/run_milestone3_lagged_features.py` | Lagged observable feature ablations |
| `reports/milestone3/milestone3_lagged_features_report.md` | Lagged feature report |

Headline result:

| Model | Mean MAE |
| --- | ---: |
| Economic features | `6.132625` |
| + 10s lag changes | `6.121925` |
| + 30s lag changes | `6.122953` |
| + 60s lag changes | `6.125270` |
| + all lag changes | `6.120831` |

## Relative-Value Refinements

Question: can we encode the relative-return nature of the target more directly?

| Artifact | Purpose |
| --- | --- |
| `scripts/run_milestone4_quant_refinements.py` | Recent-date ablation for regimes, cross-section, and zero-sum postprocessing |
| `reports/milestone4/milestone4_quant_refinements_report.md` | Quant refinement report |

Headline result on dates `360..480`:

| Model | Mean MAE |
| --- | ---: |
| Lagged economic model | `5.734424` |
| + zero-sum postprocess | `5.732664` |
| + regime + cross-section | `5.731966` |
| + regime + cross-section + zero-sum | `5.730116` |

## Final Holdout

Question: do the selected ideas survive a cleaner untouched late-date holdout?

| Artifact | Purpose |
| --- | --- |
| `scripts/run_final_holdout.py` | Initial final holdout across zero/raw/economic/lagged models |
| `scripts/run_final_holdout_quant_refinements.py` | Final holdout for the relative-value refinements |
| `reports/final_holdout/final_holdout_report.md` | Initial final holdout report |
| `reports/final_holdout/final_holdout_quant_refinements_report.md` | Final selected-model holdout report |

Headline result on dates `456..480`:

| Model | MAE |
| --- | ---: |
| Zero baseline | `5.972573` |
| Raw LightGBM | `5.914074` |
| Economic features | `5.891214` |
| Lagged economic model | `5.874081` |
| Quant refined model | `5.867629` |

## Submission And API Checks

| Artifact | Purpose |
| --- | --- |
| `src/optiver_local/public_timeseries_testing_util.py` | Local mock of the Kaggle iterative API |
| `scripts/run_kaggle_model_local.py` | Local inference smoke test using example test files |
| `scripts/create_kaggle_lgbm_lags_notebook.py` | Generates the Kaggle submission notebook |
| `kaggle/optiver-lgbm-lags/optiver-lgbm-lags.ipynb` | Active Kaggle notebook |

The local example test files are used only to validate inference mechanics. They are not a validation set for model quality.

Scored Kaggle submissions:

| Submission | Status | Private MAE |
| --- | --- | ---: |
| Zero baseline | Complete | `5.6036` |
| Lagged economic LightGBM | Complete | not shown by CLI |
| Quant refined LightGBM with optimized inference | Complete | `5.5021` |

The final submitted notebook used incremental inference. This avoided the hidden scoring timeout caused by recomputing features over the entire accumulated test history each prediction batch.
