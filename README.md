# Trading at the Close

This project studies short-horizon return prediction during the Nasdaq closing auction using the Optiver Trading at the Close dataset.

The objective is not to recreate a competition-winning ensemble. The goal is to build a clean, time-aware modeling workflow: understand the auction data, create economically motivated features, validate without leaking future days, and package a Kaggle-compatible inference notebook.

## Project Question

Can observable order-book, auction-imbalance, timing, and cross-sectional features improve forecasts of each stock's 60-second-ahead return relative to a synthetic market index?

The target is an index-adjusted future return measured in basis points. This makes the problem closer to relative-value forecasting than outright market-direction prediction.

## Repository Layout

```text
data/raw/                 Raw Kaggle data files, ignored by Git
docs/                     Project writeups and competition notes
figures/                  Saved EDA figures
kaggle/                   Kaggle notebook folders with kernel metadata
notebooks/                Interactive notebooks for EDA and validation
optiver2023/              Local shim for the competition API import
reports/                  Reproducible experiment outputs
scripts/                  Validation, feature, submission, and report scripts
src/optiver_local/        Local fallback implementation of iter_test()
```

## Modeling Progression

The project moved from simple baselines to increasingly market-aware features:

| Section | Main idea | Best validation result |
| --- | --- | --- |
| Baselines | Zero, Ridge, raw-feature LightGBM | raw LGBM mean MAE `6.162778` vs zero `6.223835` |
| Auction and book features | imbalance, relative prices, spread, depth | all economic features mean MAE `6.132054` |
| Observable dynamics | 10s, 30s, 60s changes within stock/day | lagged model mean MAE `6.120831` |
| Quant refinements | auction regimes, cross-sectional deviations, zero-sum postprocess | recent-date mean MAE `5.730116` vs base `5.734424` |
| Final holdout | untouched last 5% of dates | quant refined model MAE `5.867629` vs lagged model `5.874081` |
| Kaggle private score | external benchmark through competition API | quant refined model `5.5021` vs zero baseline `5.6036` |

The final local model uses:

- raw competition columns
- auction imbalance and normalized imbalance
- relative price features
- bid-ask spread, relative spread, book depth, and book imbalance
- lagged observable changes over 10, 30, and 60 seconds
- auction timing regime indicators
- cross-sectional deviations and z-scores at each auction second
- zero-sum postprocessing within each prediction batch

## Key Reports

- [Project summary](docs/project_summary.md)
- [Experiment index](docs/experiment_index.md)
- [Final holdout report](reports/final_holdout/final_holdout_quant_refinements_report.md)
- [Kaggle / local API setup](SETUP.md)

## External Benchmark

The final Kaggle submission scored:

| Submission | Private MAE |
| --- | ---: |
| Zero baseline | `5.6036` |
| Quant refined LightGBM | `5.5021` |

The private-score improvement is `0.1015` MAE, close to the local final-holdout improvement of `0.104944` MAE over the zero baseline. That agreement is a useful validation sanity check: the local time-aware validation estimated the direction and rough magnitude of the out-of-sample gain.

## Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate optiver-close
```

Run the setup smoke test:

```bash
python scripts/smoke_test_setup.py
```

## Reproducing The Main Results

Run the expanding-window baselines:

```bash
python scripts/run_milestone1_validation.py --n-estimators 200
```

Run economic feature ablations:

```bash
python scripts/run_milestone2_ablations.py --n-estimators 200
```

Run lagged observable feature ablations:

```bash
python scripts/run_milestone3_lagged_features.py --n-estimators 200
```

Run the quant refinement validation on recent dates:

```bash
python scripts/run_milestone4_quant_refinements.py --min-date-id 360 --n-estimators 150
```

Run the final untouched holdout check:

```bash
python scripts/run_final_holdout_quant_refinements.py --n-estimators 200
```

The script names still contain `milestone` because they were created incrementally during development. The reports and project writeups organize them by modeling purpose rather than assignment-style stages.

## Local Submission Smoke Test

The local mock API uses Kaggle's example test files under `data/raw/example_test_files/`. This checks inference mechanics only; it should not be used for model selection because it does not contain private scoring targets.

```bash
python scripts/run_kaggle_model_local.py --nrows 200000 --n-estimators 50
```

Expected behavior:

- trains a small local model
- iterates through 165 example `time_id` batches
- writes a 33,000-row `submission.csv`
- verifies no missing predictions

## Kaggle Notebook

The active Kaggle submission notebook is:

```text
kaggle/optiver-lgbm-lags/optiver-lgbm-lags.ipynb
```

Regenerate it from source:

```bash
python scripts/create_kaggle_lgbm_lags_notebook.py
```

Push to Kaggle:

```bash
kaggle kernels push -p kaggle/optiver-lgbm-lags
```

Because this is a code competition, scoring runs the notebook against the hidden
test through `iter_test()`. After pushing, let the kernel finish, then submit
that completed notebook version:

```bash
kaggle competitions submit optiver-trading-at-the-close \
  -f submission.csv \
  -k andrewsu2006/optiver-lgbm-lags \
  -v <version> \
  -m "message"
```

Check kernel status with:

```bash
kaggle kernels status andrewsu2006/optiver-lgbm-lags
```

## Notes

The hidden Kaggle test uses an iterative API. Inference must be incremental. A previous notebook version recomputed features over the full accumulated test history each batch, which completed the visible example run but timed out during hidden scoring. The current notebook keeps only the prior batches needed for the 10s, 30s, and 60s lag features.
