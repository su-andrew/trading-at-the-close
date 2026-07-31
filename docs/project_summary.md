# Project Summary

## Motivation

The Nasdaq closing auction concentrates a large amount of liquidity into a short window before the market close. During that window, each stock has observable order-book state, auction imbalance, indicative auction prices, and short-term price dynamics.

This project asks whether those observable signals can improve forecasts of each stock's 60-second-ahead return relative to a synthetic market index.

The relative-return target matters. A good model should not simply learn market direction; it should learn which stocks are likely to outperform or underperform the cross-section over the next minute.

## Data

The training data is a panel indexed by:

- `stock_id`
- `date_id`
- `seconds_in_bucket`

Important market fields include:

- bid and ask prices and sizes
- weighted average price (`wap`)
- reference price
- matched auction size
- unmatched auction imbalance and side
- near and far auction prices

The near and far prices are structurally missing early in the auction and become available partway through the window. This is treated as auction state, not ordinary missing data.

## Validation Design

The project uses time-aware validation by splitting on `date_id`. The main validation setup uses expanding-window folds:

- train on earlier dates
- validate on later dates
- never train on future dates relative to a validation fold

A final holdout check reserves the last 5% of dates, `456..480`, for a cleaner late-stage test.

Mean absolute error is the evaluation metric, matching the competition.

## Feature Design

The feature work follows market intuition rather than broad feature search.

### Auction Pressure

Signed and normalized auction imbalance measure whether there is unmatched buy or sell pressure and how large that pressure is relative to total auction interest.

### Relative Prices

Differences such as `wap - reference_price`, `near_price - reference_price`, and `far_price - wap` capture whether the indicative auction state is rich or cheap relative to current trading prices.

### Liquidity And Book Shape

Spread, relative spread, depth, and book imbalance summarize immediate trading conditions and asymmetry in displayed liquidity.

### Observable Dynamics

Lagged differences over 10, 30, and 60 seconds capture whether auction pressure, liquidity, and prices are changing within a stock-day sequence. These features use only prior observable rows for the same stock and date.

### Auction Regimes

The auction is not homogeneous over time. Indicator features distinguish the early period before near/far prices appear, the later period when auction indicative prices are visible, and the final minute.

### Cross-Sectional State

Because the target is index-adjusted, each stock's state is compared with the market cross-section at the same auction second. The final model uses cross-sectional deviations and z-scores for prices, imbalance, spread, depth, and book imbalance.

### Zero-Sum Postprocessing

Predictions are centered within each prediction batch. This encodes the intuition that index-adjusted relative returns should not all point in the same direction at the same time.

## Results

### Expanding-Window Validation

| Model family | Mean MAE | Interpretation |
| --- | ---: | --- |
| Zero baseline | `6.223835` | No predictability assumption |
| Raw LightGBM | `6.162778` | Provided columns already contain useful signal |
| Economic features | `6.132054` | Auction and book features improve raw LGBM |
| Lagged observable features | `6.120831` | Short-term auction dynamics add signal |

### Recent-Date Refinement Check

Using dates `360..480`, the quant refinements improved over the lagged-feature baseline:

| Model | Mean MAE |
| --- | ---: |
| Lagged economic model | `5.734424` |
| + zero-sum postprocess | `5.732664` |
| + regime + cross-section | `5.731966` |
| + regime + cross-section + zero-sum | `5.730116` |

### Final Holdout

On the untouched last 5% of dates:

| Model | MAE |
| --- | ---: |
| Zero baseline | `5.972573` |
| Raw LightGBM | `5.914074` |
| Economic features | `5.891214` |
| Lagged economic model | `5.874081` |
| Quant refined model | `5.867629` |

The final local model improves by about `0.104944` MAE over the zero baseline and `0.006452` MAE over the lagged economic model on the final holdout.

### Kaggle Private Score

The final Kaggle submission provides an external benchmark through the competition API:

| Submission | Private MAE |
| --- | ---: |
| Zero baseline | `5.6036` |
| Quant refined LightGBM | `5.5021` |

The private-score improvement over the zero baseline is `0.1015` MAE. This is close to the local final-holdout improvement of `0.104944` MAE, which supports the validation design: the local time-aware holdout predicted the direction and rough magnitude of the external score improvement.

## Kaggle Submission Notes

The project includes a Kaggle-compatible notebook under:

```text
kaggle/optiver-lgbm-lags/optiver-lgbm-lags.ipynb
```

The notebook trains the full model on Kaggle and uses the competition `iter_test()` API for batch-by-batch prediction.

One important engineering lesson was inference complexity. A first implementation recomputed features over the entire accumulated hidden test history at every batch. That completed the visible example run but timed out in hidden scoring. The current version computes features incrementally, keeping only the prior batches needed for lagged features.

Final submitted version:

```text
lgbm quant features optimized inference
private MAE: 5.5021
```

## Limitations

- The model is still a single LightGBM model, not an ensemble.
- Hyperparameter tuning is intentionally light.
- The feature set is guided by market intuition, but the project does not prove a causal relationship.
- The Kaggle example test data is used only for API smoke testing, not for model selection.
- Very small local improvements should be treated cautiously unless they survive multiple time splits and the final holdout.

## What This Project Demonstrates

- Time-aware validation for financial panel data
- Economically motivated feature engineering
- Careful separation of validation data and example test API data
- Practical deployment constraints for iterative prediction APIs
- A defensible model progression from naive baseline to market-aware prediction
