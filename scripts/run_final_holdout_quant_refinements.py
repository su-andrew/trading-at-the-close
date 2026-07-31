from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from run_milestone2_ablations import (
    AUCTION_IMBALANCE_FEATURES,
    BOOK_LIQUIDITY_FEATURES,
    RAW_FEATURES,
    RELATIVE_PRICE_FEATURES,
    add_milestone2_features,
    dataframe_to_markdown,
    load_data,
)
from run_milestone3_lagged_features import LAGS, add_lagged_features
from run_milestone4_quant_refinements import (
    CROSS_SECTION_FEATURES,
    REGIME_FEATURES,
    add_cross_section_features,
    add_regime_features,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'reports' / 'final_holdout'

ALL_M2_FEATURES = (
    RAW_FEATURES
    + AUCTION_IMBALANCE_FEATURES
    + RELATIVE_PRICE_FEATURES
    + BOOK_LIQUIDITY_FEATURES
)


def fit_predict_lgbm(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    feature_cols: list[str],
    lgbm_params: dict,
) -> np.ndarray:
    fill_values = train_df[feature_cols].median(numeric_only=True)
    train_x = train_df[feature_cols].fillna(fill_values)
    valid_x = valid_df[feature_cols].fillna(fill_values)
    model = lgb.LGBMRegressor(**lgbm_params)
    model.fit(
        train_x,
        train_df['target'],
        eval_set=[(valid_x, valid_df['target'])],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(25)],
    )
    return model.predict(valid_x, num_iteration=model.best_iteration_)


def apply_zero_sum_postprocess(valid_df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    pred_series = pd.Series(pred, index=valid_df.index)
    grouped_mean = pred_series.groupby(
        [valid_df['date_id'], valid_df['seconds_in_bucket']],
        sort=False,
    ).transform('mean')
    return (pred_series - grouped_mean).to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nrows', type=int, default=None, help='Rows to load. Omit for full training file.')
    parser.add_argument('--n-estimators', type=int, default=200)
    parser.add_argument('--holdout-frac', type=float, default=0.05)
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    lgbm_params = {
        'objective': 'regression',
        'n_estimators': args.n_estimators,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_lambda': 1.0,
        'random_state': 42,
        'n_jobs': 4,
        'verbosity': -1,
    }

    df = add_milestone2_features(load_data(args.nrows))
    df, lag_features = add_lagged_features(df)
    df = add_regime_features(df)
    df = add_cross_section_features(df)
    all_lag_features = [feature for lag in LAGS for feature in lag_features[lag]]

    unique_dates = np.array(sorted(df['date_id'].unique()))
    cutoff_idx = int(len(unique_dates) * (1 - args.holdout_frac))
    cutoff_idx = min(max(1, cutoff_idx), len(unique_dates) - 1)
    train_dates = unique_dates[:cutoff_idx]
    holdout_dates = unique_dates[cutoff_idx:]
    train_df = df[df['date_id'].isin(train_dates)].copy()
    holdout_df = df[df['date_id'].isin(holdout_dates)].copy()

    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={len(unique_dates)}', flush=True)
    print(f'train_dates={train_dates.min()}..{train_dates.max()} n={len(train_dates)} rows={len(train_df):,}', flush=True)
    print(f'holdout_dates={holdout_dates.min()}..{holdout_dates.max()} n={len(holdout_dates)} rows={len(holdout_df):,}', flush=True)

    base_features = ALL_M2_FEATURES + all_lag_features
    quant_features = base_features + REGIME_FEATURES + CROSS_SECTION_FEATURES
    model_specs = [
        ('lgbm_m2_lags', 'all_m2+lags', base_features, False),
        ('lgbm_m2_lags_zero_sum', 'all_m2+lags+zero_sum_postprocess', base_features, True),
        ('lgbm_m2_lags_quant', 'all_m2+lags+regime+cross_section', quant_features, False),
        (
            'lgbm_m2_lags_quant_zero_sum',
            'all_m2+lags+regime+cross_section+zero_sum_postprocess',
            quant_features,
            True,
        ),
    ]

    rows = []
    for model_name, feature_name, feature_cols, zero_sum in model_specs:
        print(f'Running {model_name}', flush=True)
        pred = fit_predict_lgbm(train_df, holdout_df, feature_cols, lgbm_params)
        if zero_sum:
            pred = apply_zero_sum_postprocess(holdout_df, pred)
        rows.append(
            {
                'model': model_name,
                'features': feature_name,
                'mae': mean_absolute_error(holdout_df['target'], pred),
                'n_features': len(feature_cols),
                'zero_sum': zero_sum,
                'train_dates': f'{train_dates.min()}..{train_dates.max()}',
                'holdout_dates': f'{holdout_dates.min()}..{holdout_dates.max()}',
                'train_rows': len(train_df),
                'holdout_rows': len(holdout_df),
            }
        )

    results = pd.DataFrame(rows)
    base_mae = results.loc[results['model'] == 'lgbm_m2_lags', 'mae'].iloc[0]
    results['delta_vs_m2_lags'] = results['mae'] - base_mae
    results['improvement_vs_m2_lags'] = base_mae - results['mae']
    results = results.sort_values('mae')

    results_path = REPORT_DIR / 'final_holdout_quant_refinements_results.csv'
    report_path = REPORT_DIR / 'final_holdout_quant_refinements_report.md'
    results.to_csv(results_path, index=False)

    report = f'''# Final Holdout: Quant Refinements

## Setup

- Data rows loaded: {'full training file' if args.nrows is None else f'{args.nrows:,}'}
- Train dates: `{train_dates.min()}..{train_dates.max()}`
- Holdout dates: `{holdout_dates.min()}..{holdout_dates.max()}`
- Holdout fraction: `{args.holdout_frac:.2%}`
- Metric: mean absolute error
- Baseline: `lgbm_m2_lags`

## Results

{dataframe_to_markdown(results)}

## Interpretation

- Negative `delta_vs_m2_lags` means the quant refinement improved over the selected Milestone 3 model.
- This is the cleaner gate for whether to update the Kaggle notebook, because these holdout dates were not used in the Milestone 4 recent-date ablation.
'''
    report_path.write_text(report)

    print(results, flush=True)
    print(f'wrote={report_path}', flush=True)


if __name__ == '__main__':
    main()
