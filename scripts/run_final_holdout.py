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
from run_milestone3_lagged_features import add_lagged_features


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


def add_noise_features(df: pd.DataFrame, seed: int, n_features: int) -> tuple[pd.DataFrame, list[str]]:
    rng = np.random.default_rng(seed)
    df = df.copy()
    cols = []
    for idx in range(n_features):
        col = f'random_noise_{idx}'
        df[col] = rng.normal(size=len(df))
        cols.append(col)
    return df, cols


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nrows', type=int, default=None, help='Rows to load. Omit for full training file.')
    parser.add_argument('--n-estimators', type=int, default=300)
    parser.add_argument('--holdout-frac', type=float, default=0.05)
    parser.add_argument('--noise-features', type=int, default=10)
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
    all_lag_features = [feature for lag in sorted(lag_features) for feature in lag_features[lag]]

    unique_dates = np.array(sorted(df['date_id'].unique()))
    cutoff_idx = int(len(unique_dates) * (1 - args.holdout_frac))
    cutoff_idx = min(max(1, cutoff_idx), len(unique_dates) - 1)
    train_dates = unique_dates[:cutoff_idx]
    holdout_dates = unique_dates[cutoff_idx:]
    train_df = df[df['date_id'].isin(train_dates)].copy()
    holdout_df = df[df['date_id'].isin(holdout_dates)].copy()

    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={len(unique_dates)}')
    print(f'train_dates={train_dates.min()}..{train_dates.max()} n={len(train_dates)} rows={len(train_df):,}')
    print(f'holdout_dates={holdout_dates.min()}..{holdout_dates.max()} n={len(holdout_dates)} rows={len(holdout_df):,}')

    df_with_noise, noise_features = add_noise_features(df, seed=42, n_features=args.noise_features)
    train_noise_df = df_with_noise[df_with_noise['date_id'].isin(train_dates)].copy()
    holdout_noise_df = df_with_noise[df_with_noise['date_id'].isin(holdout_dates)].copy()

    model_specs = [
        ('zero', 'none', []),
        ('lgbm_raw', 'raw', RAW_FEATURES),
        ('lgbm_all_m2', 'all_m2', ALL_M2_FEATURES),
        ('lgbm_all_m2_all_lags', 'all_m2+lags_1_3_6', ALL_M2_FEATURES + all_lag_features),
        (
            'lgbm_all_m2_all_lags_noise',
            f'all_m2+lags_1_3_6+{args.noise_features}_noise',
            ALL_M2_FEATURES + all_lag_features + noise_features,
        ),
    ]

    rows = []
    for model_name, feature_name, feature_cols in model_specs:
        print(f'Running {model_name}')
        if model_name == 'zero':
            pred = np.zeros(len(holdout_df))
            target = holdout_df['target']
        elif model_name.endswith('_noise'):
            pred = fit_predict_lgbm(train_noise_df, holdout_noise_df, feature_cols, lgbm_params)
            target = holdout_noise_df['target']
        else:
            pred = fit_predict_lgbm(train_df, holdout_df, feature_cols, lgbm_params)
            target = holdout_df['target']

        rows.append(
            {
                'model': model_name,
                'features': feature_name,
                'mae': mean_absolute_error(target, pred),
                'n_features': len(feature_cols),
                'train_dates': f'{train_dates.min()}..{train_dates.max()}',
                'holdout_dates': f'{holdout_dates.min()}..{holdout_dates.max()}',
                'train_rows': len(train_df),
                'holdout_rows': len(holdout_df),
            }
        )

    results = pd.DataFrame(rows)
    zero_mae = results.loc[results['model'] == 'zero', 'mae'].iloc[0]
    chosen_mae = results.loc[results['model'] == 'lgbm_all_m2_all_lags', 'mae'].iloc[0]
    results['delta_vs_zero'] = results['mae'] - zero_mae
    results['improvement_vs_zero'] = zero_mae - results['mae']
    results['relative_improvement_vs_zero'] = results['improvement_vs_zero'] / zero_mae
    results['delta_vs_chosen'] = results['mae'] - chosen_mae
    results = results.sort_values('mae')

    results.to_csv(REPORT_DIR / 'final_holdout_results.csv', index=False)

    report = f'''# Final Holdout Check

## Setup

- Data rows loaded: {'full training file' if args.nrows is None else f'{args.nrows:,}'}
- Train dates: `{train_dates.min()}..{train_dates.max()}`
- Holdout dates: `{holdout_dates.min()}..{holdout_dates.max()}`
- Holdout fraction: `{args.holdout_frac:.2%}`
- Metric: mean absolute error

## Results

{dataframe_to_markdown(results)}

## Interpretation Guide

- This holdout block was intentionally not used for Milestone 1-3 feature selection.
- The chosen model is `lgbm_all_m2_all_lags`.
- The random-noise model should not materially beat the chosen model; if it does, the result may be noisy or overfit.
- If the chosen model beats `lgbm_all_m2` and `lgbm_raw`, the lagged-feature result survives a cleaner local test.
'''
    report_path = REPORT_DIR / 'final_holdout_report.md'
    report_path.write_text(report)

    print(results)
    print(f'wrote={report_path}')


if __name__ == '__main__':
    main()
