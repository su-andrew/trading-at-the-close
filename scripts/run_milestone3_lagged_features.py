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
    FOLD_SPECS,
    RAW_FEATURES,
    RELATIVE_PRICE_FEATURES,
    add_milestone2_features,
    dataframe_to_markdown,
    load_data,
)


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'reports' / 'milestone3'

ALL_M2_FEATURES = (
    RAW_FEATURES
    + AUCTION_IMBALANCE_FEATURES
    + RELATIVE_PRICE_FEATURES
    + BOOK_LIQUIDITY_FEATURES
)

LAG_BASE_COLUMNS = [
    'wap',
    'spread',
    'signed_auction_imbalance',
    'normalized_auction_imbalance',
    'book_imbalance',
    'depth',
]

LAGS = [1, 3, 6]


def add_lagged_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, list[str]]]:
    df = df.sort_values(['stock_id', 'date_id', 'seconds_in_bucket']).copy()
    group = df.groupby(['stock_id', 'date_id'], sort=False)
    lag_features: dict[int, list[str]] = {}

    for lag in LAGS:
        lag_features[lag] = []
        for col in LAG_BASE_COLUMNS:
            feature = f'{col}_diff_{lag}'
            df[feature] = group[col].diff(lag)
            lag_features[lag].append(feature)

    return df, lag_features


def make_expanding_folds(date_ids: np.ndarray) -> list[dict]:
    unique_dates = np.array(sorted(date_ids))
    n_dates = len(unique_dates)
    folds = []
    for fold_idx, (train_end_frac, valid_end_frac) in enumerate(FOLD_SPECS, start=1):
        train_end = max(1, int(n_dates * train_end_frac))
        valid_end = max(train_end + 1, int(n_dates * valid_end_frac))
        valid_end = min(valid_end, n_dates)
        train_dates = unique_dates[:train_end]
        valid_dates = unique_dates[train_end:valid_end]
        if len(valid_dates) == 0:
            continue
        folds.append(
            {
                'fold': fold_idx,
                'train_dates': train_dates,
                'valid_dates': valid_dates,
                'train_date_min': int(train_dates.min()),
                'train_date_max': int(train_dates.max()),
                'valid_date_min': int(valid_dates.min()),
                'valid_date_max': int(valid_dates.max()),
            }
        )
    return folds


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
        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)],
    )
    return model.predict(valid_x, num_iteration=model.best_iteration_)


def model_specs(lag_features: dict[int, list[str]]) -> list[dict]:
    all_lag_features = [feature for lag in LAGS for feature in lag_features[lag]]
    return [
        {
            'model': 'lgbm_all_m2',
            'features': 'all_m2',
            'feature_cols': ALL_M2_FEATURES,
        },
        {
            'model': 'lgbm_all_m2_lag_1',
            'features': 'all_m2+lag_1',
            'feature_cols': ALL_M2_FEATURES + lag_features[1],
        },
        {
            'model': 'lgbm_all_m2_lag_3',
            'features': 'all_m2+lag_3',
            'feature_cols': ALL_M2_FEATURES + lag_features[3],
        },
        {
            'model': 'lgbm_all_m2_lag_6',
            'features': 'all_m2+lag_6',
            'feature_cols': ALL_M2_FEATURES + lag_features[6],
        },
        {
            'model': 'lgbm_all_m2_all_lags',
            'features': 'all_m2+lags_1_3_6',
            'feature_cols': ALL_M2_FEATURES + all_lag_features,
        },
    ]


def run_fold(df: pd.DataFrame, fold: dict, lgbm_params: dict, lag_features: dict[int, list[str]]) -> list[dict]:
    train_df = df[df['date_id'].isin(fold['train_dates'])].copy()
    valid_df = df[df['date_id'].isin(fold['valid_dates'])].copy()
    rows = []
    for spec in model_specs(lag_features):
        pred = fit_predict_lgbm(train_df, valid_df, spec['feature_cols'], lgbm_params)
        rows.append(
            {
                'fold': fold['fold'],
                'model': spec['model'],
                'features': spec['features'],
                'mae': mean_absolute_error(valid_df['target'], pred),
                'train_dates': f"{fold['train_date_min']}..{fold['train_date_max']}",
                'valid_dates': f"{fold['valid_date_min']}..{fold['valid_date_max']}",
                'train_rows': len(train_df),
                'valid_rows': len(valid_df),
                'n_features': len(spec['feature_cols']),
            }
        )
    return rows


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_by_fold = (
        results[results['model'] == 'lgbm_all_m2'][['fold', 'mae']]
        .rename(columns={'mae': 'all_m2_mae'})
    )
    with_base = results.merge(base_by_fold, on='fold', how='left')
    with_base['delta_vs_all_m2'] = with_base['mae'] - with_base['all_m2_mae']
    with_base['improvement_vs_all_m2'] = with_base['all_m2_mae'] - with_base['mae']
    with_base['improved_vs_all_m2'] = with_base['mae'] < with_base['all_m2_mae']

    summary = (
        with_base.groupby(['model', 'features'], as_index=False)
        .agg(
            mean_mae=('mae', 'mean'),
            std_mae=('mae', 'std'),
            mean_delta_vs_all_m2=('delta_vs_all_m2', 'mean'),
            mean_improvement_vs_all_m2=('improvement_vs_all_m2', 'mean'),
            folds_better_than_all_m2=('improved_vs_all_m2', 'sum'),
            folds=('fold', 'nunique'),
            n_features=('n_features', 'max'),
        )
        .sort_values('mean_mae')
    )
    return with_base, summary


def write_report(results: pd.DataFrame, summary: pd.DataFrame, nrows: int | None) -> Path:
    report_path = REPORT_DIR / 'milestone3_lagged_features_report.md'
    fold_table = results.pivot(index='fold', columns='model', values='mae').reset_index()
    report = f'''# Milestone 3: Lagged Observable Features

## Setup

- Data rows loaded: {'full training file' if nrows is None else f'{nrows:,}'}
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM
- Baseline: `lgbm_all_m2`
- Lag groups: 10 seconds (`lag_1`), 30 seconds (`lag_3`), 60 seconds (`lag_6`)

Lagged features are computed within `stock_id` and `date_id` only, sorted by `seconds_in_bucket`, so lags do not cross day boundaries and use only prior observable auction state.

## Summary

{dataframe_to_markdown(summary)}

Positive `mean_delta_vs_all_m2` is worse than the all-M2 baseline. Negative is better.

## Fold MAE

{dataframe_to_markdown(fold_table)}

## Decision Notes

- Keep lagged features only if they improve mean MAE and at least 2 of 3 folds.
- Lagged target values are intentionally excluded.
- These features should be reproducible in the live `iter_test()` loop by accumulating previous test batches.
'''
    report_path.write_text(report)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nrows', type=int, default=None, help='Rows to load. Omit for full training file.')
    parser.add_argument('--n-estimators', type=int, default=200)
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
    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={df.date_id.nunique()}')

    folds = make_expanding_folds(df['date_id'].unique())
    all_rows = []
    for fold in folds:
        print(
            f"Running fold {fold['fold']}: "
            f"train {fold['train_date_min']}..{fold['train_date_max']}, "
            f"valid {fold['valid_date_min']}..{fold['valid_date_max']}"
        )
        all_rows.extend(run_fold(df, fold, lgbm_params, lag_features))

    results = pd.DataFrame(all_rows)
    results, summary = summarize(results)

    results.to_csv(REPORT_DIR / 'milestone3_lagged_features_fold_results.csv', index=False)
    summary.to_csv(REPORT_DIR / 'milestone3_lagged_features_summary.csv', index=False)
    report_path = write_report(results, summary, args.nrows)

    print(summary)
    print(f'wrote={report_path}')


if __name__ == '__main__':
    main()
