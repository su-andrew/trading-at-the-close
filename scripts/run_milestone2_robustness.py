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
REPORT_DIR = ROOT / 'reports' / 'milestone2'

ALL_M2_FEATURES = (
    RAW_FEATURES
    + AUCTION_IMBALANCE_FEATURES
    + RELATIVE_PRICE_FEATURES
    + BOOK_LIQUIDITY_FEATURES
)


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


def model_specs() -> list[dict]:
    return [
        {
            'model': 'lgbm_all_m2',
            'features': 'all_m2',
            'feature_cols': ALL_M2_FEATURES,
        },
        {
            'model': 'lgbm_all_m2_no_date_id',
            'features': 'all_m2_without_date_id',
            'feature_cols': [col for col in ALL_M2_FEATURES if col != 'date_id'],
        },
        {
            'model': 'lgbm_all_m2_no_stock_id',
            'features': 'all_m2_without_stock_id',
            'feature_cols': [col for col in ALL_M2_FEATURES if col != 'stock_id'],
        },
        {
            'model': 'lgbm_all_m2_no_stock_or_date',
            'features': 'all_m2_without_stock_id_date_id',
            'feature_cols': [col for col in ALL_M2_FEATURES if col not in {'stock_id', 'date_id'}],
        },
    ]


def run_fold(df: pd.DataFrame, fold: dict, lgbm_params: dict) -> list[dict]:
    train_df = df[df['date_id'].isin(fold['train_dates'])].copy()
    valid_df = df[df['date_id'].isin(fold['valid_dates'])].copy()
    rows = []
    for spec in model_specs():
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
            folds_better_than_all_m2=('improved_vs_all_m2', 'sum'),
            folds=('fold', 'nunique'),
            n_features=('n_features', 'max'),
        )
        .sort_values('mean_mae')
    )
    return with_base, summary


def write_report(results: pd.DataFrame, summary: pd.DataFrame, nrows: int | None) -> Path:
    report_path = REPORT_DIR / 'milestone2_robustness_report.md'
    fold_table = results.pivot(index='fold', columns='model', values='mae').reset_index()
    report = f'''# Milestone 2: Robustness Check

## Setup

- Data rows loaded: {'full training file' if nrows is None else f'{nrows:,}'}
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM with all accepted Milestone 2 feature groups
- Check: remove `date_id`, `stock_id`, or both

## Summary

{dataframe_to_markdown(summary)}

Positive `mean_delta_vs_all_m2` is worse than the full all-M2 model. Negative is better.

## Fold MAE

{dataframe_to_markdown(fold_table)}

## Interpretation Guide

- If removing `date_id` helps, the model may have been using date identity in a way that does not generalize across validation windows.
- If removing `stock_id` hurts, stock identity contains stable cross-sectional information.
- If removing both barely changes performance, the engineered market-state features are carrying most of the signal.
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
    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={df.date_id.nunique()}')

    folds = make_expanding_folds(df['date_id'].unique())
    all_rows = []
    for fold in folds:
        print(
            f"Running fold {fold['fold']}: "
            f"train {fold['train_date_min']}..{fold['train_date_max']}, "
            f"valid {fold['valid_date_min']}..{fold['valid_date_max']}"
        )
        all_rows.extend(run_fold(df, fold, lgbm_params))

    results = pd.DataFrame(all_rows)
    results, summary = summarize(results)
    results.to_csv(REPORT_DIR / 'milestone2_robustness_fold_results.csv', index=False)
    summary.to_csv(REPORT_DIR / 'milestone2_robustness_summary.csv', index=False)
    report_path = write_report(results, summary, args.nrows)

    print(summary)
    print(f'wrote={report_path}')


if __name__ == '__main__':
    main()
