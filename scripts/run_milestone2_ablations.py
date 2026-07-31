from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data' / 'raw' / 'train.csv'
REPORT_DIR = ROOT / 'reports' / 'milestone2'

RAW_FEATURES = [
    'stock_id',
    'date_id',
    'seconds_in_bucket',
    'imbalance_size',
    'imbalance_buy_sell_flag',
    'reference_price',
    'matched_size',
    'far_price',
    'near_price',
    'bid_price',
    'bid_size',
    'ask_price',
    'ask_size',
    'wap',
]

AUCTION_IMBALANCE_FEATURES = [
    'signed_auction_imbalance',
    'normalized_auction_imbalance',
]

RELATIVE_PRICE_FEATURES = [
    'wap_vs_reference',
    'near_vs_reference',
    'far_vs_reference',
    'near_vs_wap',
    'far_vs_wap',
    'near_price_missing',
    'far_price_missing',
    'is_after_5min',
]

BOOK_LIQUIDITY_FEATURES = [
    'mid_price',
    'spread',
    'relative_spread',
    'depth',
    'book_imbalance',
]

FOLD_SPECS = [
    (0.50, 0.65),
    (0.65, 0.80),
    (0.80, 0.95),
]


def load_data(nrows: int | None) -> pd.DataFrame:
    usecols = sorted(set(RAW_FEATURES + ['target']))
    df = pd.read_csv(TRAIN_PATH, usecols=usecols, nrows=nrows)
    missing_target = df['target'].isna().sum()
    if missing_target:
        print(f'Dropping {missing_target:,} rows with missing target')
        df = df.dropna(subset=['target']).copy()
    return df


def add_milestone2_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-9

    df['signed_auction_imbalance'] = df['imbalance_size'] * df['imbalance_buy_sell_flag']
    df['normalized_auction_imbalance'] = (
        df['signed_auction_imbalance'] / (df['matched_size'] + df['imbalance_size'] + eps)
    )

    df['wap_vs_reference'] = df['wap'] - df['reference_price']
    df['near_vs_reference'] = df['near_price'] - df['reference_price']
    df['far_vs_reference'] = df['far_price'] - df['reference_price']
    df['near_vs_wap'] = df['near_price'] - df['wap']
    df['far_vs_wap'] = df['far_price'] - df['wap']
    df['near_price_missing'] = df['near_price'].isna().astype('int8')
    df['far_price_missing'] = df['far_price'].isna().astype('int8')
    df['is_after_5min'] = (df['seconds_in_bucket'] >= 300).astype('int8')

    df['mid_price'] = (df['ask_price'] + df['bid_price']) / 2
    df['spread'] = df['ask_price'] - df['bid_price']
    df['relative_spread'] = df['spread'] / (df['mid_price'] + eps)
    df['depth'] = df['bid_size'] + df['ask_size']
    df['book_imbalance'] = (df['bid_size'] - df['ask_size']) / (df['bid_size'] + df['ask_size'] + eps)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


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
            'model': 'lgbm_raw',
            'features': 'raw',
            'feature_cols': RAW_FEATURES,
        },
        {
            'model': 'lgbm_auction_imbalance',
            'features': 'raw+auction_imbalance',
            'feature_cols': RAW_FEATURES + AUCTION_IMBALANCE_FEATURES,
        },
        {
            'model': 'lgbm_relative_prices',
            'features': 'raw+relative_prices',
            'feature_cols': RAW_FEATURES + RELATIVE_PRICE_FEATURES,
        },
        {
            'model': 'lgbm_book_liquidity',
            'features': 'raw+book_liquidity',
            'feature_cols': RAW_FEATURES + BOOK_LIQUIDITY_FEATURES,
        },
        {
            'model': 'lgbm_all_m2',
            'features': 'raw+all_milestone2',
            'feature_cols': (
                RAW_FEATURES
                + AUCTION_IMBALANCE_FEATURES
                + RELATIVE_PRICE_FEATURES
                + BOOK_LIQUIDITY_FEATURES
            ),
        },
    ]


def run_fold(df: pd.DataFrame, fold: dict, lgbm_params: dict) -> list[dict]:
    train_df = df[df['date_id'].isin(fold['train_dates'])].copy()
    valid_df = df[df['date_id'].isin(fold['valid_dates'])].copy()
    y_valid = valid_df['target']
    rows = []

    for spec in model_specs():
        pred = fit_predict_lgbm(train_df, valid_df, spec['feature_cols'], lgbm_params)
        rows.append(
            {
                'fold': fold['fold'],
                'model': spec['model'],
                'features': spec['features'],
                'mae': mean_absolute_error(y_valid, pred),
                'train_dates': f"{fold['train_date_min']}..{fold['train_date_max']}",
                'valid_dates': f"{fold['valid_date_min']}..{fold['valid_date_max']}",
                'train_rows': len(train_df),
                'valid_rows': len(valid_df),
                'n_features': len(spec['feature_cols']),
            }
        )
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    raw_by_fold = (
        results[results['model'] == 'lgbm_raw'][['fold', 'mae']]
        .rename(columns={'mae': 'raw_mae'})
    )
    with_raw = results.merge(raw_by_fold, on='fold', how='left')
    with_raw['delta_vs_lgbm_raw'] = with_raw['mae'] - with_raw['raw_mae']
    with_raw['improvement_vs_lgbm_raw'] = with_raw['raw_mae'] - with_raw['mae']
    with_raw['improved_vs_lgbm_raw'] = with_raw['mae'] < with_raw['raw_mae']

    summary = (
        with_raw.groupby(['model', 'features'], as_index=False)
        .agg(
            mean_mae=('mae', 'mean'),
            std_mae=('mae', 'std'),
            mean_delta_vs_lgbm_raw=('delta_vs_lgbm_raw', 'mean'),
            mean_improvement_vs_lgbm_raw=('improvement_vs_lgbm_raw', 'mean'),
            folds_improved=('improved_vs_lgbm_raw', 'sum'),
            folds=('fold', 'nunique'),
            n_features=('n_features', 'max'),
        )
        .sort_values('mean_mae')
    )
    return with_raw, summary


def dataframe_to_markdown(df: pd.DataFrame) -> str:
    formatted = df.copy()
    for col in formatted.columns:
        if pd.api.types.is_float_dtype(formatted[col]):
            formatted[col] = formatted[col].map(lambda x: f'{x:.6f}')
        else:
            formatted[col] = formatted[col].astype(str)

    headers = list(formatted.columns)
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '| ' + ' | '.join(['---'] * len(headers)) + ' |',
    ]
    for _, row in formatted.iterrows():
        lines.append('| ' + ' | '.join(row[col] for col in headers) + ' |')
    return '\n'.join(lines)


def write_report(results: pd.DataFrame, summary: pd.DataFrame, nrows: int | None) -> Path:
    report_path = REPORT_DIR / 'milestone2_ablation_report.md'
    compact = summary[
        [
            'model',
            'features',
            'mean_mae',
            'std_mae',
            'mean_delta_vs_lgbm_raw',
            'folds_improved',
            'folds',
            'n_features',
        ]
    ]
    fold_table = results.pivot(index='fold', columns='model', values='mae').reset_index()

    report = f'''# Milestone 2: Feature Ablations

## Setup

- Data rows loaded: {'full training file' if nrows is None else f'{nrows:,}'}
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Model: LightGBM only
- Baseline: `lgbm_raw`

## Summary

{dataframe_to_markdown(compact)}

Positive `mean_delta_vs_lgbm_raw` is worse than raw LightGBM. Negative is better.

## Fold MAE

{dataframe_to_markdown(fold_table)}

## Decision Notes

- Keep a feature group only if it improves mean MAE and improves at least 2 of 3 folds.
- Treat very small deltas as noise unless the direction is stable and economically interpretable.
- These ablations test incremental value over raw columns, not univariate correlation with target.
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

    results.to_csv(REPORT_DIR / 'milestone2_ablation_fold_results.csv', index=False)
    summary.to_csv(REPORT_DIR / 'milestone2_ablation_summary.csv', index=False)
    report_path = write_report(results, summary, args.nrows)

    print(summary)
    print(f'wrote={report_path}')


if __name__ == '__main__':
    main()
