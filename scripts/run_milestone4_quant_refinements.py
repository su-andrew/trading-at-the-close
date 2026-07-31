from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

warnings.filterwarnings('ignore', category=UserWarning, module='lightgbm')
warnings.filterwarnings('ignore', message="The argument 'eval_set' is deprecated.*")

from run_milestone2_ablations import (
    AUCTION_IMBALANCE_FEATURES,
    BOOK_LIQUIDITY_FEATURES,
    FOLD_SPECS,
    RAW_FEATURES,
    RELATIVE_PRICE_FEATURES,
    TRAIN_PATH,
    add_milestone2_features,
    dataframe_to_markdown,
    load_data,
)
from run_milestone3_lagged_features import LAGS, add_lagged_features


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / 'reports' / 'milestone4'

ALL_M2_FEATURES = (
    RAW_FEATURES
    + AUCTION_IMBALANCE_FEATURES
    + RELATIVE_PRICE_FEATURES
    + BOOK_LIQUIDITY_FEATURES
)

REGIME_FEATURES = [
    'is_pre_near_far',
    'is_near_far_visible',
    'is_final_minute',
    'seconds_to_close',
    'bucket_progress',
    'seconds_since_near_far',
]

CROSS_SECTION_BASE_COLUMNS = [
    'wap',
    'spread',
    'relative_spread',
    'depth',
    'book_imbalance',
    'normalized_auction_imbalance',
    'wap_vs_reference',
    'near_vs_reference',
    'far_vs_reference',
]

CROSS_SECTION_FEATURES = [
    f'{col}_cs_diff' for col in CROSS_SECTION_BASE_COLUMNS
] + [
    f'{col}_cs_zscore' for col in CROSS_SECTION_BASE_COLUMNS
]


def load_data_since(min_date_id: int, nrows: int | None = None) -> pd.DataFrame:
    usecols = sorted(set(RAW_FEATURES + ['target']))
    chunks = []
    rows_seen = 0
    for chunk in pd.read_csv(TRAIN_PATH, usecols=usecols, chunksize=250_000):
        filtered = chunk[chunk['date_id'] >= min_date_id]
        if len(filtered):
            chunks.append(filtered)
            rows_seen += len(filtered)
        if nrows is not None and rows_seen >= nrows:
            break

    if not chunks:
        raise ValueError(f'No rows found with date_id >= {min_date_id}')

    df = pd.concat(chunks, ignore_index=True)
    if nrows is not None:
        df = df.head(nrows)
    missing_target = df['target'].isna().sum()
    if missing_target:
        print(f'Dropping {missing_target:,} rows with missing target')
        df = df.dropna(subset=['target']).copy()
    return df


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    seconds = df['seconds_in_bucket']
    df['is_pre_near_far'] = (seconds < 300).astype('int8')
    df['is_near_far_visible'] = (seconds >= 300).astype('int8')
    df['is_final_minute'] = (seconds >= 480).astype('int8')
    df['seconds_to_close'] = 540 - seconds
    df['bucket_progress'] = seconds / 540
    df['seconds_since_near_far'] = (seconds - 300).clip(lower=0)
    return df


def add_cross_section_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    group = df.groupby(['date_id', 'seconds_in_bucket'], sort=False)

    for col in CROSS_SECTION_BASE_COLUMNS:
        mean = group[col].transform('mean')
        std = group[col].transform('std')
        df[f'{col}_cs_diff'] = df[col] - mean
        df[f'{col}_cs_zscore'] = df[f'{col}_cs_diff'] / (std + 1e-9)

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


def apply_zero_sum_postprocess(valid_df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    pred_series = pd.Series(pred, index=valid_df.index)
    grouped_mean = pred_series.groupby(
        [valid_df['date_id'], valid_df['seconds_in_bucket']],
        sort=False,
    ).transform('mean')
    return (pred_series - grouped_mean).to_numpy()


def model_specs(lag_features: dict[int, list[str]]) -> list[dict]:
    all_lag_features = [feature for lag in LAGS for feature in lag_features[lag]]
    base_features = ALL_M2_FEATURES + all_lag_features
    regime_features = base_features + REGIME_FEATURES
    cross_section_features = base_features + CROSS_SECTION_FEATURES
    all_quant_features = base_features + REGIME_FEATURES + CROSS_SECTION_FEATURES

    return [
        {
            'model': 'lgbm_m2_lags',
            'features': 'all_m2+lags',
            'feature_cols': base_features,
            'zero_sum': False,
        },
        {
            'model': 'lgbm_m2_lags_zero_sum',
            'features': 'all_m2+lags+zero_sum_postprocess',
            'feature_cols': base_features,
            'zero_sum': True,
        },
        {
            'model': 'lgbm_m2_lags_regime',
            'features': 'all_m2+lags+regime',
            'feature_cols': regime_features,
            'zero_sum': False,
        },
        {
            'model': 'lgbm_m2_lags_cross_section',
            'features': 'all_m2+lags+cross_section',
            'feature_cols': cross_section_features,
            'zero_sum': False,
        },
        {
            'model': 'lgbm_m2_lags_quant',
            'features': 'all_m2+lags+regime+cross_section',
            'feature_cols': all_quant_features,
            'zero_sum': False,
        },
        {
            'model': 'lgbm_m2_lags_quant_zero_sum',
            'features': 'all_m2+lags+regime+cross_section+zero_sum_postprocess',
            'feature_cols': all_quant_features,
            'zero_sum': True,
        },
    ]


def run_fold(
    df: pd.DataFrame,
    fold: dict,
    lgbm_params: dict,
    lag_features: dict[int, list[str]],
) -> list[dict]:
    train_df = df[df['date_id'].isin(fold['train_dates'])].copy()
    valid_df = df[df['date_id'].isin(fold['valid_dates'])].copy()
    rows = []

    for spec in model_specs(lag_features):
        pred = fit_predict_lgbm(train_df, valid_df, spec['feature_cols'], lgbm_params)
        if spec['zero_sum']:
            pred = apply_zero_sum_postprocess(valid_df, pred)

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
                'zero_sum': spec['zero_sum'],
            }
        )

    return rows


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    base_by_fold = (
        results[results['model'] == 'lgbm_m2_lags'][['fold', 'mae']]
        .rename(columns={'mae': 'base_mae'})
    )
    with_base = results.merge(base_by_fold, on='fold', how='left')
    with_base['delta_vs_m2_lags'] = with_base['mae'] - with_base['base_mae']
    with_base['improvement_vs_m2_lags'] = with_base['base_mae'] - with_base['mae']
    with_base['improved_vs_m2_lags'] = with_base['mae'] < with_base['base_mae']

    summary = (
        with_base.groupby(['model', 'features'], as_index=False)
        .agg(
            mean_mae=('mae', 'mean'),
            std_mae=('mae', 'std'),
            mean_delta_vs_m2_lags=('delta_vs_m2_lags', 'mean'),
            mean_improvement_vs_m2_lags=('improvement_vs_m2_lags', 'mean'),
            folds_better_than_m2_lags=('improved_vs_m2_lags', 'sum'),
            folds=('fold', 'nunique'),
            n_features=('n_features', 'max'),
        )
        .sort_values('mean_mae')
    )
    return with_base, summary


def data_description(nrows: int | None, min_date_id: int | None) -> str:
    if min_date_id is None:
        return 'full training file' if nrows is None else f'{nrows:,}'
    if nrows is None:
        return f'rows with `date_id >= {min_date_id}`'
    return f'first {nrows:,} rows with `date_id >= {min_date_id}`'


def write_report(
    results: pd.DataFrame,
    summary: pd.DataFrame,
    nrows: int | None,
    min_date_id: int | None,
) -> Path:
    report_path = REPORT_DIR / 'milestone4_quant_refinements_report.md'
    fold_table = results.pivot(index='fold', columns='model', values='mae').reset_index()
    compact = summary[
        [
            'model',
            'features',
            'mean_mae',
            'mean_delta_vs_m2_lags',
            'folds_better_than_m2_lags',
            'folds',
            'n_features',
        ]
    ]
    report = f'''# Milestone 4: Quant Refinements

## Setup

- Data rows loaded: {data_description(nrows, min_date_id)}
- Split: same three expanding-window folds by `date_id`
- Metric: mean absolute error
- Baseline: `lgbm_m2_lags`, the selected Milestone 3 model

## Tested Ideas

- `zero_sum_postprocess`: subtract the cross-sectional mean prediction for each `date_id, seconds_in_bucket`.
- `regime`: encode auction information regimes around near/far-price availability and the final minute.
- `cross_section`: compare each stock's state to the market cross-section at the same second.

These use only contemporaneously observable features, not target leakage.

## Summary

{dataframe_to_markdown(compact)}

Negative `mean_delta_vs_m2_lags` is better than the Milestone 3 baseline.

## Fold MAE

{dataframe_to_markdown(fold_table)}

## Decision Notes

- Prefer additions that improve mean MAE and at least 2 of 3 folds.
- Treat tiny deltas as inconclusive unless they survive the final holdout.
- The example test CSV should remain a plumbing check only; these results come from labeled training-date validation.
'''
    report_path.write_text(report)
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nrows', type=int, default=None, help='Rows to load. Omit for full training file.')
    parser.add_argument('--min-date-id', type=int, default=None, help='Load only rows with date_id >= this value.')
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

    if args.min_date_id is None:
        df = load_data(args.nrows)
    else:
        df = load_data_since(args.min_date_id, args.nrows)

    df = add_milestone2_features(df)
    df, lag_features = add_lagged_features(df)
    df = add_regime_features(df)
    df = add_cross_section_features(df)
    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={df.date_id.nunique()}', flush=True)

    folds = make_expanding_folds(df['date_id'].unique())
    all_rows = []
    for fold in folds:
        print(
            f"Running fold {fold['fold']}: "
            f"train {fold['train_date_min']}..{fold['train_date_max']}, "
            f"valid {fold['valid_date_min']}..{fold['valid_date_max']}",
            flush=True,
        )
        all_rows.extend(run_fold(df, fold, lgbm_params, lag_features))

    results = pd.DataFrame(all_rows)
    results, summary = summarize(results)

    results.to_csv(REPORT_DIR / 'milestone4_quant_refinements_fold_results.csv', index=False)
    summary.to_csv(REPORT_DIR / 'milestone4_quant_refinements_summary.csv', index=False)
    report_path = write_report(results, summary, args.nrows, args.min_date_id)

    print(summary, flush=True)
    print(f'wrote={report_path}', flush=True)


if __name__ == '__main__':
    main()
