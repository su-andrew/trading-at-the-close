from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data' / 'raw' / 'train.csv'
REPORT_DIR = ROOT / 'reports' / 'milestone1'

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

RIDGE_FEATURES = [
    'seconds_in_bucket',
    'imbalance_size',
    'imbalance_buy_sell_flag',
    'reference_price',
    'matched_size',
    'bid_price',
    'bid_size',
    'ask_price',
    'ask_size',
    'wap',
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


def mae(y_true, pred) -> float:
    return mean_absolute_error(y_true, pred)


def relative_improvement(zero_mae: float, model_mae: float) -> float:
    return (zero_mae - model_mae) / zero_mae


def fit_predict_zero(train_df: pd.DataFrame, valid_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    return np.zeros(len(valid_df))


def fit_predict_ridge(train_df: pd.DataFrame, valid_df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    model = make_pipeline(
        SimpleImputer(strategy='median'),
        StandardScaler(),
        Ridge(alpha=10.0),
    )
    model.fit(train_df[feature_cols], train_df['target'])
    return model.predict(valid_df[feature_cols])


def fit_predict_lgbm_raw(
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


def run_fold(df: pd.DataFrame, fold: dict, lgbm_params: dict) -> tuple[list[dict], dict[str, np.ndarray]]:
    train_df = df[df['date_id'].isin(fold['train_dates'])].copy()
    valid_df = df[df['date_id'].isin(fold['valid_dates'])].copy()
    y_valid = valid_df['target']

    model_specs = [
        ('zero', 'none', [], lambda tr, va, cols: fit_predict_zero(tr, va, cols)),
        ('ridge_basic', 'basic_raw', RIDGE_FEATURES, lambda tr, va, cols: fit_predict_ridge(tr, va, cols)),
        ('lgbm_raw', 'raw', RAW_FEATURES, lambda tr, va, cols: fit_predict_lgbm_raw(tr, va, cols, lgbm_params)),
    ]

    rows = []
    predictions = {}
    zero_mae = None

    for model_name, feature_name, feature_cols, predict_fn in model_specs:
        pred = predict_fn(train_df, valid_df, feature_cols)
        predictions[model_name] = pred
        score = mae(y_valid, pred)
        if model_name == 'zero':
            zero_mae = score

        rows.append(
            {
                'fold': fold['fold'],
                'model': model_name,
                'features': feature_name,
                'mae': score,
                'train_dates': f"{fold['train_date_min']}..{fold['train_date_max']}",
                'valid_dates': f"{fold['valid_date_min']}..{fold['valid_date_max']}",
                'train_rows': len(train_df),
                'valid_rows': len(valid_df),
            }
        )

    assert zero_mae is not None
    for row in rows:
        row['zero_mae'] = zero_mae
        row['improvement_vs_zero'] = zero_mae - row['mae']
        row['relative_improvement_vs_zero'] = relative_improvement(zero_mae, row['mae'])

    return rows, {
        'valid_df': valid_df,
        **predictions,
    }


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    return (
        results.groupby(['model', 'features'], as_index=False)
        .agg(
            mean_mae=('mae', 'mean'),
            std_mae=('mae', 'std'),
            mean_improvement_vs_zero=('improvement_vs_zero', 'mean'),
            mean_relative_improvement_vs_zero=('relative_improvement_vs_zero', 'mean'),
            folds=('fold', 'nunique'),
        )
        .sort_values('mean_mae')
    )


def by_seconds_for_final_fold(final_payload: dict[str, np.ndarray]) -> pd.DataFrame:
    valid_df = final_payload['valid_df'][['seconds_in_bucket', 'target']].copy()
    output = None
    for model_name in ['zero', 'ridge_basic', 'lgbm_raw']:
        cur = valid_df.copy()
        cur['pred'] = final_payload[model_name]
        cur['abs_error'] = (cur['target'] - cur['pred']).abs()
        cur = cur.groupby('seconds_in_bucket')['abs_error'].mean().rename(model_name).reset_index()
        output = cur if output is None else output.merge(cur, on='seconds_in_bucket', how='outer')
    return output


def write_report(results: pd.DataFrame, summary: pd.DataFrame, by_seconds: pd.DataFrame, nrows: int | None) -> Path:
    report_path = REPORT_DIR / 'milestone1_report.md'
    best = summary.iloc[0]
    zero = summary.loc[summary['model'] == 'zero'].iloc[0]

    fold_lines = results.pivot(index='fold', columns='model', values='mae').reset_index()
    fold_md = dataframe_to_markdown(fold_lines)
    summary_md = dataframe_to_markdown(summary.assign(
        mean_relative_improvement_vs_zero=lambda d: d['mean_relative_improvement_vs_zero'] * 100
    ))
    by_seconds_md = dataframe_to_markdown(by_seconds)

    report = f'''# Milestone 1: Validation and Baselines

## Setup

- Data rows loaded: {'full training file' if nrows is None else f'{nrows:,}'}
- Split: three expanding-window folds by `date_id`
- Metric: mean absolute error
- Models: zero prediction, Ridge on basic raw features, LightGBM on raw features

## Summary

{summary_md}

The best mean validation MAE in this run is `{best['mean_mae']:.6f}` from `{best['model']}`.
The zero baseline mean MAE is `{zero['mean_mae']:.6f}`.

## Fold MAE

{fold_md}

## Final-Fold MAE by Seconds in Bucket

{by_seconds_md}

## Interpretation Notes

- Expanding-window validation is used because this is a time-series forecasting task; random row splits would mix future and past market states.
- The final 5% of dates is intentionally untouched by the fold specs and can be reserved for later final checks.
- A model is more credible if it improves over zero across folds, not only on average.
- MAE by `seconds_in_bucket` should be inspected because prediction difficulty changes during the auction window.
'''
    report_path.write_text(report)
    return report_path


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

    df = load_data(args.nrows)
    print(f'rows={len(df):,} dates={df.date_id.min()}..{df.date_id.max()} unique_dates={df.date_id.nunique()}')

    folds = make_expanding_folds(df['date_id'].unique())
    print(
        pd.DataFrame(
            [
                {
                    'fold': f['fold'],
                    'train_dates': f"{f['train_date_min']}..{f['train_date_max']}",
                    'valid_dates': f"{f['valid_date_min']}..{f['valid_date_max']}",
                    'n_train_dates': len(f['train_dates']),
                    'n_valid_dates': len(f['valid_dates']),
                }
                for f in folds
            ]
        )
    )

    all_rows = []
    final_payload = None
    for fold in folds:
        print(
            f"Running fold {fold['fold']}: "
            f"train {fold['train_date_min']}..{fold['train_date_max']}, "
            f"valid {fold['valid_date_min']}..{fold['valid_date_max']}"
        )
        rows, payload = run_fold(df, fold, lgbm_params)
        all_rows.extend(rows)
        final_payload = payload

    results = pd.DataFrame(all_rows)
    summary = summarize(results)
    assert final_payload is not None
    by_seconds = by_seconds_for_final_fold(final_payload)

    results.to_csv(REPORT_DIR / 'milestone1_fold_results.csv', index=False)
    summary.to_csv(REPORT_DIR / 'milestone1_summary.csv', index=False)
    by_seconds.to_csv(REPORT_DIR / 'milestone1_mae_by_seconds_final_fold.csv', index=False)
    report_path = write_report(results, summary, by_seconds, args.nrows)

    print(summary)
    print(f'wrote={report_path}')


if __name__ == '__main__':
    main()
