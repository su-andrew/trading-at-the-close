from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data' / 'raw' / 'train.csv'

FEATURE_COLUMNS = [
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


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['bid_ask_spread'] = df['ask_price'] - df['bid_price']
    df['mid_price'] = (df['ask_price'] + df['bid_price']) / 2
    df['wap_mid_diff'] = df['wap'] - df['mid_price']
    df['size_imbalance'] = (df['bid_size'] - df['ask_size']) / (df['bid_size'] + df['ask_size'])
    df['auction_imbalance'] = df['imbalance_size'] / (df['matched_size'] + df['imbalance_size'])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def load_train(nrows: int | None) -> pd.DataFrame:
    usecols = FEATURE_COLUMNS + ['target']
    return pd.read_csv(TRAIN_PATH, usecols=usecols, nrows=nrows)


def time_split(df: pd.DataFrame, valid_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    date_ids = np.sort(df['date_id'].unique())
    if valid_days >= len(date_ids):
        raise ValueError(f'valid_days={valid_days} leaves no training dates.')
    valid_start = date_ids[-valid_days]
    train = df[df['date_id'] < valid_start].copy()
    valid = df[df['date_id'] >= valid_start].copy()
    return train, valid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--nrows', type=int, default=None, help='Optional row limit for a quick smoke run.')
    parser.add_argument('--valid-days', type=int, default=45, help='Number of final date_id values to validate on.')
    parser.add_argument('--num-boost-round', type=int, default=800)
    parser.add_argument('--early-stopping-rounds', type=int, default=50)
    args = parser.parse_args()

    df = add_basic_features(load_train(args.nrows))
    train, valid = time_split(df, args.valid_days)

    feature_cols = [col for col in df.columns if col != 'target']
    x_train = train[feature_cols]
    y_train = train['target']
    x_valid = valid[feature_cols]
    y_valid = valid['target']

    zero_mae = mean_absolute_error(y_valid, np.zeros(len(y_valid)))
    print(f'train_rows={len(train):,}')
    print(f'valid_rows={len(valid):,}')
    print(f'train_dates={train.date_id.min()}..{train.date_id.max()}')
    print(f'valid_dates={valid.date_id.min()}..{valid.date_id.max()}')
    print(f'zero_mae={zero_mae:.6f}')

    model = lgb.LGBMRegressor(
        objective='mae',
        n_estimators=args.num_boost_round,
        learning_rate=0.05,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_valid, y_valid)],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(args.early_stopping_rounds), lgb.log_evaluation(50)],
    )

    pred = model.predict(x_valid, num_iteration=model.best_iteration_)
    lgb_mae = mean_absolute_error(y_valid, pred)
    print(f'lgb_mae={lgb_mae:.6f}')
    print(f'improvement_vs_zero={zero_mae - lgb_mae:.6f}')
    print(f'best_iteration={model.best_iteration_}')


if __name__ == '__main__':
    main()
