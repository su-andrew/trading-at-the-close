from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data' / 'raw' / 'train.csv'
REPORT_DIR = ROOT / 'reports' / 'milestone2'


def summarize_bins(df: pd.DataFrame, feature: str, bin_col: str) -> pd.DataFrame:
    return (
        df.groupby(bin_col, observed=True)['target']
        .agg(mean='mean', median='median', std='std', count='count')
        .reset_index()
        .rename(columns={bin_col: 'bin'})
        .assign(feature=feature)
        [['feature', 'bin', 'mean', 'median', 'std', 'count']]
    )


def compact_row(feature: str, summary: pd.DataFrame) -> dict:
    means = summary['mean']
    return {
        'feature': feature,
        'low_bin_mean': means.iloc[0],
        'high_bin_mean': means.iloc[-1],
        'high_minus_low': means.iloc[-1] - means.iloc[0],
        'mean_range': means.max() - means.min(),
        'max_abs_bin_mean': means.abs().max(),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cols = [
        'seconds_in_bucket',
        'imbalance_size',
        'imbalance_buy_sell_flag',
        'matched_size',
        'near_price',
        'far_price',
        'reference_price',
        'bid_size',
        'ask_size',
        'bid_price',
        'ask_price',
        'target',
    ]
    df = pd.read_csv(TRAIN_PATH, usecols=cols).dropna(subset=['target']).copy()
    eps = 1e-9

    summaries = []
    compact = []

    df['signed_auction_imbalance'] = df['imbalance_size'] * df['imbalance_buy_sell_flag']
    df['normalized_auction_imbalance'] = (
        df['signed_auction_imbalance'] / (df['matched_size'] + df['imbalance_size'] + eps)
    )
    df['auction_bin'] = pd.qcut(df['normalized_auction_imbalance'], q=10, duplicates='drop')
    auction = summarize_bins(df, 'normalized_auction_imbalance', 'auction_bin')
    summaries.append(auction)
    compact.append(compact_row('normalized_auction_imbalance', auction))

    near = df[df['near_price'].notna()].copy()
    near['near_vs_reference'] = near['near_price'] - near['reference_price']
    near['near_bin'] = pd.qcut(near['near_vs_reference'], q=10, duplicates='drop')
    near_summary = summarize_bins(near, 'near_vs_reference', 'near_bin')
    summaries.append(near_summary)
    compact.append(compact_row('near_vs_reference', near_summary))

    far = df[df['far_price'].notna()].copy()
    far['far_vs_reference'] = far['far_price'] - far['reference_price']
    far['far_bin'] = pd.qcut(far['far_vs_reference'], q=10, duplicates='drop')
    far_summary = summarize_bins(far, 'far_vs_reference', 'far_bin')
    summaries.append(far_summary)
    compact.append(compact_row('far_vs_reference', far_summary))

    df['book_imbalance'] = (df['bid_size'] - df['ask_size']) / (df['bid_size'] + df['ask_size'] + eps)
    df['book_bin'] = pd.qcut(df['book_imbalance'], q=10, duplicates='drop')
    book = summarize_bins(df, 'book_imbalance', 'book_bin')
    summaries.append(book)
    compact.append(compact_row('book_imbalance', book))

    all_summaries = pd.concat(summaries, ignore_index=True)
    compact_summary = pd.DataFrame(compact)

    all_summaries.to_csv(REPORT_DIR / 'intuition_bin_summaries.csv', index=False)
    compact_summary.to_csv(REPORT_DIR / 'intuition_compact_summary.csv', index=False)

    print(compact_summary.to_string(index=False))
    print(f'wrote={REPORT_DIR / "intuition_bin_summaries.csv"}')
    print(f'wrote={REPORT_DIR / "intuition_compact_summary.csv"}')


if __name__ == '__main__':
    main()
