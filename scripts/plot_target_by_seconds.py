from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / 'data' / 'raw' / 'train.csv'
FIGURE_PATH = ROOT / 'figures' / 'target_by_seconds_in_bucket.png'


def main() -> None:
    df = pd.read_csv(TRAIN_PATH, usecols=['seconds_in_bucket', 'target'])

    target_by_seconds = (
        df.groupby('seconds_in_bucket')['target']
        .agg(mean='mean', std='std', count='count')
        .reset_index()
        .sort_values('seconds_in_bucket')
    )

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(
        target_by_seconds['seconds_in_bucket'],
        target_by_seconds['mean'],
        marker='o',
        linewidth=1.8,
    )
    axes[0].axhline(0, color='black', linewidth=0.8, alpha=0.6)
    axes[0].set_ylabel('Mean target')
    axes[0].set_title('Target Mean by Seconds in Bucket')
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(
        target_by_seconds['seconds_in_bucket'],
        target_by_seconds['std'],
        marker='o',
        color='tab:orange',
        linewidth=1.8,
    )
    axes[1].set_xlabel('Seconds in bucket')
    axes[1].set_ylabel('Target std')
    axes[1].set_title('Target Standard Deviation by Seconds in Bucket')
    axes[1].grid(True, alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=160)

    print(target_by_seconds.to_string(index=False))
    print(f'saved={FIGURE_PATH}')


if __name__ == '__main__':
    main()
