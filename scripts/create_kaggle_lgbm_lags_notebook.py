from __future__ import annotations

import copy
import json
from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DIR = ROOT / "kaggle" / "optiver-lgbm-lags"
SOURCE_METADATA = ROOT / "kaggle" / "optiver-andrew-su" / "kernel-metadata.json"
NOTEBOOK_PATH = KAGGLE_DIR / "optiver-lgbm-lags.ipynb"
METADATA_PATH = KAGGLE_DIR / "kernel-metadata.json"


def code_cell(source: str):
    return nbf.v4.new_code_cell(source.strip() + "\n")


def markdown_cell(source: str):
    return nbf.v4.new_markdown_cell(source.strip() + "\n")


def main() -> None:
    metadata = json.loads(SOURCE_METADATA.read_text())
    metadata.update(
        {
            "id": "andrewsu2006/optiver-lgbm-lags",
            "title": "Optiver LGBM Lags",
            "code_file": "optiver-lgbm-lags.ipynb",
        }
    )
    # id_no belongs to the copied kernel and should not be reused for a new slug.
    metadata.pop("id_no", None)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n")

    nb = nbf.v4.new_notebook()
    nb.metadata = copy.deepcopy(
        {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        }
    )

    nb.cells = [
        markdown_cell(
            """
# Optiver LGBM With Quant Refinements

This notebook trains the selected local-validation model on the full training set, then uses the competition `iter_test()` API to submit one prediction batch at a time.

Feature groups:

- economic auction and order-book features
- observable lagged changes within each stock/day
- auction-regime indicators
- cross-sectional deviations at the same auction second
- zero-sum postprocessing within each prediction batch
"""
        ),
        code_cell(
            """
from pathlib import Path
import gc
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path.cwd()
for candidate in [Path.cwd(), *Path.cwd().parents]:
    if (candidate / "optiver2023").exists():
        REPO_ROOT = candidate
        sys.path.insert(0, str(candidate))
        break

import optiver2023
"""
        ),
        code_cell(
            """
RAW_FEATURES = [
    "stock_id",
    "date_id",
    "seconds_in_bucket",
    "imbalance_size",
    "imbalance_buy_sell_flag",
    "reference_price",
    "matched_size",
    "far_price",
    "near_price",
    "bid_price",
    "bid_size",
    "ask_price",
    "ask_size",
    "wap",
]

AUCTION_IMBALANCE_FEATURES = [
    "signed_auction_imbalance",
    "normalized_auction_imbalance",
]

RELATIVE_PRICE_FEATURES = [
    "wap_vs_reference",
    "near_vs_reference",
    "far_vs_reference",
    "near_vs_wap",
    "far_vs_wap",
    "near_price_missing",
    "far_price_missing",
    "is_after_5min",
]

BOOK_LIQUIDITY_FEATURES = [
    "mid_price",
    "spread",
    "relative_spread",
    "depth",
    "book_imbalance",
]

ALL_M2_FEATURES = (
    RAW_FEATURES
    + AUCTION_IMBALANCE_FEATURES
    + RELATIVE_PRICE_FEATURES
    + BOOK_LIQUIDITY_FEATURES
)

LAG_BASE_COLUMNS = [
    "wap",
    "spread",
    "signed_auction_imbalance",
    "normalized_auction_imbalance",
    "book_imbalance",
    "depth",
]

LAGS = [1, 3, 6]
LAG_FEATURES = [f"{col}_diff_{lag}" for lag in LAGS for col in LAG_BASE_COLUMNS]

REGIME_FEATURES = [
    "is_pre_near_far",
    "is_near_far_visible",
    "is_final_minute",
    "seconds_to_close",
    "bucket_progress",
    "seconds_since_near_far",
]

CROSS_SECTION_BASE_COLUMNS = [
    "wap",
    "spread",
    "relative_spread",
    "depth",
    "book_imbalance",
    "normalized_auction_imbalance",
    "wap_vs_reference",
    "near_vs_reference",
    "far_vs_reference",
]

CROSS_SECTION_FEATURES = [
    f"{col}_cs_diff" for col in CROSS_SECTION_BASE_COLUMNS
] + [
    f"{col}_cs_zscore" for col in CROSS_SECTION_BASE_COLUMNS
]

FEATURE_COLUMNS = ALL_M2_FEATURES + LAG_FEATURES + REGIME_FEATURES + CROSS_SECTION_FEATURES
"""
        ),
        code_cell(
            """
def find_data_dir() -> Path:
    candidates = [
        Path("/kaggle/input/optiver-trading-at-the-close"),
        Path("/kaggle/input/competitions/optiver-trading-at-the-close"),
        REPO_ROOT / "data" / "raw",
        Path("data/raw"),
        Path("."),
    ]
    for path in candidates:
        if (path / "train.csv").exists():
            return path
    raise FileNotFoundError("Could not find train.csv in the expected Kaggle input paths.")


def optional_int_env(name: str, default: int | None) -> int | None:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip().lower()
    if value in {"", "none", "all", "0"}:
        return None
    return int(value)


def add_milestone2_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    eps = 1e-9

    df["signed_auction_imbalance"] = df["imbalance_size"] * df["imbalance_buy_sell_flag"]
    df["normalized_auction_imbalance"] = (
        df["signed_auction_imbalance"] / (df["matched_size"] + df["imbalance_size"] + eps)
    )

    df["wap_vs_reference"] = df["wap"] - df["reference_price"]
    df["near_vs_reference"] = df["near_price"] - df["reference_price"]
    df["far_vs_reference"] = df["far_price"] - df["reference_price"]
    df["near_vs_wap"] = df["near_price"] - df["wap"]
    df["far_vs_wap"] = df["far_price"] - df["wap"]
    df["near_price_missing"] = df["near_price"].isna().astype("int8")
    df["far_price_missing"] = df["far_price"].isna().astype("int8")
    df["is_after_5min"] = (df["seconds_in_bucket"] >= 300).astype("int8")

    df["mid_price"] = (df["ask_price"] + df["bid_price"]) / 2
    df["spread"] = df["ask_price"] - df["bid_price"]
    df["relative_spread"] = df["spread"] / (df["mid_price"] + eps)
    df["depth"] = df["bid_size"] + df["ask_size"]
    df["book_imbalance"] = (df["bid_size"] - df["ask_size"]) / (df["bid_size"] + df["ask_size"] + eps)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def add_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["stock_id", "date_id", "seconds_in_bucket"]).copy()
    group = df.groupby(["stock_id", "date_id"], sort=False)

    for lag in LAGS:
        for col in LAG_BASE_COLUMNS:
            df[f"{col}_diff_{lag}"] = group[col].diff(lag)

    return df


def add_regime_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    seconds = df["seconds_in_bucket"]
    df["is_pre_near_far"] = (seconds < 300).astype("int8")
    df["is_near_far_visible"] = (seconds >= 300).astype("int8")
    df["is_final_minute"] = (seconds >= 480).astype("int8")
    df["seconds_to_close"] = 540 - seconds
    df["bucket_progress"] = seconds / 540
    df["seconds_since_near_far"] = (seconds - 300).clip(lower=0)
    return df


def add_cross_section_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    group = df.groupby(["date_id", "seconds_in_bucket"], sort=False)

    for col in CROSS_SECTION_BASE_COLUMNS:
        mean = group[col].transform("mean")
        std = group[col].transform("std")
        df[f"{col}_cs_diff"] = df[col] - mean
        df[f"{col}_cs_zscore"] = df[f"{col}_cs_diff"] / (std + 1e-9)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_milestone2_features(df)
    df = add_lagged_features(df)
    df = add_regime_features(df)
    df = add_cross_section_features(df)
    return df


def add_lagged_features_from_recent_batches(
    current: pd.DataFrame,
    recent_batches: list[pd.DataFrame],
) -> pd.DataFrame:
    current = current.copy()
    for lag in LAGS:
        if len(recent_batches) < lag:
            for col in LAG_BASE_COLUMNS:
                current[f"{col}_diff_{lag}"] = np.nan
            continue

        prior = recent_batches[-lag]
        prior = prior[["stock_id", "date_id"] + LAG_BASE_COLUMNS].rename(
            columns={col: f"{col}_lag_{lag}" for col in LAG_BASE_COLUMNS}
        )
        current = current.merge(prior, on=["stock_id", "date_id"], how="left")
        for col in LAG_BASE_COLUMNS:
            current[f"{col}_diff_{lag}"] = current[col] - current[f"{col}_lag_{lag}"]
            current.drop(columns=f"{col}_lag_{lag}", inplace=True)

    return current


def make_inference_features(
    test: pd.DataFrame,
    recent_batches: list[pd.DataFrame],
) -> pd.DataFrame:
    current = add_milestone2_features(test)
    current = add_regime_features(current)
    current = add_cross_section_features(current)
    current = add_lagged_features_from_recent_batches(current, recent_batches)
    return current
"""
        ),
        markdown_cell(
            """
## Train

The model uses the best local final-holdout feature set: raw features, Milestone 2 economic features, observable lagged changes, auction-regime features, and cross-sectional deviations.
"""
        ),
        code_cell(
            """
DATA_DIR = find_data_dir()
print(f"Using data directory: {DATA_DIR}")

RUNNING_ON_KAGGLE = Path("/kaggle/input").exists()
TRAIN_NROWS = optional_int_env("TRAIN_NROWS", None if RUNNING_ON_KAGGLE else 200_000)
N_ESTIMATORS = optional_int_env("LGBM_N_ESTIMATORS", 200 if RUNNING_ON_KAGGLE else 50)
print(f"TRAIN_NROWS={TRAIN_NROWS} N_ESTIMATORS={N_ESTIMATORS}")

usecols = sorted(set(RAW_FEATURES + ["target"]))
train = pd.read_csv(DATA_DIR / "train.csv", usecols=usecols, nrows=TRAIN_NROWS)
missing_target = train["target"].isna().sum()
if missing_target:
    print(f"Dropping {missing_target:,} rows with missing target")
    train = train.dropna(subset=["target"]).copy()

train = make_features(train)
fill_values = train[FEATURE_COLUMNS].median(numeric_only=True)

X_train = train[FEATURE_COLUMNS].fillna(fill_values)
y_train = train["target"]

model = lgb.LGBMRegressor(
    objective="regression",
    n_estimators=N_ESTIMATORS,
    learning_rate=0.05,
    num_leaves=31,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=4,
    verbosity=-1,
)
model.fit(X_train, y_train)

print(f"trained_rows={len(X_train):,} n_features={len(FEATURE_COLUMNS)}")

del X_train, y_train, train
gc.collect()
"""
        ),
        markdown_cell(
            """
## Predict With The Competition API

Lagged features are rebuilt from accumulated test batches, so each row can use earlier observable rows for the same stock and day. Cross-sectional features use the current prediction batch at the same second. No target values are used at inference.
"""
        ),
        code_cell(
            """
env = optiver2023.make_env()
iter_test = env.iter_test()

recent_batches = []

for counter, (test, revealed_targets, sample_prediction) in enumerate(iter_test):
    test = test.copy()
    current_features = make_inference_features(test, recent_batches)
    recent_batches.append(current_features[["stock_id", "date_id"] + LAG_BASE_COLUMNS].copy())
    if len(recent_batches) > max(LAGS):
        recent_batches = recent_batches[-max(LAGS):]

    current = current_features.set_index("row_id").loc[sample_prediction["row_id"], FEATURE_COLUMNS]
    current = current.fillna(fill_values)

    pred = model.predict(current)
    pred = pred - pred.mean()
    sample_prediction["target"] = pred
    env.predict(sample_prediction)

    if counter == 0:
        print(test.head(3))
        print(sample_prediction.head(3))
"""
        ),
    ]

    nbf.write(nb, NOTEBOOK_PATH)
    print(f"wrote {NOTEBOOK_PATH}")
    print(f"wrote {METADATA_PATH}")


if __name__ == "__main__":
    main()
