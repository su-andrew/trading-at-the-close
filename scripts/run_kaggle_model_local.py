from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "raw" / "train.csv"
sys.path.insert(0, str(ROOT))

import optiver2023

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


def train_model(nrows: int | None, n_estimators: int) -> tuple[lgb.LGBMRegressor, pd.Series]:
    usecols = sorted(set(RAW_FEATURES + ["target"]))
    train = pd.read_csv(TRAIN_PATH, usecols=usecols, nrows=nrows)
    missing_target = train["target"].isna().sum()
    if missing_target:
        print(f"Dropping {missing_target:,} rows with missing target")
        train = train.dropna(subset=["target"]).copy()

    train = make_features(train)
    fill_values = train[FEATURE_COLUMNS].median(numeric_only=True)
    x_train = train[FEATURE_COLUMNS].fillna(fill_values)
    y_train = train["target"]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(x_train, y_train)
    print(f"trained_rows={len(x_train):,} n_features={len(FEATURE_COLUMNS)}")

    del x_train, y_train, train
    gc.collect()
    return model, fill_values


def run_local_submission(model: lgb.LGBMRegressor, fill_values: pd.Series) -> pd.DataFrame:
    env = optiver2023.make_env()
    iter_test = env.iter_test()
    recent_batches = []
    batches = 0

    for test, revealed_targets, sample_prediction in iter_test:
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
        batches += 1

    submission = pd.read_csv(ROOT / "submission.csv")
    print(f"local_batches={batches} submission_shape={submission.shape}")
    print(submission.head())
    return submission


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nrows", type=int, default=200_000)
    parser.add_argument("--n-estimators", type=int, default=50)
    args = parser.parse_args()

    model, fill_values = train_model(args.nrows, args.n_estimators)
    submission = run_local_submission(model, fill_values)

    if submission["target"].isna().any():
        raise RuntimeError("Local submission contains NaN predictions.")
    if len(submission) != 33_000:
        raise RuntimeError(f"Expected 33,000 local rows, got {len(submission):,}.")


if __name__ == "__main__":
    main()
