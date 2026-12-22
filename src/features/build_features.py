# src/features/build_features.py

"""

STEP 4: HISTORICAL FEATURE ENGINEERING

 

Inputs:

    data/processed/train_full.parquet

    data/processed/val_full.parquet

    data/processed/test_full.parquet

 

Outputs:

    data/processed/X_train_fe.parquet

    data/processed/X_val_fe.parquet

    data/processed/X_test_fe.parquet

    outputs/models/fe_artifacts.pkl

 

Feature groups:

    1. Current-transaction transformations.

    2. Past-only velocity features.

    3. Past-only frequency features.

    4. Past-only UID amount profiles.

 

Historical processing rules:

    - Transactions are processed chronologically.

    - Equal timestamps follow existing row order.

    - Current transactions do not contribute to their own history.

    - Fraud labels are not used to calculate features.

    - Validation and test history update continuously.

 

Important:

    UID is an approximate grouping key, not a verified customer ID.

"""

 

from pathlib import Path

import pickle

 

import numpy as np

import pandas as pd

 

 

# ============================================================

# CONFIGURATION

# ============================================================

 

# Find the project root from this script's location.

# This works even when the terminal is in another folder.

ROOT = Path(__file__).resolve().parents[2]

 

PROCESSED_DIR = ROOT / "data" / "processed"

MODELS_DIR = ROOT / "outputs" / "models"

 

MODELS_DIR.mkdir(parents=True, exist_ok=True)

 

SPLITS = ["train", "val", "test"]

 

WINDOWS = {

    "1h": 3600,

    "24h": 86400,

    "7d": 7 * 86400,

}

 

FREQ_COLS = [

    "card1",

    "addr1",

    "P_emaildomain",

    "DeviceInfo",

    "uid",

]

 

MISSING_SENTINEL = -999.0

 

BASIC_FEATURES = [

    "hour",

    "dow",

    "amt_log",

    "amt_cents",

    "D1n",

]

 

VELOCITY_FEATURES = [

    "uid_cnt_1h",

    "uid_cnt_24h",

    "uid_sum_24h",

    "uid_cnt_7d",

    "uid_sum_7d",

    "uid_amt_vs_avg_24h",

    "uid_secs_since_last",

]

 

HISTORICAL_FEATURES = [

    "card1_freq",

    "addr1_freq",

    "P_emaildomain_freq",

    "DeviceInfo_freq",

    "uid_freq",

    "uid_amt_mean",

    "uid_amt_std",

    "amt_vs_uid_mean",

]

 

NEVER_FEATURES = {

    "isFraud",

    "TransactionID",

    "TransactionDT",

    "uid",

    "split",

    "day",

    "day_bin",

}

 

 

# ============================================================

# COMMON CHECKS

# ============================================================

 

def validate_history_inputs(df):

    """Check the columns needed for historical calculations."""

    required = {"uid", "TransactionDT", "TransactionAmt"}

 

    missing = required.difference(df.columns)

 

    if missing:

        raise ValueError(

            f"Required historical columns are missing: {sorted(missing)}"

        )

 

    if len(df) == 0:

        raise ValueError("The input DataFrame is empty.")

 

    if df["uid"].isna().any():

        raise ValueError("UID contains missing values.")

 

    if not df["TransactionDT"].is_monotonic_increasing:

        raise ValueError(

            "Transactions must be in chronological order."

        )

 

    timestamps = df["TransactionDT"].to_numpy(dtype=np.float64)

    amounts = df["TransactionAmt"].to_numpy(dtype=np.float64)

 

    if not np.isfinite(timestamps).all():

        raise ValueError("TransactionDT contains invalid values.")

 

    if not np.equal(timestamps, np.floor(timestamps)).all():

        raise ValueError(

            "This implementation expects integer-second timestamps."

        )

 

    if not np.isfinite(amounts).all():

        raise ValueError("TransactionAmt contains invalid values.")

 

    if (amounts < 0).any():

        raise ValueError(

            "This implementation expects non-negative amounts."

        )

 

 

# ============================================================

# 4-1: LOAD EXISTING SPLITS

# ============================================================

 

def load_splits():

    """

    Load the existing splits without changing their row order.

 

    Validation transactions can use earlier training activity.

    Test transactions can use earlier training and validation activity.

 

    This represents continuous transaction-history updates.

    Fraud labels are not used for those updates.

    """

    print("\n" + "=" * 60)

    print("STEP 4-1: Loading existing splits")

    print("=" * 60)

 

    parts = []

 

    keep_exact = {

        "TransactionID",

        "TransactionDT",

        "TransactionAmt",

        "D1",

        "card1",

        "addr1",

        "isFraud",

    }

 

    required = {

        "TransactionID",

        "TransactionDT",

        "TransactionAmt",

        "D1",

        "card1",

        "addr1",

        "P_emaildomain",

        "DeviceInfo",

        "isFraud",

    }

 

    expected_columns = None

 

    for name in SPLITS:

        path = PROCESSED_DIR / f"{name}_full.parquet"

 

        if not path.exists():

            raise FileNotFoundError(

                f"Missing input: {path}\n"

                "Complete Step 3 before running this script."

            )

 

        part = pd.read_parquet(path)

 

        missing = required.difference(part.columns)

 

        if missing:

            raise ValueError(

                f"{name} is missing required columns: {sorted(missing)}"

            )

 

        if expected_columns is None:

            expected_columns = part.columns.tolist()

        elif part.columns.tolist() != expected_columns:

            raise ValueError(

                "Train, validation and test schemas do not match."

            )

 

        if not part["TransactionDT"].is_monotonic_increasing:

            raise ValueError(

                f"{name} is not in chronological order."

            )

 

        # Reduce memory for non-critical float64 columns.

        float_cols = [

            col

            for col in part.select_dtypes(include=["float64"]).columns

            if col not in keep_exact

        ]

 

        if float_cols:

            part = part.astype(

                {col: "float32" for col in float_cols}

            )

 

        # Add split metadata without repeatedly inserting columns.

        split_column = pd.DataFrame(

            {"split": name},

            index=part.index,

        )

 

        part = pd.concat([part, split_column], axis=1)

 

        print(f"{name:5s}: {part.shape}")

        parts.append(part)

 

    df = pd.concat(parts, ignore_index=True)

    del parts

 

    if not df["TransactionDT"].is_monotonic_increasing:

        raise ValueError(

            "Combined splits are not chronological. "

            "Check Step 3 split boundaries."

        )

 

    if not df["TransactionID"].is_unique:

        raise ValueError("TransactionID must be unique.")

 

    print(f"Combined shape: {df.shape}")

 

    return df

 

 

# ============================================================

# 4-2: BASIC FEATURES AND APPROXIMATE UID

# ============================================================

 

def add_basic_features(df):

    """

    These transformations need only the current transaction.

 

    hour and dow:

        Relative daily and weekly cycles.

        They are not verified real clock hours or named weekdays.

 

    D1n:

        Relative transaction day minus D1.

        Used as an approximate stable reference for UID grouping.

 

    UID:

        card1 + addr1 + D1n.

        This is an approximation and may have collisions.

    """

    print("\n" + "=" * 60)

    print("STEP 4-2: Basic features and approximate UID")

    print("=" * 60)

 

    dt = df["TransactionDT"].to_numpy(dtype=np.int64)

    amounts = df["TransactionAmt"].to_numpy(dtype=np.float64)

 

    if not np.isfinite(amounts).all() or (amounts < 0).any():

        raise ValueError("Invalid transaction amounts.")

 

    day = dt // 86400

 

    # Step 3 replaced numeric missing values with -999.

    # Restore D1 missingness before calculating D1n.

    d1 = df["D1"].replace(MISSING_SENTINEL, np.nan)

 

    d1n = (

        pd.Series(day, index=df.index) - d1

    ).fillna(MISSING_SENTINEL)

 

    new = pd.DataFrame(

        {

            "hour": ((dt // 3600) % 24).astype(np.int8),

            "dow": (day % 7).astype(np.int8),

            "amt_log": np.log1p(amounts).astype(np.float32),

            "amt_cents": (

                amounts - np.floor(amounts)

            ).round(3).astype(np.float32),

            "D1n": d1n.astype(np.float32),

        },

        index=df.index,

    )

 

    uid = (

        df["card1"].astype(str)

        + "_"

        + df["addr1"].astype(str)

        + "_"

        + d1n.astype(np.int64).astype(str)

    )

 

    uid_column = pd.DataFrame(

        {"uid": uid},

        index=df.index,

    )

 

    result = pd.concat(

        [df, new, uid_column],

        axis=1,

    )

 

    print(f"Added: {BASIC_FEATURES}")

    print(f"Unique approximate UIDs: {result['uid'].nunique():,}")

 

    return result

 

 

# ============================================================

# 4-3: PAST-ONLY VELOCITY FEATURES

# ============================================================

 

def add_velocity_features(df):

    """

    Calculate recent activity for each UID.

 

    Window rule:

        Include earlier rows with timestamps >= current_time - window.

        Exclude the current row.

        Equal timestamps follow existing row order.

 

    uid_secs_since_last:

        Time since the previous observed transaction.

        This is not restricted to the seven-day window.

 

    Method:

        1. Sort by UID, time and original row order.

        2. Find window starts with searchsorted.

        3. Use cumulative sums for window amount totals.

        4. Restore original row order.

    """

    print("\n" + "=" * 60)

    print("STEP 4-3: Past-only velocity features")

    print("=" * 60)

 

    validate_history_inputs(df)

 

    n = len(df)

 

    codes = pd.factorize(

        df["uid"], sort=False

    )[0].astype(np.int64)

 

    timestamps = df["TransactionDT"].to_numpy(dtype=np.int64)

    amounts = df["TransactionAmt"].to_numpy(dtype=np.float64)

 

    original_positions = np.arange(n, dtype=np.int64)

 

    order = np.lexsort(

        (original_positions, timestamps, codes)

    )

 

    sorted_codes = codes[order]

    sorted_times = timestamps[order]

    sorted_amounts = amounts[order]

 

    positions = np.arange(n, dtype=np.int64)

 

    # Identify where each UID's section begins.

    group_start_mask = np.ones(n, dtype=bool)

    group_start_mask[1:] = (

        sorted_codes[1:] != sorted_codes[:-1]

    )

 

    group_starts = np.maximum.accumulate(

        np.where(group_start_mask, positions, 0)

    )

 

    # Separate UID timestamp ranges with a dynamically chosen gap.

    time_span = int(sorted_times.max() - sorted_times.min())

    gap = time_span + max(WINDOWS.values()) + 1

 

    max_key = (

        int(sorted_codes.max()) * gap + time_span

    )

 

    if max_key > np.iinfo(np.int64).max:

        raise OverflowError("Timestamp grouping key is too large.")

 

    keys = (

        sorted_codes * gap

        + (sorted_times - sorted_times.min())

    )

 

    prefix_sum = np.concatenate(

        ([0.0], np.cumsum(sorted_amounts, dtype=np.float64))

    )

 

    features_sorted = {}

 

    for window_name, seconds in WINDOWS.items():

        left = np.searchsorted(

            keys,

            keys - seconds,

            side="left",

        )

 

        # Never include rows from another UID.

        left = np.maximum(left, group_starts)

 

        counts = positions - left

 

        features_sorted[f"uid_cnt_{window_name}"] = (

            counts.astype(np.float32)

        )

 

        if window_name != "1h":

            totals = prefix_sum[positions] - prefix_sum[left]

 

            # Remove tiny negative floating-point roundoff.

            totals = np.maximum(totals, 0.0)

 

            features_sorted[f"uid_sum_{window_name}"] = (

                totals.astype(np.float32)

            )

 

    counts_24h = features_sorted[

        "uid_cnt_24h"

    ].astype(np.float64)

 

    sums_24h = features_sorted[

        "uid_sum_24h"

    ].astype(np.float64)

 

    averages_24h = np.zeros(n, dtype=np.float64)

 

    np.divide(

        sums_24h,

        counts_24h,

        out=averages_24h,

        where=counts_24h > 0,

    )

 

    # Keep the existing default:

    # 1.0 when no usable historical average exists.

    ratios = np.ones(n, dtype=np.float64)

 

    np.divide(

        sorted_amounts,

        averages_24h,

        out=ratios,

        where=averages_24h > 0,

    )

 

    features_sorted["uid_amt_vs_avg_24h"] = (

        ratios.astype(np.float32)

    )

 

    seconds_since_last = np.full(

        n,

        MISSING_SENTINEL,

        dtype=np.float64,

    )

 

    same_previous_uid = (

        sorted_codes[1:] == sorted_codes[:-1]

    )

 

    seconds_since_last[1:] = np.where(

        same_previous_uid,

        sorted_times[1:] - sorted_times[:-1],

        MISSING_SENTINEL,

    )

 

    features_sorted["uid_secs_since_last"] = (

        seconds_since_last.astype(np.float32)

    )

 

    # Restore the incoming row order.

    restored = {}

 

    for name, values in features_sorted.items():

        original_order_values = np.empty(

            n, dtype=np.float32

        )

        original_order_values[order] = values

        restored[name] = original_order_values

 

    new = pd.DataFrame(restored, index=df.index)

 

    result = pd.concat([df, new], axis=1)

 

    print(f"Added: {VELOCITY_FEATURES}")

 

    return result

 

 

# ============================================================

# 4-4: PAST-ONLY FREQUENCIES AND UID AMOUNT PROFILES

# ============================================================

 

def add_historical_features(df):

    """

    Historical frequencies:

        Count earlier occurrences of each value.

 

    Historical UID profiles:

        Mean and sample standard deviation of earlier UID amounts.

 

    Uses Welford's algorithm:

        Maintain count, mean and M2 per UID.

 

    For each transaction:

        Read old state -> create features -> update state.

    """

    print("\n" + "=" * 60)

    print("STEP 4-4: Past-only frequencies and UID profiles")

    print("=" * 60)

 

    validate_history_inputs(df)

 

    missing = set(FREQ_COLS).difference(df.columns)

 

    if missing:

        raise ValueError(

            f"Frequency columns are missing: {sorted(missing)}"

        )

 

    n = len(df)

 

    new = pd.DataFrame(index=df.index)

 

    # First appearance -> 0 previous appearances.

    # Second appearance -> 1 previous appearance.

    for col in FREQ_COLS:

        new[f"{col}_freq"] = (

            df.groupby(

                col,

                sort=False,

                dropna=False,

                observed=True,

            )

            .cumcount()

            .astype(np.float32)

        )

 

    uid_codes, unique_uids = pd.factorize(

        df["uid"], sort=False

    )

 

    n_uids = len(unique_uids)

 

    amounts = df["TransactionAmt"].to_numpy(

        dtype=np.float64

    )

 

    counts = np.zeros(n_uids, dtype=np.int64)

    means = np.zeros(n_uids, dtype=np.float64)

    m2 = np.zeros(n_uids, dtype=np.float64)

 

    historical_mean = np.full(

        n, MISSING_SENTINEL, dtype=np.float64

    )

    historical_std = np.full(

        n, MISSING_SENTINEL, dtype=np.float64

    )

    amount_ratio = np.full(

        n, MISSING_SENTINEL, dtype=np.float64

    )

 

    for row_idx in range(n):

        uid_code = uid_codes[row_idx]

        current_amount = amounts[row_idx]

 

        previous_count = counts[uid_code]

        previous_mean = means[uid_code]

 

        # ----------------------------------------------------

        # 1. Build features from previous state.

        # ----------------------------------------------------

        if previous_count > 0:

            historical_mean[row_idx] = previous_mean

 

            if previous_mean > 0:

                amount_ratio[row_idx] = (

                    current_amount / previous_mean

                )

 

        if previous_count > 1:

            variance = (

                m2[uid_code] / (previous_count - 1)

            )

 

            historical_std[row_idx] = np.sqrt(

                max(variance, 0.0)

            )

 

        # ----------------------------------------------------

        # 2. Update state AFTER creating current features.

        # ----------------------------------------------------

        new_count = previous_count + 1

 

        delta = current_amount - previous_mean

        new_mean = (

            previous_mean + delta / new_count

        )

 

        delta_after_update = (

            current_amount - new_mean

        )

 

        counts[uid_code] = new_count

        means[uid_code] = new_mean

        m2[uid_code] += (

            delta * delta_after_update

        )

 

    new["uid_amt_mean"] = historical_mean.astype(

        np.float32

    )

 

    new["uid_amt_std"] = historical_std.astype(

        np.float32

    )

 

    new["amt_vs_uid_mean"] = amount_ratio.astype(

        np.float32

    )

 

    if not np.isfinite(

        new.to_numpy(dtype=np.float64)

    ).all():

        raise ValueError(

            "Historical features contain invalid values."

        )

 

    result = pd.concat([df, new], axis=1)

 

    print(f"Added: {HISTORICAL_FEATURES}")

 

    return result

 

 

# ============================================================

# SMALL CORRECTNESS TESTS

# ============================================================

 

def run_self_tests():

    """

    Verify the historical rules on small examples.

 

    Tests:

        - First transaction has no history.

        - Current amount is excluded from its own profile.

        - Users are kept separate.

        - Window lower boundary is included.

        - Equal timestamps follow row order.

        - Changing a future amount cannot change earlier features.

    """

    print("\n" + "=" * 60)

    print("Running historical-feature correctness tests")

    print("=" * 60)

 

    profile_example = pd.DataFrame(

        {

            "TransactionDT": [10, 20, 30, 40],

            "TransactionAmt": [50.0, 100.0, 150.0, 400.0],

            "uid": ["A", "A", "A", "A"],

            "card1": [1, 1, 1, 1],

            "addr1": [10, 10, 10, 10],

            "P_emaildomain": [2, 2, 2, 2],

            "DeviceInfo": [3, 3, 3, 3],

        }

    )

 

    profile_result = add_historical_features(

        profile_example

    )

 

    np.testing.assert_allclose(

        profile_result["uid_freq"],

        [0, 1, 2, 3],

    )

 

    np.testing.assert_allclose(

        profile_result["uid_amt_mean"],

        [-999, 50, 75, 100],

    )

 

    np.testing.assert_allclose(

        profile_result["uid_amt_std"],

        [-999, -999, np.sqrt(1250), 50],

        rtol=1e-5,

    )

 

    np.testing.assert_allclose(

        profile_result["amt_vs_uid_mean"],

        [-999, 2, 2, 4],

    )

 

    # Two users, equal timestamps and an exact window boundary.

    velocity_example = pd.DataFrame(

        {

            "TransactionDT": [0, 0, 3600, 3600, 3601],

            "TransactionAmt": [10.0, 99.0, 20.0, 30.0, 40.0],

            "uid": ["A", "B", "A", "A", "A"],

        }

    )

 

    velocity_result = add_velocity_features(

        velocity_example

    )

 

    np.testing.assert_allclose(

        velocity_result["uid_cnt_1h"],

        [0, 0, 1, 2, 2],

    )

 

    np.testing.assert_allclose(

        velocity_result["uid_sum_24h"],

        [0, 0, 10, 30, 60],

    )

 

    np.testing.assert_allclose(

        velocity_result["uid_secs_since_last"],

        [-999, -999, 3600, 0, 1],

    )

 

    # A future amount change must not affect earlier profiles.

    changed_profile_example = profile_example.copy()

    changed_profile_example.loc[3, "TransactionAmt"] = 9999.0

 

    changed_profile_result = add_historical_features(

        changed_profile_example

    )

 

    profile_columns = [

        "uid_freq",

        "uid_amt_mean",

        "uid_amt_std",

        "amt_vs_uid_mean",

    ]

 

    np.testing.assert_allclose(

        profile_result.loc[:2, profile_columns],

        changed_profile_result.loc[:2, profile_columns],

    )

 

    # Same check for earlier velocity features.

    changed_velocity_example = velocity_example.copy()

    changed_velocity_example.loc[4, "TransactionAmt"] = 9999.0

 

    changed_velocity_result = add_velocity_features(

        changed_velocity_example

    )

 

    np.testing.assert_allclose(

        velocity_result.loc[:3, VELOCITY_FEATURES],

        changed_velocity_result.loc[:3, VELOCITY_FEATURES],

    )

 

    print("\nExample historical profiles:")

    print(

        profile_result[

            [

                "TransactionAmt",

                "uid_freq",

                "uid_amt_mean",

                "uid_amt_std",

                "amt_vs_uid_mean",

            ]

        ].round(4).to_string(index=False)

    )

 

    print("\nAll historical-feature tests passed.")

 

 

# ============================================================

# 4-5: TRAINING-ONLY SANITY REPORT

# ============================================================

 

def sanity_report(df):

    """

    Inspect relationships using training labels only.

 

    Labels are used here for analysis, not feature construction.

    """

    print("\n" + "=" * 60)

    print("STEP 4-5: Sanity report — training only")

    print("=" * 60)

 

    report_cols = (

        BASIC_FEATURES

        + VELOCITY_FEATURES

        + HISTORICAL_FEATURES

    )

 

    train = df.loc[

        df["split"] == "train",

        ["isFraud"] + report_cols,

    ]

 

    buckets = pd.cut(

        train["uid_cnt_24h"],

        bins=[-1, 0, 2, 5, np.inf],

        labels=["0", "1-2", "3-5", "6+"],

    )

 

    print("\nFraud rate by earlier transactions in 24 hours:")

 

    print(

        train.groupby(

            buckets,

            observed=True,

        )["isFraud"]

        .agg(

            fraud_rate="mean",

            count="count",

        )

        .to_string()

    )

 

    print("\nFeature medians by target class:")

    print(

        train.groupby("isFraud")[report_cols]

        .median()

        .T

        .round(3)

        .to_string()

    )

 

    no_history_pct = (

        train["uid_freq"].eq(0).mean() * 100

    )

 

    print(

        "\nTraining transactions with no earlier UID history: "

        f"{no_history_pct:.2f}%"

    )

 

 

# ============================================================

# 4-6: VALIDATE AND SAVE

# ============================================================

 

def split_and_save(df):

    """

    Save model inputs while preserving original split row order.

 

    Metadata and labels are excluded from X.

    Existing y files are checked but not overwritten.

    """

    print("\n" + "=" * 60)

    print("STEP 4-6: Validating and saving features")

    print("=" * 60)

 

    feature_cols = [

        col

        for col in df.columns

        if col not in NEVER_FEATURES

    ]

 

    if len(feature_cols) != len(set(feature_cols)):

        raise ValueError("Duplicate feature names found.")

 

    for name in SPLITS:

        part = df.loc[df["split"] == name]

 

        X = part[feature_cols].reset_index(drop=True)

        y = part["isFraud"].to_numpy()

 

        old_y = np.load(

            PROCESSED_DIR / f"y_{name}.npy"

        )

 

        if not np.array_equal(old_y, y):

            raise ValueError(

                f"Label row order changed in {name}."

            )

 

        # Compare transaction order directly as well.

        original_ids = pd.read_parquet(

            PROCESSED_DIR / f"{name}_full.parquet",

            columns=["TransactionID"],

        )["TransactionID"].to_numpy()

 

        if not np.array_equal(

            original_ids,

            part["TransactionID"].to_numpy(),

        ):

            raise ValueError(

                f"Transaction row order changed in {name}."

            )

 

        non_numeric = [

            col

            for col in X.columns

            if not pd.api.types.is_numeric_dtype(X[col])

        ]

 

        if non_numeric:

            raise ValueError(

                f"Non-numeric model inputs in {name}: {non_numeric}"

            )

 

        # Check columns individually to avoid a large temporary array.

        for col in X.columns:

            values = X[col].to_numpy(

                dtype=np.float64,

                na_value=np.nan,

            )

 

            if not np.isfinite(values).all():

                raise ValueError(

                    f"Missing or infinite values in {name}: {col}"

                )

 

        output_path = (

            PROCESSED_DIR / f"X_{name}_fe.parquet"

        )

 

        X.to_parquet(output_path, index=False)

 

        print(f"Saved {output_path.name}: {X.shape}")

 

        del X, part

 

    artifacts = {

        "version": "past_only_v2",

        "maps": {},

        "windows": WINDOWS,

        "freq_cols": FREQ_COLS,

        "feature_cols": feature_cols,

        "basic_features": BASIC_FEATURES,

        "velocity_features": VELOCITY_FEATURES,

        "historical_features": HISTORICAL_FEATURES,

        "profile_mode": "all_observed_history",

        "frequency_mode": "previous_occurrences",

        "std_definition": "sample_std_ddof_1",

        "timestamp_tie_policy": "existing_row_order",

        "window_lower_boundary": "inclusive",

        "current_transaction_in_history": False,

        "missing_sentinel": MISSING_SENTINEL,

        "velocity_ratio_default": 1.0,

        "profile_ratio_default": MISSING_SENTINEL,

        "uid_definition": "card1_addr1_floor_day_minus_D1",

        "history_updates_across_splits": True,

        "last_timestamp_retention": "all_observed_history",

    }

 

    artifact_path = MODELS_DIR / "fe_artifacts.pkl"

 

    with open(artifact_path, "wb") as file:

        pickle.dump(artifacts, file)

 

    print(f"Saved {artifact_path.name}")

    print(f"Total model-input features: {len(feature_cols)}")

 

    return feature_cols

 

 

# ============================================================

# MAIN

# ============================================================

 

def main():

    print("\n" + "=" * 60)

    print("STEP 4: PAST-ONLY FEATURE ENGINEERING")

    print("=" * 60)

 

    # Test the logic before processing the full dataset.

    run_self_tests()

 

    df = load_splits()

    df = add_basic_features(df)

    df = add_velocity_features(df)

    df = add_historical_features(df)

 

    sanity_report(df)

 

    feature_cols = split_and_save(df)

 

    print("\n" + "=" * 60)

    print("STEP 4 COMPLETE")

    print(f"Total features: {len(feature_cols)}")

    print("Historical frequencies and profiles are now past-only.")

    print("No fraud labels were used to construct features.")

    print("=" * 60)

 

 

if __name__ == "__main__":

    main()

 