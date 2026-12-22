# src/features/check_redis_parity.py

"""

STEP 10C: Compare Redis features against saved offline features.

 

Replay:

    First N training transactions, in saved row order.

 

Starting state:

    Empty, uniquely named Redis namespace.

 

Comparison:

    Exact counts and timestamp gaps.

    Small tolerance for floating-point features.

 

No model training or final test evaluation.

"""


from pathlib import Path

import json

import pickle

import time

import uuid

import os


import numpy as np

import pandas as pd


from redis_features import RedisFeatureEngine


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

METRIC_DIR = ROOT / "outputs" / "metrics"


METRIC_DIR.mkdir(parents=True, exist_ok=True)


REPLAY_ROWS = int(os.environ.get("REDIS_PARITY_ROWS", "20000"))

if REPLAY_ROWS <= 0:

    raise ValueError("REDIS_PARITY_ROWS must be positive.")


HISTORICAL_FEATURES = [

    "uid_cnt_1h",

    "uid_cnt_24h",

    "uid_sum_24h",

    "uid_cnt_7d",

    "uid_sum_7d",

    "uid_amt_vs_avg_24h",

    "uid_secs_since_last",

    "card1_freq",

    "addr1_freq",

    "P_emaildomain_freq",

    "DeviceInfo_freq",

    "uid_freq",

    "uid_amt_mean",

    "uid_amt_std",

    "amt_vs_uid_mean",

]


EXACT_FEATURES = {

    "uid_cnt_1h",

    "uid_cnt_24h",

    "uid_cnt_7d",

    "uid_secs_since_last",

    "card1_freq",

    "addr1_freq",

    "P_emaildomain_freq",

    "DeviceInfo_freq",

    "uid_freq",

}


# Used only for amount-based floating-point comparisons.

RELATIVE_TOLERANCE = 1e-5

ABSOLUTE_TOLERANCE = 1e-3


def load_pickle(path):

    # Only load trusted artifacts created by your own scripts.

    with open(path, "rb") as file:

        return pickle.load(file)


def load_replay_data():
    """

    Load only columns needed for Redis request construction.



    The parquet reader loads these columns for the training file;

    we then retain the initial chronological prefix.

    """

    required_cols = [

        "TransactionID",

        "TransactionDT",

        "TransactionAmt",

        "D1",

        "card1",

        "addr1",

        "P_emaildomain",

        "DeviceInfo",

    ]

    transactions = pd.read_parquet(

        DATA_DIR / "train_full.parquet",

        columns=required_cols,

    ).iloc[:REPLAY_ROWS].copy().reset_index(drop=True)

    expected = pd.read_parquet(

        DATA_DIR / "X_train_fe.parquet",

        columns=HISTORICAL_FEATURES,

    ).iloc[:len(transactions)].copy().reset_index(drop=True)

    if transactions.empty:

        raise ValueError("No training transactions found.")

    if len(transactions) != len(expected):

        raise ValueError("Replay and expected row counts differ.")

    if not transactions["TransactionDT"].is_monotonic_increasing:

        raise ValueError("Replay transactions are not chronological.")

    return transactions, expected


def build_requests(transactions):
    """

    Reproduce Step 4's UID construction exactly.



    These rows are already processed by Step 3:

        - Numeric missing values use -999.

        - Text categories use saved training integer codes.



    Do not re-fit or re-encode categories here.

    """

    d1 = transactions["D1"].replace(-999, np.nan)

    days = (

        transactions["TransactionDT"]

        .to_numpy(dtype=np.int64) // 86400

    )

    d1n = (

        pd.Series(days, index=transactions.index) - d1

    ).fillna(-999)

    # Match Step 4's string conversion on whole columns.

    card_strings = transactions["card1"].astype(str)

    address_strings = transactions["addr1"].astype(str)

    uids = (

        card_strings

        + "_"

        + address_strings

        + "_"

        + d1n.astype(np.int64).astype(str)

    )

    email_strings = transactions["P_emaildomain"].astype(str)

    device_strings = transactions["DeviceInfo"].astype(str)

    requests = []

    for position in range(len(transactions)):

        requests.append({

            "transaction_id": str(

                transactions["TransactionID"].iloc[position]

            ),

            "timestamp": int(

                transactions["TransactionDT"].iloc[position]

            ),

            "amount": float(

                transactions["TransactionAmt"].iloc[position]

            ),

            "uid": uids.iloc[position],

            "card1": card_strings.iloc[position],

            "addr1": address_strings.iloc[position],

            "email_code": email_strings.iloc[position],

            "device_code": device_strings.iloc[position],

        })

    return requests


def compare_features(transactions, expected, actual):

    reports = []

    mismatch_examples = []

    for feature in HISTORICAL_FEATURES:

        offline = expected[feature].to_numpy(dtype=np.float64)

        online = actual[feature].to_numpy(dtype=np.float64)

        if not np.isfinite(offline).all():

            raise ValueError(

                f"Offline feature contains invalid values: {feature}"

            )

        if not np.isfinite(online).all():

            raise ValueError(

                f"Redis feature contains invalid values: {feature}"

            )

        if feature in EXACT_FEATURES:

            matching = offline == online

            comparison_type = "exact"

        else:

            matching = np.isclose(

                offline,

                online,

                rtol=RELATIVE_TOLERANCE,

                atol=ABSOLUTE_TOLERANCE,

            )

            comparison_type = "floating_point_tolerance"

        difference = np.abs(offline - online)

        failed_positions = np.flatnonzero(~matching)

        reports.append({

            "feature": feature,

            "comparison_type": comparison_type,

            "rows_checked": len(offline),

            "mismatches": int(len(failed_positions)),

            "max_absolute_difference": float(difference.max()),

        })

        # Keep a few concrete examples per feature for debugging.

        for position in failed_positions[:5]:

            mismatch_examples.append({

                "feature": feature,

                "replay_row": int(position),

                "transaction_id": str(

                    transactions["TransactionID"].iloc[position]

                ),

                "offline_value": float(offline[position]),

                "redis_value": float(online[position]),

                "absolute_difference": float(difference[position]),

            })

    return pd.DataFrame(reports), mismatch_examples


def clean_test_namespace(engine, namespace):
    """

    Delete only this run's unique test namespace.



    The list of keys is small for the initial replay.

    """

    keys = list(

        engine.client.scan_iter(match=f"{namespace}:*")

    )

    for start in range(0, len(keys), 500):

        engine.client.delete(*keys[start:start + 500])


def main():

    print("=" * 60)

    print("STEP 10C: REDIS VERSUS OFFLINE PARITY")

    print("=" * 60)

    preprocessing = load_pickle(

        MODEL_DIR / "preprocessing.pkl"

    )

    feature_artifacts = load_pickle(

        MODEL_DIR / "fe_artifacts.pkl"

    )

    if preprocessing.get("version") != "train_only_v2":

        raise ValueError("Run corrected Step 3 first.")

    if feature_artifacts.get("version") != "past_only_v2":

        raise ValueError("Run updated Step 4 first.")

    transactions, expected = load_replay_data()

    requests = build_requests(transactions)

    namespace = "parity_" + uuid.uuid4().hex

    engine = RedisFeatureEngine(namespace=namespace)

    if not engine.ping():

        raise RuntimeError("Redis connection failed.")

    print(f"Transactions to replay: {len(requests):,}")

    print("Redis starts empty in a unique namespace.")

    print("Processing in saved chronological row order.")

    actual_rows = []

    request_latencies_ms = []

    try:

        for position, request in enumerate(requests):

            start = time.perf_counter()

            features = engine.process(**request)

            elapsed_ms = (

                time.perf_counter() - start

            ) * 1000

            actual_rows.append(features)

            request_latencies_ms.append(elapsed_ms)

            if (

                (position + 1) % 20000 == 0

                or position + 1 == len(requests)

            ):

                print(

                    f"Replayed {position + 1:,} "

                    f"of {len(requests):,}"

                )

        actual = pd.DataFrame(actual_rows)[HISTORICAL_FEATURES]

        report, mismatches = compare_features(

            transactions,

            expected,

            actual,

        )

        report.to_csv(

            METRIC_DIR / "redis_parity_report.csv",

            index=False,

        )

        with open(

            METRIC_DIR / "redis_parity_mismatches.json",

            "w",

            encoding="utf-8",

        ) as file:

            json.dump(mismatches, file, indent=2)

        total_mismatches = int(report["mismatches"].sum())

        timing = {

            "replayed_transactions": len(requests),

            "median_request_ms": float(

                np.median(request_latencies_ms)

            ),

            "p95_request_ms": float(

                np.percentile(request_latencies_ms, 95)

            ),

            "measurement_scope": (

                "local sequential Redis feature requests "

                "including Python and network overhead"

            ),

            "includes_model_inference": False,

            "includes_shap": False,

        }

        with open(

            METRIC_DIR / "redis_parity_timing.json",

            "w",

            encoding="utf-8",

        ) as file:

            json.dump(timing, file, indent=2)

        print("\nPARITY REPORT")

        print(report.to_string(index=False))

        print("\nLOCAL REPLAY TIMING")

        print(json.dumps(timing, indent=2))

        if total_mismatches:

            print("\nExample mismatches:")

            print(json.dumps(mismatches[:10], indent=2))

            raise AssertionError(

                f"Found {total_mismatches} feature-value mismatches. "

                "Do not continue to FastAPI yet."

            )

        print("\nAll 15 historical features matched.")

        print("STEP 10C INITIAL PARITY CHECK PASSED")

    finally:

        clean_test_namespace(engine, namespace)

        print("Temporary replay namespace cleaned up.")


if __name__ == "__main__":

    main()
