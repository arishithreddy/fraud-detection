
"""
Sequential HTTP replay benchmark.

Checks:
    API scores match offline predictions generated using the
    same trained LightGBM artifact and engineered features.

Measures:
    Client-observed HTTP latency, excluding CSV loading,
    feature loading, and request payload construction.

Does not include:
    SHAP, concurrent load, or production traffic.
"""

from pathlib import Path
import json
import pickle
import time

import httpx
import numpy as np
import pandas as pd

from src.api.test_api import (
    first_rows,
    find_rows,
    json_value,
)

from src.features.online_preprocessing import OnlinePreprocessor


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

REPLAY_ROWS = 100

BASE_URL = "http://127.0.0.1:8000"

METRIC_DIR = ROOT / "outputs/metrics"
METRIC_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD MODEL ARTIFACT
# ============================================================

def load_model_artifact():
    """
    Load the exact LightGBM artifact used by the API.
    """

    artifact_path = (
        ROOT / "outputs/models/lightgbm_selected.pkl"
    )

    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {artifact_path}"
        )

    with open(artifact_path, "rb") as file:
        artifact = pickle.load(file)

    return artifact


# ============================================================
# 2. GENERATE OFFLINE REFERENCE PREDICTIONS
# ============================================================

def generate_offline_predictions(features, artifact):
    """
    Generate offline predictions using the selected LightGBM model.

    Feature selection, ordering, and data types follow test_api.py.
    """

    # Select exactly the features expected by the model.
    expected_X = features[
        artifact["feature_cols"]
    ].copy()

    categorical = set(
        artifact["categorical_cols"]
    )

    # Apply the same data type conversions used in test_api.py.
    for col in expected_X.columns:

        if col in categorical:

            expected_X[col] = expected_X[col].astype(
                np.int32
            )

        else:

            expected_X[col] = (
                expected_X[col]
                .replace(-999, np.nan)
                .astype(np.float32)
            )

    # Generate fraud probabilities.
    expected_scores = artifact["model"].predict_proba(
        expected_X,
        num_iteration=artifact["best_iteration"],
    )[:, 1]

    return expected_scores


# ============================================================
# 3. VERIFY ROW ALIGNMENT
# ============================================================

def verify_row_alignment(full, features):
    """
    Verify that train_full and X_train_fe contain corresponding
    transactions in the same row order.

    TransactionID is intentionally absent from X_train_fe.
    Therefore, alignment is checked using common original columns.
    """

    if len(full) != len(features):

        raise RuntimeError(
            "Mismatch between raw replay rows and "
            "engineered feature rows."
        )

    alignment_cols = [
        col
        for col in [
            "TransactionAmt",
            "ProductCD",
            "card1",
            "card2",
            "card3",
            "addr1",
        ]
        if col in full.columns
        and col in features.columns
    ]

    if not alignment_cols:

        raise RuntimeError(
            "No common columns available to verify row alignment."
        )

    for col in alignment_cols:

        pd.testing.assert_series_equal(
            full[col].reset_index(drop=True),
            features[col].reset_index(drop=True),
            check_dtype=False,
            check_names=False,
            obj=f"Row alignment check: {col}",
        )

    print(
        "Row alignment verified using:",
        ", ".join(alignment_cols),
    )


# ============================================================
# 4. MAIN REPLAY BENCHMARK
# ============================================================

def main():

    print(
        "\nLIVE HTTP REPLAY:",
        REPLAY_ROWS,
        "TRANSACTIONS",
    )

    # --------------------------------------------------------
    # A. Initialize online preprocessing
    # --------------------------------------------------------

    processor = OnlinePreprocessor()

    # --------------------------------------------------------
    # B. Load replay transactions and engineered features
    # --------------------------------------------------------

    full = first_rows(
        ROOT / "data/processed/train_full.parquet",
        REPLAY_ROWS,
    )

    features = first_rows(
        ROOT / "data/processed/X_train_fe.parquet",
        REPLAY_ROWS,
    )

    # Verify that the same transactions appear in both files.
    verify_row_alignment(
        full,
        features,
    )

    # --------------------------------------------------------
    # C. Load the exact model artifact used by the API
    # --------------------------------------------------------

    artifact = load_model_artifact()

    # Verify model and online preprocessing schemas.
    if artifact["feature_cols"] != processor.feature_cols:

        raise RuntimeError(
            "Model and online preprocessing feature schemas differ."
        )

    # --------------------------------------------------------
    # D. Generate offline reference predictions
    # --------------------------------------------------------

    print(
        "\nGenerating offline reference predictions..."
    )

    expected_scores = generate_offline_predictions(
        features,
        artifact,
    )

    if len(expected_scores) != len(full):

        raise RuntimeError(
            "Number of offline predictions does not "
            "match replay rows."
        )

    print(
        f"Generated {len(expected_scores)} "
        "offline reference predictions."
    )

    # --------------------------------------------------------
    # E. Load original raw transactions
    # --------------------------------------------------------

    ids = set(
        full["TransactionID"].tolist()
    )

    print(
        "\nLoading matching original transactions..."
    )

    transactions = find_rows(
        ROOT / "data/raw/train_transaction.csv",
        ids,
    )

    identity = find_rows(
        ROOT / "data/raw/train_identity.csv",
        ids,
    )

    raw_rows = (
        transactions
        .merge(
            identity,
            on="TransactionID",
            how="left",
            sort=False,
        )
        .set_index("TransactionID", drop = False,)
    )

    # Ensure all requested transactions were found.
    missing_ids = ids - set(raw_rows.index)

    if missing_ids:

        raise RuntimeError(
            f"{len(missing_ids)} transactions were not found "
            "in the original raw data."
        )

    # --------------------------------------------------------
    # F. Sequential HTTP replay
    # --------------------------------------------------------

    measurements = []

    # Reuse the connection across requests.
    # trust_env=False avoids environment proxy settings for localhost.

    with httpx.Client(
        base_url=BASE_URL,
        timeout=60.0,
        trust_env=False,
    ) as client:

        # Check API availability.
        health = client.get("/health")

        health.raise_for_status()

        print(
            "\nAPI health:",
            health.json()["status"],
        )

        # Replay transactions one at a time.
        for position in range(len(full)):

            tx_id = full[
                "TransactionID"
            ].iloc[position]

            source = raw_rows.loc[tx_id]

            # Construct raw transaction payload.
            raw = {
                col: json_value(source[col])
                for col in processor.raw_cols
            }

            request_body = {
                "transaction": raw
            }

            # Start latency measurement only after
            # loading and constructing the request.
            started = time.perf_counter()

            response = client.post(
                "/predict",
                json=request_body,
            )

            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            # Check HTTP response.
            if response.status_code != 200:

                raise RuntimeError(
                    f"Request {position} failed: "
                    f"{response.status_code} "
                    f"{response.text}"
                )

            result = response.json()

            # ------------------------------------------------
            # G. Compare online and offline predictions
            # ------------------------------------------------

            np.testing.assert_allclose(
                result["model_score"],
                expected_scores[position],
                rtol=1e-5,
                atol=1e-6,
                err_msg=(
                    f"Prediction mismatch at row {position}, "
                    f"TransactionID={tx_id}"
                ),
            )

            # Record latency and prediction measurements.
            measurements.append({

                "row": position,

                "transaction_id": str(tx_id),

                "client_latency_ms": elapsed_ms,

                "server_processing_ms": (
                    result["processing_ms"]
                ),

                "model_score": result["model_score"],

                "offline_score": float(
                    expected_scores[position]
                ),

                "alert": result["alert"],

            })

            if (position + 1) % 25 == 0:

                print(
                    f"Verified {position + 1} "
                    f"of {len(full)} transactions"
                )

    # --------------------------------------------------------
    # H. Save individual request measurements
    # --------------------------------------------------------

    table = pd.DataFrame(
        measurements
    )

    requests_path = (
        METRIC_DIR / "http_replay_requests.csv"
    )

    table.to_csv(
        requests_path,
        index=False,
    )

    print(
        "\nRequest measurements saved:",
        requests_path,
    )

    # --------------------------------------------------------
    # I. Calculate latency summary
    # --------------------------------------------------------

    # First five requests are excluded only from the
    # warm-request summary, not from overall measurements.

    warm = table.iloc[5:]

    summary = {

        "transactions": len(table),

        "prediction_parity_passed": True,

        "client_median_ms": float(
            table["client_latency_ms"].median()
        ),

        "client_p95_ms": float(
            table["client_latency_ms"].quantile(0.95)
        ),

        "warm_requests_excluded": 5,

        "warm_client_median_ms": float(
            warm["client_latency_ms"].median()
        ),

        "warm_client_p95_ms": float(
            warm["client_latency_ms"].quantile(0.95)
        ),

        "server_median_ms": float(
            table["server_processing_ms"].median()
        ),

        "server_p95_ms": float(
            table["server_processing_ms"].quantile(0.95)
        ),

        "includes_shap": False,

        "concurrent_requests": 1,

        "measurement_scope": (
            "local sequential HTTP replay"
        ),

    }

    summary_path = (
        METRIC_DIR / "http_replay_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    # --------------------------------------------------------
    # J. Display final results
    # --------------------------------------------------------

    print(
        "\nHTTP REPLAY SUMMARY"
    )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print(
        "\nLIVE HTTP PREDICTION PARITY PASSED"
    )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
