# src/api/final_checks.py

"""

Final local API checks.

 

Includes:

    Existing offline prediction parity tests.

    Input validation.

    Retry handling.

    Chronological-order enforcement.

    Fixed-threshold alert decisions.

 

Does not:

    Retrain models.

    Tune thresholds.

    Modify test-period evaluation.

    Benchmark concurrent traffic.

"""


from pathlib import Path

import os

import uuid


import pandas as pd

import redis


from fastapi.testclient import TestClient


from src.api.main import app

from src.api.test_api import (

    main as run_existing_integration_tests,

    first_rows,

    find_rows,

    json_value,

)

from src.features.online_preprocessing import OnlinePreprocessor


ROOT = Path(__file__).resolve().parents[2]


def expect_status(response, expected_status, test_name):

    if response.status_code != expected_status:

        raise AssertionError(

            f"{test_name}: expected HTTP {expected_status}, "

            f"received {response.status_code}. "

            f"Response: {response.text}"

        )

    print(f"PASS: {test_name}")


def load_two_raw_transactions(processor):

    full = first_rows(

        ROOT / "data/processed/train_full.parquet",

        2,

    )

    ids = set(full["TransactionID"].tolist())

    transactions = find_rows(

        ROOT / "data/raw/train_transaction.csv",

        ids,

    )

    identity = find_rows(

        ROOT / "data/raw/train_identity.csv",

        ids,

    )

    joined = transactions.merge(

        identity,

        on="TransactionID",

        how="left",

        validate="one_to_one",

    ).set_index("TransactionID", drop=False)

    requests = []

    for tx_id in full["TransactionID"]:

        source = joined.loc[tx_id]

        requests.append({

            col: json_value(source[col])

            for col in processor.raw_cols

        })

    return requests


def main():

    print("=" * 60)

    print("FINAL LOCAL API CHECKS")

    print("=" * 60)

    # Re-run existing offline prediction-parity and retry checks.

    print("\nPART 1: EXISTING INTEGRATION TESTS")

    run_existing_integration_tests()

    print("\nPART 2: INPUT AND STATE-CONTRACT TESTS")

    processor = OnlinePreprocessor()

    first_raw, second_raw = load_two_raw_transactions(processor)

    namespace = "final_checks_" + uuid.uuid4().hex

    previous_namespace = os.environ.get(

        "FRAUD_REDIS_NAMESPACE"

    )

    os.environ["FRAUD_REDIS_NAMESPACE"] = namespace

    cleanup_client = redis.Redis(

        host="127.0.0.1",

        port=6379,

        decode_responses=True,

    )

    try:

        with TestClient(app) as client:

            health = client.get("/health")

            expect_status(health, 200, "Health endpoint")

            health_data = health.json()

            assert health_data["status"] == "ok"

            assert health_data["best_iteration"] == 3354

            # ----------------------------------------------

            # Reject malformed inputs before any valid event.

            # ----------------------------------------------

            response = client.post("/predict", json={})

            expect_status(

                response, 422, "Missing transaction envelope"

            )

            response = client.post(

                "/predict",

                json={"transaction": []},

            )

            expect_status(

                response, 422, "Invalid transaction structure"

            )

            missing_amount = dict(first_raw)

            missing_amount.pop("TransactionAmt")

            response = client.post(

                "/predict",

                json={"transaction": missing_amount},

            )

            expect_status(

                response, 422, "Missing required field"

            )

            invalid_amount = dict(first_raw)

            invalid_amount["TransactionAmt"] = "not_a_number"

            response = client.post(

                "/predict",

                json={"transaction": invalid_amount},

            )

            expect_status(

                response, 422, "Invalid numeric amount"

            )

            negative_amount = dict(first_raw)

            negative_amount["TransactionAmt"] = -10

            response = client.post(

                "/predict",

                json={"transaction": negative_amount},

            )

            expect_status(

                response, 422, "Negative amount"

            )

            null_amount = dict(first_raw)

            null_amount["TransactionAmt"] = None

            response = client.post(

                "/predict",

                json={"transaction": null_amount},

            )

            expect_status(

                response, 422, "Missing amount value"

            )

            supplied_label = dict(first_raw)

            supplied_label["isFraud"] = 1

            response = client.post(

                "/predict",

                json={"transaction": supplied_label},

            )

            expect_status(

                response, 422, "Client-supplied target label"

            )

            supplied_history = dict(first_raw)

            supplied_history["uid_cnt_24h"] = 999

            response = client.post(

                "/predict",

                json={"transaction": supplied_history},

            )

            expect_status(

                response, 422, "Client-supplied historical feature"

            )

            # ----------------------------------------------

            # First valid transaction.

            # ----------------------------------------------

            first_response = client.post(

                "/predict",

                json={"transaction": first_raw},

            )

            expect_status(

                first_response, 200, "First valid transaction"

            )

            first_result = first_response.json()

            # Invalid requests must not have created history.

            history = first_result["historical_features"]

            assert history["uid_freq"] == 0

            assert history["card1_freq"] == 0

            assert history["uid_cnt_24h"] == 0

            print("PASS: Invalid requests did not update history")

            assert 0 <= first_result["model_score"] <= 1

            assert first_result["threshold"] == health_data["threshold"]

            assert first_result["alert"] == (

                first_result["model_score"]

                >= first_result["threshold"]

            )

            assert first_result["scores_calibrated"] is False

            print("PASS: Fixed-threshold alert decision")

            # ----------------------------------------------

            # Retry and changed-payload behavior.

            # ----------------------------------------------

            retry = client.post(

                "/predict",

                json={"transaction": first_raw},

            )

            expect_status(retry, 200, "Identical retry")

            retry_result = retry.json()

            assert (

                retry_result["historical_features"]

                == first_result["historical_features"]

            )

            assert (

                retry_result["model_score"]

                == first_result["model_score"]

            )

            print("PASS: Retry preserved features and score")

            # Change a feature not included in Redis grouping.

            changed_feature = dict(first_raw)

            original_c1 = changed_feature["C1"]

            changed_feature["C1"] = (

                1.0 if original_c1 is None

                else float(original_c1) + 1.0

            )

            response = client.post(

                "/predict",

                json={"transaction": changed_feature},

            )

            expect_status(

                response,

                409,

                "Changed model input with reused transaction ID",

            )

            # ----------------------------------------------

            # Advance history with a second valid event.

            # ----------------------------------------------

            second_response = client.post(

                "/predict",

                json={"transaction": second_raw},

            )

            expect_status(

                second_response, 200, "Second valid transaction"

            )

            # New ID with an older timestamp must fail.

            older = dict(second_raw)

            older["TransactionID"] = 999999999

            older["TransactionDT"] = (

                int(first_raw["TransactionDT"]) - 1

            )

            response = client.post(

                "/predict",

                json={"transaction": older},

            )

            expect_status(

                response,

                409,

                "Out-of-order new transaction",

            )

            # An old exact retry must still be accepted.

            old_retry = client.post(

                "/predict",

                json={"transaction": first_raw},

            )

            expect_status(

                old_retry,

                200,

                "Earlier exact retry after newer transaction",

            )

            assert (

                old_retry.json()["historical_features"]

                == first_result["historical_features"]

            )

        print("\nALL FINAL LOCAL API CHECKS PASSED")

    finally:

        # Clean only this test's unique namespace.

        keys = list(

            cleanup_client.scan_iter(

                match=f"{namespace}:*"

            )

        )

        for start in range(0, len(keys), 500):

            cleanup_client.delete(*keys[start:start + 500])

        cleanup_client.close()

        if previous_namespace is None:

            os.environ.pop("FRAUD_REDIS_NAMESPACE", None)

        else:

            os.environ["FRAUD_REDIS_NAMESPACE"] = previous_namespace

        print("Temporary test namespace cleaned up.")


if __name__ == "__main__":

    main()
