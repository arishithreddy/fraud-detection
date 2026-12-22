# src/api/test_api.py


from pathlib import Path

import os

import pickle

import uuid


import numpy as np

import pandas as pd

import pyarrow.parquet as pq

import redis


from fastapi.testclient import TestClient


from src.api.main import app

from src.features.online_preprocessing import OnlinePreprocessor


ROOT = Path(__file__).resolve().parents[2]

TEST_ROWS = 10


def first_rows(path, count):

    parquet_file = pq.ParquetFile(path)

    return next(

        parquet_file.iter_batches(batch_size=count)

    ).to_pandas().iloc[:count].reset_index(drop=True)


def find_rows(path, ids):

    parts = []

    for chunk in pd.read_csv(path, chunksize=20000):

        selected = chunk[

            chunk["TransactionID"].isin(ids)

        ]

        if not selected.empty:

            parts.append(selected.copy())

    if not parts:

        return pd.read_csv(path, nrows=0)

    return pd.concat(parts, ignore_index=True)


def json_value(value):

    if pd.isna(value):

        return None

    if isinstance(value, np.generic):

        return value.item()

    return value


def main():

    namespace = "api_test_" + uuid.uuid4().hex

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

        processor = OnlinePreprocessor()

        full = first_rows(

            ROOT / "data/processed/train_full.parquet",

            TEST_ROWS,

        )

        features = first_rows(

            ROOT / "data/processed/X_train_fe.parquet",

            TEST_ROWS,

        )

        ids = set(full["TransactionID"].tolist())

        transactions = find_rows(

            ROOT / "data/raw/train_transaction.csv", ids

        )

        identity = find_rows(

            ROOT / "data/raw/train_identity.csv", ids

        )

        raw_rows = transactions.merge(

            identity,

            on="TransactionID",

            how="left",

            validate="one_to_one",

        ).set_index("TransactionID", drop=False)

        with open(

            ROOT / "outputs/models/lightgbm_selected.pkl",

            "rb",

        ) as file:

            artifact = pickle.load(file)

        expected_X = features[

            artifact["feature_cols"]

        ].copy()

        categorical = set(artifact["categorical_cols"])

        for col in expected_X.columns:

            if col in categorical:

                expected_X[col] = expected_X[col].astype(np.int32)

            else:

                expected_X[col] = (

                    expected_X[col]

                    .replace(-999, np.nan)

                    .astype(np.float32)

                )

        expected_scores = artifact["model"].predict_proba(

            expected_X,

            num_iteration=artifact["best_iteration"],

        )[:, 1]

        with TestClient(app) as client:

            assert client.get("/health").status_code == 200

            for position in range(len(full)):

                tx_id = full["TransactionID"].iloc[position]

                source = raw_rows.loc[tx_id]

                raw = {

                    col: json_value(source[col])

                    for col in processor.raw_cols

                }

                response = client.post(

                    "/predict",

                    json={"transaction": raw},

                )

                if response.status_code != 200:

                    raise AssertionError(response.text)

                result = response.json()

                np.testing.assert_allclose(

                    result["model_score"],

                    expected_scores[position],

                    rtol=1e-5,

                    atol=1e-6,

                    err_msg=f"Score mismatch at row {position}",

                )

                retry = client.post(

                    "/predict",

                    json={"transaction": raw},

                )

                assert retry.status_code == 200

                retry_result = retry.json()

                assert (

                    retry_result["historical_features"]

                    == result["historical_features"]

                )

                assert (

                    retry_result["model_score"]

                    == result["model_score"]

                )

            # Change a model input without changing the transaction ID.

            changed = dict(raw)

            changed["TransactionAmt"] = (

                float(changed["TransactionAmt"]) + 1

            )

            rejected = client.post(

                "/predict",

                json={"transaction": changed},

            )

            assert rejected.status_code == 409

            print(f"Prediction parity passed for {len(full)} rows.")

            print("Identical retries preserved features and scores.")

            print("Changed-payload rejection passed.")

            print("API INTEGRATION TESTS PASSED")

    finally:

        keys = list(

            cleanup_client.scan_iter(

                match=f"{namespace}:*"

            )

        )

        if keys:

            cleanup_client.delete(*keys)

        cleanup_client.close()

        if previous_namespace is None:

            os.environ.pop("FRAUD_REDIS_NAMESPACE", None)

        else:

            os.environ["FRAUD_REDIS_NAMESPACE"] = previous_namespace


if __name__ == "__main__":

    main()
