# src/features/test_online_preprocessing.py


from pathlib import Path


import numpy as np

import pandas as pd

import pyarrow.parquet as pq


from online_preprocessing import (

    OnlinePreprocessor,

    HISTORICAL_FEATURES,

    BASIC_FEATURES,

)


ROOT = Path(__file__).resolve().parents[2]

TEST_ROWS = 100


def first_rows(path, count):

    parquet_file = pq.ParquetFile(path)

    batch = next(

        parquet_file.iter_batches(batch_size=count)

    )

    return batch.to_pandas().iloc[:count].reset_index(drop=True)


def find_csv_rows(path, transaction_ids):
    """

    Search CSV in chunks rather than loading the entire wide file.

    """

    pieces = []

    for chunk in pd.read_csv(path, chunksize=20000):

        selected = chunk[

            chunk["TransactionID"].isin(transaction_ids)

        ]

        if not selected.empty:

            pieces.append(selected.copy())

    if not pieces:

        return pd.DataFrame()

    return pd.concat(pieces, ignore_index=True)


def main():

    processor = OnlinePreprocessor()

    expected_clean = first_rows(

        ROOT / "data/processed/train_full.parquet",

        TEST_ROWS,

    )

    expected_features = first_rows(

        ROOT / "data/processed/X_train_fe.parquet",

        TEST_ROWS,

    )

    transaction_ids = set(

        expected_clean["TransactionID"].tolist()

    )

    print("Finding matching original CSV transactions...")

    transactions = find_csv_rows(

        ROOT / "data/raw/train_transaction.csv",

        transaction_ids,

    )

    identity = find_csv_rows(

        ROOT / "data/raw/train_identity.csv",

        transaction_ids,

    )

    if identity.empty:

        # Preserve identity column names even when none match.

        identity = pd.read_csv(

            ROOT / "data/raw/train_identity.csv",

            nrows=0,

        )

    raw_rows = transactions.merge(

        identity,

        on="TransactionID",

        how="left",

        validate="one_to_one",

    ).set_index("TransactionID", drop=False)

    for position in range(len(expected_clean)):

        transaction_id = expected_clean[

            "TransactionID"

        ].iloc[position]

        raw_series = raw_rows.loc[transaction_id]

        # JSON requests use null rather than pandas NaN.

        raw = {

            col: None if pd.isna(value) else value

            for col, value in raw_series.items()

        }

        prepared = processor.prepare(raw)

        # Check original cleaned fields and missing indicators.

        actual_clean = prepared["cleaned"].iloc[0]

        for col in actual_clean.index:

            np.testing.assert_allclose(

                float(actual_clean[col]),

                float(expected_clean[col].iloc[position]),

                rtol=1e-6,

                atol=1e-6,

                err_msg=f"Cleaned mismatch: row {position}, {col}",

            )

        for col in BASIC_FEATURES:

            np.testing.assert_allclose(

                prepared["basic"][col],

                expected_features[col].iloc[position],

                rtol=1e-6,

                atol=1e-6,

                err_msg=f"Basic mismatch: row {position}, {col}",

            )

        # Supply offline historical values to isolate preprocessing.

        historical = {

            col: expected_features[col].iloc[position]

            for col in HISTORICAL_FEATURES

        }

        actual_model_row = processor.assemble_model_row(

            prepared, historical

        )

        expected_model_row = expected_features.iloc[

            [position]

        ].copy()

        for col in processor.feature_cols:

            if col in processor.categorical_cols:

                expected_model_row[col] = (

                    expected_model_row[col].astype(np.int32)

                )

            else:

                expected_model_row[col] = (

                    expected_model_row[col]

                    .replace(-999, np.nan)

                    .astype(np.float32)

                )

        np.testing.assert_allclose(

            actual_model_row.to_numpy(dtype=np.float64),

            expected_model_row.to_numpy(dtype=np.float64),

            rtol=1e-6,

            atol=1e-6,

            equal_nan=True,

            err_msg=f"Model row mismatch at position {position}",

        )

    # Explicit input-validation check.

    incomplete = dict(raw)

    incomplete.pop("TransactionAmt")

    try:

        processor.prepare(incomplete)

    except ValueError as error:

        assert "Required fields absent" in str(error)

    else:

        raise AssertionError("Incomplete request was accepted.")

    print(f"\nChecked {len(expected_clean)} raw transactions.")

    print("Cleaned fields matched.")

    print("Basic engineered features matched.")

    print("All 495 assembled model inputs matched.")

    print("Missing-field rejection passed.")

    print("ONLINE PREPROCESSING TESTS PASSED")


if __name__ == "__main__":

    main()
