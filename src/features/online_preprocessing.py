# src/features/online_preprocessing.py

"""

Shared raw-transaction preprocessing for the replay API.

 

Loads training-fitted artifacts.

Does not fit any new mappings or statistics.

 

Historical features are supplied separately by Redis.

"""


from pathlib import Path

import pickle


import numpy as np

import pandas as pd

import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]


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


BASIC_FEATURES = [

    "hour",

    "dow",

    "amt_log",

    "amt_cents",

    "D1n",

]


def load_pickle(path):

    # Only load trusted project artifacts.

    with open(path, "rb") as file:

        return pickle.load(file)


class OnlinePreprocessor:

    def __init__(self):

        self.preprocessing = load_pickle(

            ROOT / "outputs/models/preprocessing.pkl"

        )

        self.feature_artifacts = load_pickle(

            ROOT / "outputs/models/fe_artifacts.pkl"

        )

        if self.preprocessing.get("version") != "train_only_v2":

            raise ValueError("Unexpected preprocessing version.")

        if self.feature_artifacts.get("version") != "past_only_v2":

            raise ValueError("Unexpected feature version.")

        self.raw_cols = [

            col

            for col in self.preprocessing["retained_cols"]

            if col != "isFraud"

        ]

        self.feature_cols = self.feature_artifacts["feature_cols"]

        self.categorical_cols = set(

            self.preprocessing["categorical_cols"]

        )

        # Read only one processed training row to recover the

        # exact stored numeric dtypes used by Step 3.

        parquet_file = pq.ParquetFile(

            ROOT / "data/processed/train_full.parquet"

        )

        first_batch = next(

            parquet_file.iter_batches(batch_size=1)

        ).to_pandas()

        self.processed_dtypes = {

            col: first_batch[col].dtype

            for col in self.raw_cols

        }

    def clean_raw(self, raw):

        missing_fields = [

            col for col in self.raw_cols

            if col not in raw

        ]

        if missing_fields:

            raise ValueError(

                "Required fields absent: "

                + ", ".join(missing_fields[:15])

            )

        # Ignore extra fields; never trust supplied engineered features.

        row = pd.DataFrame(

            [{col: raw[col] for col in self.raw_cols}]

        )

        indicators = pd.DataFrame({

            f"{col}_missing": row[col].isna().astype(np.int8)

            for col in self.preprocessing["indicator_cols"]

        })

        for col in self.raw_cols:

            if col in self.categorical_cols:

                values = (

                    row[col]

                    .astype("string")

                    .fillna("__missing__")

                )

                row[col] = (

                    values

                    .map(self.preprocessing["category_maps"][col])

                    .fillna(-1)

                    .astype(np.int32)

                )

            else:

                # Invalid numeric text should fail, not become missing.

                values = pd.to_numeric(

                    row[col], errors="raise"

                )

                if col in {

                    "TransactionID",

                    "TransactionDT",

                    "TransactionAmt",

                }:

                    if values.isna().any():

                        raise ValueError(

                            f"{col} cannot be missing."

                        )

                else:

                    values = values.fillna(-999)

                numeric_values = values.to_numpy(

                    dtype=np.float64

                )

                if not np.isfinite(numeric_values).all():

                    raise ValueError(

                        f"{col} contains an invalid number."

                    )

                target_dtype = self.processed_dtypes[col]

                if pd.api.types.is_integer_dtype(target_dtype):

                    if not np.equal(

                        numeric_values,

                        np.floor(numeric_values),

                    ).all():

                        raise ValueError(

                            f"{col} expects integer values."

                        )

                    limits = np.iinfo(target_dtype)

                    if (

                        (numeric_values < limits.min).any()

                        or (numeric_values > limits.max).any()

                    ):

                        raise ValueError(

                            f"{col} is outside its numeric range."

                        )

                row[col] = values.astype(target_dtype)

        if row["TransactionAmt"].iloc[0] < 0:

            raise ValueError("TransactionAmt cannot be negative.")

        return pd.concat([row, indicators], axis=1)

    def prepare(self, raw):

        cleaned = self.clean_raw(raw)

        timestamp = int(cleaned["TransactionDT"].iloc[0])

        amount = float(cleaned["TransactionAmt"].iloc[0])

        day = timestamp // 86400

        d1 = float(cleaned["D1"].iloc[0])

        d1n = (

            -999.0 if d1 == -999.0

            else float(day - d1)

        )

        basic = {

            "hour": np.int8((timestamp // 3600) % 24),

            "dow": np.int8(day % 7),

            "amt_log": np.float32(np.log1p(amount)),

            "amt_cents": np.float32(

                np.round(amount - np.floor(amount), 3)

            ),

            "D1n": np.float32(d1n),

        }

        # Match Step 4's pandas column-string conversion.

        card_string = cleaned["card1"].astype(str).iloc[0]

        address_string = cleaned["addr1"].astype(str).iloc[0]

        uid = (

            card_string

            + "_"

            + address_string

            + "_"

            + str(int(d1n))

        )

        redis_request = {

            "transaction_id": str(

                cleaned["TransactionID"].iloc[0]

            ),

            "timestamp": timestamp,

            "amount": amount,

            "uid": uid,

            "card1": card_string,

            "addr1": address_string,

            "email_code": cleaned[

                "P_emaildomain"

            ].astype(str).iloc[0],

            "device_code": cleaned[

                "DeviceInfo"

            ].astype(str).iloc[0],

        }

        return {

            "cleaned": cleaned,

            "basic": basic,

            "redis_request": redis_request,

        }

    def assemble_model_row(self, prepared, historical):

        missing = set(HISTORICAL_FEATURES).difference(historical)

        if missing:

            raise ValueError(

                f"Historical features missing: {sorted(missing)}"

            )

        values = prepared["cleaned"].iloc[0].to_dict()

        values.update(prepared["basic"])

        for col in HISTORICAL_FEATURES:

            value = float(historical[col])

            if not np.isfinite(value):

                raise ValueError(

                    f"Invalid historical feature: {col}"

                )

            # Offline historical outputs were stored as float32.

            values[col] = np.float32(value)

        absent = set(self.feature_cols).difference(values)

        if absent:

            raise ValueError(

                f"Model inputs missing: {sorted(absent)}"

            )

        row = pd.DataFrame(

            [{col: values[col] for col in self.feature_cols}]

        )

        # Match LightGBM input preparation.

        for col in self.feature_cols:

            if col in self.categorical_cols:

                row[col] = row[col].astype(np.int32)

            else:

                row[col] = (

                    row[col]

                    .replace(-999, np.nan)

                    .astype(np.float32)

                )

        return row
