# src/features/clean_data.py

"""

STEP 3: Split first, then fit preprocessing on training only.

 

Creates:

    train_full.parquet, val_full.parquet, test_full.parquet

    X_train.parquet, X_val.parquet, X_test.parquet

    y_train.npy, y_val.npy, y_test.npy

    preprocessing.pkl

    label_encoders.pkl

 

Important:

    label_encoders.pkl now contains mapping dictionaries,

    not sklearn LabelEncoder objects.

"""

 

from pathlib import Path

import pickle

 

import numpy as np

import pandas as pd

from pandas.api.types import is_numeric_dtype

 

 

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "data" / "raw"

PROCESSED_DIR = ROOT / "data" / "processed"

MODELS_DIR = ROOT / "outputs" / "models"

 

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

MODELS_DIR.mkdir(parents=True, exist_ok=True)

 

SENTINEL = -999.0

 

PROTECTED = {

    "TransactionID",

    "TransactionDT",

    "TransactionAmt",

    "isFraud",

}

 

INDICATOR_PREFIXES = (

    "D",

    "C",

    "M",

    "addr",

    "P_email",

    "R_email",

    "DeviceType",

    "DeviceInfo",

    "id_",

)

 

 

def load_and_split():

    print("Loading transaction and identity data...")

 

    transactions = pd.read_csv(

        RAW_DIR / "train_transaction.csv"

    )

    identity = pd.read_csv(

        RAW_DIR / "train_identity.csv"

    )

 

    if not transactions["TransactionID"].is_unique:

        raise ValueError("Duplicate transaction IDs.")

 

    if not identity["TransactionID"].is_unique:

        raise ValueError("Duplicate identity IDs.")

 

    df = transactions.merge(

        identity,

        on="TransactionID",

        how="left",

        validate="one_to_one",

        sort=False,

    )

 

    del transactions, identity

 

    # Use the same sorting operation as the original Step 3

    # to preserve its existing row ordering where possible.

    df = df.sort_values(

        "TransactionDT"

    ).reset_index(drop=True)

 

    n = len(df)

    train_end = int(n * 0.70)

    val_end = int(n * 0.85)

 

    splits = {

        "train": df.iloc[:train_end].copy(),

        "val": df.iloc[train_end:val_end].copy(),

        "test": df.iloc[val_end:].copy(),

    }

 

    del df

 

    for name, part in splits.items():

        if part.empty:

            raise ValueError(f"{name} split is empty.")

 

        if part["isFraud"].isna().any():

            raise ValueError(f"Missing target in {name}.")

 

        print(

            f"{name:5s}: {len(part):,} rows | "

            f"time {part['TransactionDT'].min():,} "

            f"to {part['TransactionDT'].max():,}"

        )

 

    # Equal timestamps may straddle a boundary.

    # Their stored row order is the replay arrival order.

    assert (

        splits["train"]["TransactionDT"].max()

        <= splits["val"]["TransactionDT"].min()

    )

    assert (

        splits["val"]["TransactionDT"].max()

        <= splits["test"]["TransactionDT"].min()

    )

 

    return splits

 

 

def fit_preprocessing(train):

    """Learn every preprocessing decision from training only."""

    missing_rates = train.isna().mean()

 

    dropped_cols = [

        col

        for col in train.columns

        if missing_rates[col] > 0.90

        and col not in PROTECTED

    ]

 

    retained_cols = [

        col

        for col in train.columns

        if col not in dropped_cols

    ]

 

    indicator_cols = [

        col

        for col in retained_cols

        if 0.01 < missing_rates[col] < 0.90

        and col.startswith(INDICATOR_PREFIXES)

        and col not in PROTECTED

    ]

 

    # Detect non-numeric columns directly.

    # This handles pandas object and string dtypes.

    categorical_cols = [

        col

        for col in retained_cols

        if not is_numeric_dtype(train[col])

        and col not in PROTECTED

    ]

 

    category_maps = {}

 

    for col in categorical_cols:

        # Missing text values receive their own category.

        values = (

            train[col]

            .astype("string")

            .fillna("__missing__")

        )

 

        categories = sorted(

            set(values.tolist()) | {"__missing__"}

        )

 

        category_maps[col] = {

            value: code

            for code, value in enumerate(categories)

        }

 

    preprocessing = {

        "version": "train_only_v2",

        "retained_cols": retained_cols,

        "dropped_cols": dropped_cols,

        "indicator_cols": indicator_cols,

        "categorical_cols": categorical_cols,

        "category_maps": category_maps,

        "numeric_missing_sentinel": SENTINEL,

        "unknown_category_code": -1,

    }

 

    print("\nPreprocessing learned from training only:")

    print(f"Dropped columns: {len(dropped_cols)}")

    print(f"Missing indicators: {len(indicator_cols)}")

    print(f"Categorical columns: {len(categorical_cols)}")

 

    return preprocessing

 

 

def transform(part, preprocessing):

    """Apply saved rules without learning anything from this split."""

    result = part[

        preprocessing["retained_cols"]

    ].copy()

 

    # Capture missingness BEFORE replacing missing values.

    indicators = pd.DataFrame(

        {

            f"{col}_missing": (

                result[col].isna().astype(np.int8)

            )

            for col in preprocessing["indicator_cols"]

        },

        index=result.index,

    )

 

    # Training mappings are reused for validation and test.

    for col in preprocessing["categorical_cols"]:

        values = (

            result[col]

            .astype("string")

            .fillna("__missing__")

        )

 

        result[col] = (

            values

            .map(preprocessing["category_maps"][col])

            .fillna(-1)

            .astype(np.int32)

        )

 

    numeric_cols = [

        col

        for col in result.columns

        if is_numeric_dtype(result[col])

        and col not in PROTECTED

    ]

 

    if numeric_cols:

        result[numeric_cols] = (

            result[numeric_cols].fillna(SENTINEL)

        )

 

    result = pd.concat(

        [result, indicators],

        axis=1,

    )

 

    # Shrink ordinary numeric features.

    # Preserve exact grouping inputs and time/amount columns.

    keep_exact = PROTECTED | {"card1", "addr1", "D1"}

 

    float_cols = [

        col

        for col in result.select_dtypes(

            include=["float64"]

        ).columns

        if col not in keep_exact

    ]

 

    if float_cols:

        result = result.astype(

            {col: "float32" for col in float_cols}

        )

 

    if result.isna().any().any():

        bad_cols = result.columns[

            result.isna().any()

        ].tolist()

        raise ValueError(

            f"Unexpected missing values: {bad_cols}"

        )

 

    return result

 

 

def save_split(name, part):

    excluded = {

        "TransactionID",

        "TransactionDT",

        "isFraud",

        "day",

        "day_bin",

    }

 

    feature_cols = [

        col

        for col in part.columns

        if col not in excluded

    ]

 

    y = part["isFraud"].to_numpy(dtype=np.int8)

 

    part.to_parquet(

        PROCESSED_DIR / f"{name}_full.parquet",

        index=False,

    )

 

    part[feature_cols].to_parquet(

        PROCESSED_DIR / f"X_{name}.parquet",

        index=False,

    )

 

    np.save(

        PROCESSED_DIR / f"y_{name}.npy",

        y,

    )

 

    print(

        f"Saved {name}: "

        f"{len(part):,} rows, {len(feature_cols)} features"

    )

 

 

def main():

    print("STEP 3: TRAIN-ONLY PREPROCESSING")

 

    splits = load_and_split()

 

    preprocessing = fit_preprocessing(

        splits["train"]

    )

 

    expected_columns = None

 

    for name in ["train", "val", "test"]:

        transformed = transform(

            splits.pop(name),

            preprocessing,

        )

 

        columns = transformed.columns.tolist()

 

        if expected_columns is None:

            expected_columns = columns

        elif columns != expected_columns:

            raise ValueError(

                "Processed split schemas do not match."

            )

 

        save_split(name, transformed)

        del transformed

 

    with open(

        MODELS_DIR / "preprocessing.pkl", "wb"

    ) as file:

        pickle.dump(preprocessing, file)

 

    # Retain the filename for compatibility.

    # Contents are now dictionaries, not LabelEncoder objects.

    with open(

        MODELS_DIR / "label_encoders.pkl", "wb"

    ) as file:

        pickle.dump(

            preprocessing["category_maps"],

            file,

        )

 

    print("\nSTEP 3 CORRECTION COMPLETE")

    print("Now rerun build_features.py.")

 

 

if __name__ == "__main__":

    main()