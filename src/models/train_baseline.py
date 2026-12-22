# src/models/train_baseline.py

"""

STEP 5: Focused numeric Logistic Regression baseline.

 

Training:

    Fit imputation, scaling and model on training only.

 

Validation:

    Apply the fitted pipeline without updating it.

 

Test:

    Not loaded in this script.

"""


from pathlib import Path

import json

import pickle

import warnings


import numpy as np

import pandas as pd

import matplotlib.pyplot as plt


from sklearn.exceptions import ConvergenceWarning

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (

    average_precision_score,

    roc_auc_score,

    PrecisionRecallDisplay,

)

from sklearn.pipeline import Pipeline

from sklearn.preprocessing import StandardScaler


# ============================================================

# PATHS

# ============================================================


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

PLOT_DIR = ROOT / "outputs" / "plots"

METRIC_DIR = ROOT / "outputs" / "metrics"


for directory in [MODEL_DIR, PLOT_DIR, METRIC_DIR]:

    directory.mkdir(parents=True, exist_ok=True)


# ============================================================

# NUMERIC BASELINE FEATURES

# ============================================================


CANDIDATE_FEATURES = [

    # Current-transaction transformations

    "amt_log",

    "amt_cents",

    "hour",

    "dow",

    "D1n",



    # Original anonymized count signals

    "C1",

    "C2",

    "C3",

    "C4",

    "C5",

    "C6",



    # Original anonymized time-delta signals

    "D1",

    "D2",

    "D3",

    "D4",

    "D10",

    "D15",



    # Recent historical activity

    "uid_cnt_1h",

    "uid_cnt_24h",

    "uid_sum_24h",

    "uid_cnt_7d",

    "uid_sum_7d",

    "uid_amt_vs_avg_24h",

    "uid_secs_since_last",



    # Past-only occurrence counts

    "card1_freq",

    "addr1_freq",

    "P_emaildomain_freq",

    "DeviceInfo_freq",

    "uid_freq",



    # Past-only amount profile

    "uid_amt_mean",

    "uid_amt_std",

    "amt_vs_uid_mean",



    # Existing missingness indicator

    "addr1_missing",

]


# ============================================================

# LOAD SELECTED INPUTS

# ============================================================


def load_inputs(split, feature_cols):

    X = pd.read_parquet(

        DATA_DIR / f"X_{split}_fe.parquet",

        columns=feature_cols,

    ).astype(np.float64)

    y = np.load(

        DATA_DIR / f"y_{split}.npy"

    ).astype(np.int8)

    if len(X) != len(y):

        raise ValueError(

            f"Feature and label lengths differ in {split}."

        )

    if set(np.unique(y)) != {0, 1}:

        raise ValueError(

            f"Expected both target classes in {split}."

        )

    # Restore missingness for this baseline's own imputer.

    X = X.replace(-999, np.nan)

    # Infinite values indicate an upstream problem.

    if np.isinf(X.to_numpy()).any():

        raise ValueError(

            f"Infinite feature values found in {split}."

        )

    return X, y


# ============================================================

# MAIN

# ============================================================


def main():

    print("=" * 60)

    print("STEP 5: LOGISTIC REGRESSION BASELINE")

    print("=" * 60)

    # Only load pickle files created by your own trusted scripts.

    with open(

        MODEL_DIR / "fe_artifacts.pkl", "rb"

    ) as file:

        feature_artifacts = pickle.load(file)

    with open(

        MODEL_DIR / "preprocessing.pkl", "rb"

    ) as file:

        preprocessing = pickle.load(file)

    if feature_artifacts.get("version") != "past_only_v2":

        raise ValueError(

            "Rerun the updated Step 4 script first."

        )

    if preprocessing.get("version") != "train_only_v2":

        raise ValueError(

            "Rerun corrected Step 3, then Step 4."

        )

    available = set(feature_artifacts["feature_cols"])

    feature_cols = [

        col

        for col in CANDIDATE_FEATURES

        if col in available

    ]

    skipped = [

        col

        for col in CANDIDATE_FEATURES

        if col not in available

    ]

    if not feature_cols:

        raise ValueError("No baseline features were found.")

    print(f"\nUsing {len(feature_cols)} input features:")

    print(feature_cols)

    if skipped:

        print(f"\nUnavailable features skipped: {skipped}")

    # Deliberately load training and validation only.

    X_train, y_train = load_inputs(

        "train", feature_cols

    )

    X_val, y_val = load_inputs(

        "val", feature_cols

    )

    print(f"\nTraining shape:   {X_train.shape}")

    print(f"Validation shape: {X_val.shape}")

    print(

        f"Training fraud prevalence: "

        f"{y_train.mean():.4%}"

    )

    print(

        "\nFeatures containing missing values in training:",

        int(X_train.isna().any().sum()),

    )

    # All fitted transformations and the model are kept together.

    pipeline = Pipeline([

        (

            "imputer",

            SimpleImputer(

                strategy="median",

                add_indicator=True,

                keep_empty_features=True,

            ),

        ),

        (

            "scaler",

            StandardScaler(),

        ),

        (

            "classifier",

            LogisticRegression(

                solver="lbfgs",

                class_weight="balanced",

                C=1.0,

                max_iter=2000,

            ),

        ),

    ])

    print("\nFitting imputer, scaler and model...")

    with warnings.catch_warnings(record=True) as captured:

        warnings.simplefilter("always")

        pipeline.fit(X_train, y_train)

    converged = True

    for warning in captured:

        print(

            f"Training warning: "

            f"{warning.category.__name__}: "

            f"{warning.message}"

        )

        if issubclass(

            warning.category, ConvergenceWarning

        ):

            converged = False

    # The fitted pipeline transforms validation without refitting.

    # Column 1 corresponds to target class 1: fraud.

    val_scores = pipeline.predict_proba(X_val)[:, 1]

    if not np.isfinite(val_scores).all():

        raise ValueError("Invalid validation scores.")

    # Threshold-independent ranking metrics.

    ap = average_precision_score(

        y_val, val_scores

    )

    roc_auc = roc_auc_score(

        y_val, val_scores

    )

    prevalence = float(y_val.mean())

    classifier = pipeline.named_steps["classifier"]

    transformed_features = (

        pipeline.named_steps["imputer"]

        .get_feature_names_out(feature_cols)

    )

    print("\n" + "=" * 60)

    print("VALIDATION RESULTS")

    print("=" * 60)

    print(f"Fraud prevalence:  {prevalence:.6f}")

    print(f"Average precision: {ap:.6f}")

    print(f"ROC AUC:           {roc_auc:.6f}")

    print(f"Converged:         {converged}")

    print(

        "Optimizer iterations:",

        classifier.n_iter_.tolist(),

    )

    print(

        "Features after adding missing indicators:",

        len(transformed_features),

    )

    # Save preprocessing and classifier together.

    artifact = {

        "pipeline": pipeline,

        "feature_cols": feature_cols,

        "missing_sentinel": -999.0,

        "feature_artifact_version": "past_only_v2",

        "preprocessing_version": "train_only_v2",

    }

    with open(

        MODEL_DIR / "baseline_logreg.pkl", "wb"

    ) as file:

        pickle.dump(artifact, file)

    np.save(

        DATA_DIR / "baseline_val_scores.npy",

        val_scores,

    )

    metrics = {

        "model": "focused_numeric_logistic_regression",

        "split": "validation",

        "input_feature_count": len(feature_cols),

        "transformed_feature_count": len(

            transformed_features

        ),

        "average_precision": float(ap),

        "roc_auc": float(roc_auc),

        "fraud_prevalence": prevalence,

        "converged": converged,

        "iterations": int(classifier.n_iter_[0]),

    }

    with open(

        METRIC_DIR / "baseline_validation.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(metrics, file, indent=2)

    # Save coefficients for inspection.

    # These are associations, not causal effects.

    coefficients = pd.DataFrame({

        "feature": transformed_features,

        "coefficient": classifier.coef_[0],

    })

    coefficients["absolute_coefficient"] = (

        coefficients["coefficient"].abs()

    )

    coefficients = coefficients.sort_values(

        "absolute_coefficient",

        ascending=False,

    )

    coefficients.to_csv(

        METRIC_DIR / "baseline_coefficients.csv",

        index=False,

    )

    print("\nLargest absolute coefficients:")

    print(

        coefficients.head(10).to_string(index=False)

    )

    # Precision-recall plot on validation only.

    fig, ax = plt.subplots(figsize=(8, 5))

    PrecisionRecallDisplay.from_predictions(

        y_val,

        val_scores,

        name="Logistic Regression",

        ax=ax,

    )

    ax.axhline(

        prevalence,

        color="gray",

        linestyle="--",

        label=f"Prevalence reference: {prevalence:.3f}",

    )

    ax.set_title(

        "Validation precision-recall curve"

    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / "baseline_validation_pr.png",

        dpi=150,

    )

    plt.close(fig)

    print("\nSaved:")

    print("outputs/models/baseline_logreg.pkl")

    print("data/processed/baseline_val_scores.npy")

    print("outputs/metrics/baseline_validation.json")

    print("outputs/metrics/baseline_coefficients.csv")

    print("outputs/plots/baseline_validation_pr.png")

    print("\nFinal test data was not loaded.")

    if not converged:

        print(

            "\nOptimization did not converge. "

            "Share the output before continuing."

        )

    print("\nSTEP 5 COMPLETE")


if __name__ == "__main__":

    main()
