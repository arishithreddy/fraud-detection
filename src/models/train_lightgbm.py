# src/models/train_lightgbm.py

"""

STEP 6A: Untuned LightGBM comparisons.

 

Experiments:

    1. Same 33 features as Logistic Regression.

    2. Full prepared feature set.

 

Training:

    Training rows only.

 

Model selection:

    Early stopping using validation average precision.

 

Final test:

    Not loaded.

"""


from pathlib import Path

import gc

import json

import os

import pickle


import lightgbm as lgb

import matplotlib.pyplot as plt

import numpy as np

import pandas as pd


from sklearn.metrics import (

    average_precision_score,

    roc_auc_score,

    PrecisionRecallDisplay,

)


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

METRIC_DIR = ROOT / "outputs" / "metrics"

PLOT_DIR = ROOT / "outputs" / "plots"


for directory in [MODEL_DIR, METRIC_DIR, PLOT_DIR]:

    directory.mkdir(parents=True, exist_ok=True)


N_THREADS = min(4, os.cpu_count() or 1)


def load_pickle(path):

    # Only load artifacts created by your own trusted scripts.

    with open(path, "rb") as file:

        return pickle.load(file)


def load_inputs(split, feature_cols, categorical_cols):
    """

    Read selected columns only.



    Numeric missing sentinels become NaN.

    Categorical codes remain integer identifiers.

    """

    X = pd.read_parquet(

        DATA_DIR / f"X_{split}_fe.parquet",

        columns=feature_cols,

    )

    categorical_set = set(categorical_cols)

    # Transform columns individually to limit temporary memory.

    for col in feature_cols:

        if col in categorical_set:

            X[col] = X[col].astype(np.int32)

        else:

            X[col] = (

                X[col]

                .replace(-999, np.nan)

                .astype(np.float32)

            )

        values = X[col].to_numpy(dtype=np.float64)

        if np.isinf(values).any():

            raise ValueError(

                f"Infinite values found in {split}: {col}"

            )

    y = np.load(

        DATA_DIR / f"y_{split}.npy"

    ).astype(np.int8)

    if len(X) != len(y):

        raise ValueError(

            f"Feature and label lengths differ in {split}."

        )

    if set(np.unique(y)) != {0, 1}:

        raise ValueError(

            f"Expected both classes in {split}."

        )

    return X, y


def average_precision_metric(y_true, y_scores):
    """

    LightGBM custom evaluation metric.



    Return:

        metric name, metric value, higher-is-better flag.

    """

    score = average_precision_score(y_true, y_scores)

    return "average_precision", score, True


def train_experiment(

    experiment_name,

    feature_cols,

    all_categorical_cols,

):

    categorical_cols = [

        col

        for col in feature_cols

        if col in all_categorical_cols

    ]

    print("\n" + "=" * 60)

    print(f"EXPERIMENT: {experiment_name}")

    print("=" * 60)

    print(f"Input features: {len(feature_cols)}")

    print(f"Categorical features: {len(categorical_cols)}")

    print(f"CPU threads: {N_THREADS}")

    X_train, y_train = load_inputs(

        "train",

        feature_cols,

        categorical_cols,

    )

    X_val, y_val = load_inputs(

        "val",

        feature_cols,

        categorical_cols,

    )

    print(f"Training shape: {X_train.shape}")

    print(f"Validation shape: {X_val.shape}")

    model = lgb.LGBMClassifier(

        objective="binary",



        # Disable the default evaluation metric.

        # Early stopping uses our custom average precision.

        metric="None",



        n_estimators=2000,

        learning_rate=0.03,

        num_leaves=31,

        min_child_samples=100,



        colsample_bytree=0.8,

        reg_lambda=1.0,



        class_weight="balanced",



        random_state=42,

        n_jobs=N_THREADS,

        verbosity=-1,

    )

    model.fit(

        X_train,

        y_train,

        eval_set=[(X_val, y_val)],

        eval_metric=average_precision_metric,

        categorical_feature=categorical_cols,

        callbacks=[

            lgb.early_stopping(

                stopping_rounds=100,

                first_metric_only=True,

                verbose=True,

            ),

            lgb.log_evaluation(period=100),

        ],

    )

    best_iteration = int(model.best_iteration_)

    val_scores = model.predict_proba(

        X_val,

        num_iteration=best_iteration,

    )[:, 1]

    if not np.isfinite(val_scores).all():

        raise ValueError("Invalid validation predictions.")

    ap = average_precision_score(y_val, val_scores)

    roc_auc = roc_auc_score(y_val, val_scores)

    metrics = {

        "model": experiment_name,

        "split": "validation",

        "input_feature_count": len(feature_cols),

        "categorical_feature_count": len(categorical_cols),

        "best_iteration": best_iteration,

        "average_precision": float(ap),

        "roc_auc": float(roc_auc),

        "fraud_prevalence": float(y_val.mean()),

    }

    print("\nVALIDATION RESULTS")

    print(f"Best iteration:    {best_iteration}")

    print(f"Average precision: {ap:.6f}")

    print(f"ROC AUC:           {roc_auc:.6f}")

    artifact = {

        "model": model,

        "feature_cols": feature_cols,

        "categorical_cols": categorical_cols,

        "best_iteration": best_iteration,

        "numeric_missing_sentinel": -999.0,

        "feature_artifact_version": "past_only_v2",

        "preprocessing_version": "train_only_v2",

    }

    with open(

        MODEL_DIR / f"{experiment_name}.pkl",

        "wb",

    ) as file:

        pickle.dump(artifact, file)

    # Save the native LightGBM model too.

    model.booster_.save_model(

        str(MODEL_DIR / f"{experiment_name}.txt"),

        num_iteration=best_iteration,

    )

    np.save(

        DATA_DIR / f"{experiment_name}_val_scores.npy",

        val_scores,

    )

    with open(

        METRIC_DIR / f"{experiment_name}_validation.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(metrics, file, indent=2)

    # Gain measures reduction in the training objective

    # attributed to splits using a feature.

    # It is not causal importance and is not SHAP.

    importance = pd.DataFrame({

        "feature": feature_cols,

        "gain": model.booster_.feature_importance(

            importance_type="gain",

            iteration=best_iteration,

        ),

    }).sort_values("gain", ascending=False)

    importance.to_csv(

        METRIC_DIR / f"{experiment_name}_importance.csv",

        index=False,

    )

    print("\nTop 10 features by training gain:")

    print(importance.head(10).to_string(index=False))

    fig, ax = plt.subplots(figsize=(8, 5))

    PrecisionRecallDisplay.from_predictions(

        y_val,

        val_scores,

        name=experiment_name,

        ax=ax,

    )

    ax.axhline(

        y_val.mean(),

        color="gray",

        linestyle="--",

        label="Fraud prevalence reference",

    )

    ax.set_title("Validation precision-recall curve")

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / f"{experiment_name}_validation_pr.png",

        dpi=150,

    )

    plt.close(fig)

    # Release this experiment's data before loading the next.

    del X_train, X_val, y_train, y_val

    del model, artifact, val_scores

    gc.collect()

    return metrics


def main():

    print("STEP 6A: LIGHTGBM COMPARISONS")

    preprocessing = load_pickle(

        MODEL_DIR / "preprocessing.pkl"

    )

    feature_artifacts = load_pickle(

        MODEL_DIR / "fe_artifacts.pkl"

    )

    baseline_artifact = load_pickle(

        MODEL_DIR / "baseline_logreg.pkl"

    )

    if preprocessing.get("version") != "train_only_v2":

        raise ValueError("Run corrected Step 3 first.")

    if feature_artifacts.get("version") != "past_only_v2":

        raise ValueError("Run updated Step 4 first.")

    same_features = baseline_artifact["feature_cols"]

    full_features = feature_artifacts["feature_cols"]

    all_categorical_cols = set(

        preprocessing["categorical_cols"]

    )

    same_metrics = train_experiment(

        "lightgbm_same_features",

        same_features,

        all_categorical_cols,

    )

    full_metrics = train_experiment(

        "lightgbm_full_features",

        full_features,

        all_categorical_cols,

    )

    with open(

        METRIC_DIR / "baseline_validation.json",

        "r",

        encoding="utf-8",

    ) as file:

        baseline_metrics = json.load(file)

    comparison = pd.DataFrame([

        {

            "model": "Logistic Regression",

            "features": baseline_metrics[

                "input_feature_count"

            ],

            "average_precision": baseline_metrics[

                "average_precision"

            ],

            "roc_auc": baseline_metrics["roc_auc"],

        },

        {

            "model": "LightGBM same features",

            "features": same_metrics[

                "input_feature_count"

            ],

            "average_precision": same_metrics[

                "average_precision"

            ],

            "roc_auc": same_metrics["roc_auc"],

        },

        {

            "model": "LightGBM full features",

            "features": full_metrics[

                "input_feature_count"

            ],

            "average_precision": full_metrics[

                "average_precision"

            ],

            "roc_auc": full_metrics["roc_auc"],

        },

    ])

    comparison.to_csv(

        METRIC_DIR / "model_comparison_step6a.csv",

        index=False,

    )

    print("\n" + "=" * 60)

    print("MODEL COMPARISON — VALIDATION")

    print("=" * 60)

    print(comparison.round(6).to_string(index=False))

    print("\nFinal test data was not loaded.")

    print("STEP 6A COMPLETE")


if __name__ == "__main__":

    main()
