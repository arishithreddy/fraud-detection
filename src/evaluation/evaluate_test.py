# src/evaluation/evaluate_test.py

"""

STEP 8B: Final chronological test evaluation.

 

Fixed before test evaluation:

    Selected LightGBM model.

    Selected number of trees.

    Validation-selected alert threshold.

 

No retraining or threshold optimization.

"""


from pathlib import Path

import json

import pickle


import matplotlib.pyplot as plt

import numpy as np

import pandas as pd


from sklearn.metrics import (

    average_precision_score,

    roc_auc_score,

    confusion_matrix,

    ConfusionMatrixDisplay,

    PrecisionRecallDisplay,

)


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

METRIC_DIR = ROOT / "outputs" / "metrics"

PLOT_DIR = ROOT / "outputs" / "plots"


for directory in [METRIC_DIR, PLOT_DIR]:

    directory.mkdir(parents=True, exist_ok=True)


def load_test_inputs(feature_cols, categorical_cols):

    X = pd.read_parquet(

        DATA_DIR / "X_test_fe.parquet",

        columns=feature_cols,

    )

    categorical_set = set(categorical_cols)

    # Match the selected LightGBM model's training preparation.

    for col in feature_cols:

        if col in categorical_set:

            X[col] = X[col].astype(np.int32)

        else:

            X[col] = (

                X[col]

                .replace(-999, np.nan)

                .astype(np.float32)

            )

        if np.isinf(

            X[col].to_numpy(dtype=np.float64)

        ).any():

            raise ValueError(

                f"Infinite test values found in {col}."

            )

    y = np.load(

        DATA_DIR / "y_test.npy"

    ).astype(np.int8)

    if len(X) != len(y):

        raise ValueError(

            "Test feature and label lengths differ."

        )

    if set(np.unique(y)) != {0, 1}:

        raise ValueError("Expected both test classes.")

    return X, y


def calculate_metrics(y, scores, threshold):

    predictions = (scores >= threshold).astype(np.int8)

    matrix = confusion_matrix(

        y, predictions, labels=[0, 1]

    )

    tn, fp, fn, tp = map(int, matrix.ravel())

    alerts = tp + fp

    metrics = {

        "average_precision": float(

            average_precision_score(y, scores)

        ),

        "roc_auc": float(

            roc_auc_score(y, scores)

        ),

        "fraud_prevalence": float(y.mean()),

        "threshold": float(threshold),

        "precision": float(tp / alerts) if alerts else 0.0,

        "recall": float(tp / (tp + fn)),

        "false_positive_rate": float(fp / (fp + tn)),

        "alert_rate": float(alerts / len(y)),

        "alert_count": alerts,

        "true_positives": tp,

        "false_positives": fp,

        "false_negatives": fn,

        "true_negatives": tn,

        "transaction_count": len(y),

    }

    return metrics, matrix


def main():

    print("=" * 60)

    print("STEP 8B: FIXED-MODEL TEST EVALUATION")

    print("=" * 60)

    # Only load trusted artifacts created by your own scripts.

    with open(

        MODEL_DIR / "lightgbm_selected.pkl", "rb"

    ) as file:

        artifact = pickle.load(file)

    with open(

        METRIC_DIR / "lightgbm_operating_point.json",

        "r",

        encoding="utf-8",

    ) as file:

        operating_point = json.load(file)

    if artifact.get("feature_artifact_version") != "past_only_v2":

        raise ValueError("Unexpected feature artifact version.")

    if artifact.get("preprocessing_version") != "train_only_v2":

        raise ValueError("Unexpected preprocessing version.")

    threshold = float(operating_point["threshold"])

    best_iteration = int(artifact["best_iteration"])

    print(f"Fixed threshold: {threshold:.10f}")

    print(f"Fixed best iteration: {best_iteration}")

    X_test, y_test = load_test_inputs(

        artifact["feature_cols"],

        artifact["categorical_cols"],

    )

    scores = artifact["model"].predict_proba(

        X_test,

        num_iteration=best_iteration,

    )[:, 1]

    if not np.isfinite(scores).all():

        raise ValueError("Invalid test prediction scores.")

    metrics, matrix = calculate_metrics(

        y_test, scores, threshold

    )

    target_fpr = float(

        operating_point["target_false_positive_rate"]

    )

    metrics.update({

        "model": "selected_lightgbm",

        "evaluation_split": "test",

        "threshold_selected_on": "validation",

        "target_validation_fpr": target_fpr,

        "test_fpr_within_validation_target": (

            metrics["false_positive_rate"] <= target_fpr

        ),

        "best_iteration": best_iteration,

        "scores_calibrated": False,

    })

    print("\nTEST RESULTS")

    print(f"Transactions: {len(y_test):,}")

    print(f"Fraud prevalence: {metrics['fraud_prevalence']:.4%}")

    print(f"Average precision: {metrics['average_precision']:.6f}")

    print(f"ROC AUC: {metrics['roc_auc']:.6f}")

    print(f"Recall: {metrics['recall']:.4%}")

    print(f"Precision: {metrics['precision']:.4%}")

    print(f"False-positive rate: {metrics['false_positive_rate']:.4%}")

    print(f"Alert rate: {metrics['alert_rate']:.4%}")

    print(f"Alerts: {metrics['alert_count']:,}")

    print(f"Fraud detected: {metrics['true_positives']:,}")

    print(f"Fraud missed: {metrics['false_negatives']:,}")

    print(

        "Legitimate transactions flagged:",

        f"{metrics['false_positives']:,}",

    )

    comparison = pd.DataFrame([

        {

            "split": "validation",

            "average_precision": operating_point[

                "validation_average_precision"

            ],

            "roc_auc": operating_point["validation_roc_auc"],

            "threshold": threshold,

            "precision": operating_point["precision"],

            "recall": operating_point["recall"],

            "false_positive_rate": operating_point[

                "false_positive_rate"

            ],

            "alert_count": operating_point["alert_count"],

        },

        {

            "split": "test",

            "average_precision": metrics["average_precision"],

            "roc_auc": metrics["roc_auc"],

            "threshold": threshold,

            "precision": metrics["precision"],

            "recall": metrics["recall"],

            "false_positive_rate": metrics[

                "false_positive_rate"

            ],

            "alert_count": metrics["alert_count"],

        },

    ])

    print("\nVALIDATION VERSUS TEST — SAME THRESHOLD")

    print(comparison.round(6).to_string(index=False))

    with open(

        METRIC_DIR / "lightgbm_test_results.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(metrics, file, indent=2)

    comparison.to_csv(

        METRIC_DIR / "validation_vs_test.csv",

        index=False,

    )

    np.save(

        DATA_DIR / "lightgbm_test_scores.npy",

        scores,

    )

    fig, ax = plt.subplots(figsize=(8, 5))

    PrecisionRecallDisplay.from_predictions(

        y_test,

        scores,

        name="Selected LightGBM",

        ax=ax,

    )

    ax.scatter(

        metrics["recall"],

        metrics["precision"],

        color="red",

        s=65,

        zorder=5,

        label="Fixed validation threshold",

    )

    ax.axhline(

        y_test.mean(),

        color="gray",

        linestyle="--",

        label="Test fraud prevalence",

    )

    ax.set_title("Final test precision-recall curve")

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / "test_precision_recall.png",

        dpi=150,

    )

    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(

        confusion_matrix=matrix,

        display_labels=["Legitimate", "Fraud"],

    ).plot(

        ax=ax,

        cmap="Blues",

        values_format="d",

        colorbar=False,

    )

    ax.set_title("Test confusion matrix — fixed threshold")

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / "test_confusion_matrix.png",

        dpi=150,

    )

    plt.close(fig)

    if metrics["false_positive_rate"] > target_fpr:

        print(

            "\nTest FPR exceeds the validation target. "

            "Report this honestly; do not retune on test."

        )

    else:

        print(

            "\nTest FPR also satisfies the numerical "

            "validation target."

        )

    print("\nNo model fitting or threshold search was performed.")

    print("STEP 8B COMPLETE")


if __name__ == "__main__":

    main()
