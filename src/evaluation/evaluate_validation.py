# src/evaluation/evaluate_validation.py

"""

STEP 8A: Validation evaluation and alert-threshold selection.

 

Uses:

    Saved selected-LightGBM validation scores.

    Validation labels.

 

Operating requirement:

    Maximize recall with validation FPR <= 1%.

 

Does not:

    Retrain the model.

    Load final test data.

    Calibrate probabilities.

"""


from pathlib import Path

import json


import matplotlib.pyplot as plt

import numpy as np

import pandas as pd


from sklearn.metrics import (

    average_precision_score,

    roc_auc_score,

    roc_curve,

    confusion_matrix,

    ConfusionMatrixDisplay,

    PrecisionRecallDisplay,

)


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

METRIC_DIR = ROOT / "outputs" / "metrics"

PLOT_DIR = ROOT / "outputs" / "plots"


for directory in [METRIC_DIR, PLOT_DIR]:

    directory.mkdir(parents=True, exist_ok=True)


TARGET_FPR = 0.01


# These are comparison points for reporting.

# Our selected operating requirement remains TARGET_FPR.

REPORT_FPR_LIMITS = [0.001, 0.005, 0.01, 0.02, 0.05]


def load_validation():

    scores = np.load(

        DATA_DIR / "lightgbm_selected_val_scores.npy"

    ).astype(np.float64)

    y = np.load(

        DATA_DIR / "y_val.npy"

    ).astype(np.int8)

    if scores.ndim != 1 or y.ndim != 1:

        raise ValueError("Expected one-dimensional scores and labels.")

    if len(scores) != len(y):

        raise ValueError("Score and label lengths differ.")

    if set(np.unique(y)) != {0, 1}:

        raise ValueError("Validation must contain both classes.")

    if not np.isfinite(scores).all():

        raise ValueError("Scores contain missing or infinite values.")

    if ((scores < 0) | (scores > 1)).any():

        raise ValueError("Expected model scores between zero and one.")

    return y, scores


def build_threshold_candidates(y, scores):
    """

    roc_curve evaluates score thresholds.



    drop_intermediate=False retains all distinct operating points,

    allowing an exact search over the observed score thresholds.

    """

    fpr, recall, thresholds = roc_curve(

        y,

        scores,

        drop_intermediate=False,

    )

    # Some sklearn versions use infinity for the no-alert threshold.

    # Replace it with a finite number strictly above all observed scores.

    thresholds = np.where(

        np.isfinite(thresholds),

        thresholds,

        np.nextafter(scores.max(), np.inf),

    )

    return pd.DataFrame({

        "threshold": thresholds,

        "fpr": fpr,

        "recall": recall,

    })


def select_threshold(candidates, fpr_limit):

    eligible = candidates.loc[

        candidates["fpr"] <= fpr_limit

    ]

    if eligible.empty:

        raise RuntimeError("No threshold satisfies the FPR limit.")

    # Highest recall first.

    # For equal recall, prefer the higher threshold.

    selected = eligible.sort_values(

        ["recall", "threshold"],

        ascending=[False, False],

    ).iloc[0]

    return float(selected["threshold"])


def threshold_metrics(y, scores, threshold):

    predictions = (scores >= threshold).astype(np.int8)

    tn, fp, fn, tp = confusion_matrix(

        y,

        predictions,

        labels=[0, 1],

    ).ravel()

    tn, fp, fn, tp = map(int, [tn, fp, fn, tp])

    alerts = tp + fp

    fraud_count = tp + fn

    legitimate_count = tn + fp

    return {

        "threshold": float(threshold),

        "true_positives": tp,

        "false_positives": fp,

        "false_negatives": fn,

        "true_negatives": tn,

        "precision": float(tp / alerts) if alerts else 0.0,

        "recall": float(tp / fraud_count),

        "false_positive_rate": float(fp / legitimate_count),

        "alert_count": alerts,

        "alert_rate": float(alerts / len(y)),

    }


def main():

    print("=" * 60)

    print("STEP 8A: VALIDATION THRESHOLD SELECTION")

    print("=" * 60)

    y, scores = load_validation()

    ap = float(average_precision_score(y, scores))

    auc = float(roc_auc_score(y, scores))

    print(f"Validation transactions: {len(y):,}")

    print(f"Fraudulent transactions: {int(y.sum()):,}")

    print(f"Legitimate transactions: {int((y == 0).sum()):,}")

    print(f"Average precision: {ap:.6f}")

    print(f"ROC AUC: {auc:.6f}")

    candidates = build_threshold_candidates(y, scores)

    selected_threshold = select_threshold(

        candidates,

        TARGET_FPR,

    )

    selected_metrics = threshold_metrics(

        y,

        scores,

        selected_threshold,

    )

    # Recheck the constraint using actual confusion-matrix counts.

    if selected_metrics["false_positive_rate"] > TARGET_FPR:

        raise RuntimeError(

            "Selected threshold violates the FPR requirement."

        )

    operating_point = {

        "model": "selected_lightgbm",

        "selection_split": "validation",

        "selection_rule": "maximize_recall_subject_to_fpr_limit",

        "target_false_positive_rate": TARGET_FPR,

        "decision_rule": "alert_if_score_greater_than_or_equal_to_threshold",

        "scores_calibrated": False,

        "validation_average_precision": ap,

        "validation_roc_auc": auc,

        **selected_metrics,

    }

    with open(

        METRIC_DIR / "lightgbm_operating_point.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(operating_point, file, indent=2)

    # Show how different investigation constraints affect results.

    report_rows = []

    for limit in REPORT_FPR_LIMITS:

        threshold = select_threshold(candidates, limit)

        metrics = threshold_metrics(y, scores, threshold)

        report_rows.append({

            "fpr_limit": limit,

            **metrics,

        })

    tradeoffs = pd.DataFrame(report_rows)

    tradeoffs.to_csv(

        METRIC_DIR / "validation_threshold_tradeoffs.csv",

        index=False,

    )

    candidates.to_csv(

        METRIC_DIR / "validation_threshold_candidates.csv",

        index=False,

    )

    print("\nSELECTED OPERATING POINT")

    print(f"Threshold: {selected_threshold:.10f}")

    print(

        "Achieved FPR: "

        f"{selected_metrics['false_positive_rate']:.4%}"

    )

    print(f"Recall: {selected_metrics['recall']:.4%}")

    print(f"Precision: {selected_metrics['precision']:.4%}")

    print(f"Alert rate: {selected_metrics['alert_rate']:.4%}")

    print(f"Alerts: {selected_metrics['alert_count']:,}")

    print(f"Fraud detected: {selected_metrics['true_positives']:,}")

    print(f"Fraud missed: {selected_metrics['false_negatives']:,}")

    print(

        "Legitimate transactions flagged: "

        f"{selected_metrics['false_positives']:,}"

    )

    print("\nTHRESHOLD TRADE-OFFS")

    print(

        tradeoffs[

            [

                "fpr_limit",

                "threshold",

                "false_positive_rate",

                "precision",

                "recall",

                "alert_count",

            ]

        ].round(6).to_string(index=False)

    )

    # Precision-recall curve with the selected operating point.

    fig, ax = plt.subplots(figsize=(8, 5))

    PrecisionRecallDisplay.from_predictions(

        y,

        scores,

        name="Selected LightGBM",

        ax=ax,

    )

    ax.scatter(

        selected_metrics["recall"],

        selected_metrics["precision"],

        color="red",

        s=65,

        zorder=5,

        label="Selected validation threshold",

    )

    ax.axhline(

        y.mean(),

        linestyle="--",

        color="gray",

        label="Fraud prevalence reference",

    )

    ax.set_title("Validation precision-recall operating point")

    ax.legend()

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / "validation_selected_pr.png",

        dpi=150,

    )

    plt.close(fig)

    # Confusion matrix at the selected threshold.

    predictions = (

        scores >= selected_threshold

    ).astype(np.int8)

    matrix = confusion_matrix(

        y,

        predictions,

        labels=[0, 1],

    )

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(

        confusion_matrix=matrix,

        display_labels=["Legitimate", "Fraud"],

    )

    display.plot(

        ax=ax,

        cmap="Blues",

        values_format="d",

        colorbar=False,

    )

    ax.set_title("Validation confusion matrix")

    fig.tight_layout()

    fig.savefig(

        PLOT_DIR / "validation_selected_confusion_matrix.png",

        dpi=150,

    )

    plt.close(fig)

    print("\nSaved operating threshold, metrics and plots.")

    print("Final test data was not loaded.")

    print("STEP 8A COMPLETE")


if __name__ == "__main__":

    main()
