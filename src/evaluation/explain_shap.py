# src/evaluation/explain_shap.py

"""

STEP 9: Explain the selected LightGBM model.

 

Uses:

    A random validation sample for global explanations.

    Three selected validation examples for local explanations.

 

TreeSHAP:

    Calculated by LightGBM's built-in pred_contrib interface.

 

Output space:

    Raw model score, or log-odds, not probability contributions.

 

No retraining or threshold changes.

"""


import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import json

import pickle


import matplotlib

matplotlib.use("Agg")


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

SHAP_DIR = ROOT / "outputs" / "shap"


SHAP_DIR.mkdir(parents=True, exist_ok=True)


GLOBAL_SAMPLE_SIZE = 200

CONTRIBUTION_BATCH_SIZE = 25

SEED = 42


def prepare_inputs(frame, feature_cols, categorical_cols):
    """Match the selected LightGBM model's input preparation."""

    result = frame[feature_cols].copy()

    categorical_set = set(categorical_cols)

    for col in feature_cols:

        if col in categorical_set:

            result[col] = result[col].astype(np.int32)

        else:

            result[col] = (

                result[col]

                .replace(-999, np.nan)

                .astype(np.float32)

            )

    return result


def calculate_contributions(booster, X, best_iteration):
    """Calculate TreeSHAP contributions in small batches."""

    batches = []

    for start in range(0, len(X), CONTRIBUTION_BATCH_SIZE):

        end = min(

            start + CONTRIBUTION_BATCH_SIZE,

            len(X),

        )

        contributions = booster.predict(

            X.iloc[start:end],

            pred_contrib=True,

            num_iteration=best_iteration,

        )

        batches.append(np.asarray(contributions))

        print(

            f"Explained transactions {start + 1} to {end} "

            f"of {len(X)}"

        )

    return np.vstack(batches)


def main():

    print("STEP 9: LIGHTGBM SHAP EXPLANATIONS")

    # Only load artifacts created by your own trusted scripts.

    with open(

        MODEL_DIR / "lightgbm_selected.pkl", "rb"

    ) as file:

        artifact = pickle.load(file)

    with open(

        ROOT / "outputs" / "metrics"

        / "lightgbm_operating_point.json",

        "r",

        encoding="utf-8",

    ) as file:

        operating_point = json.load(file)

    feature_cols = artifact["feature_cols"]

    categorical_cols = artifact["categorical_cols"]

    best_iteration = int(artifact["best_iteration"])

    booster = artifact["model"].booster_

    threshold = float(operating_point["threshold"])

    y = np.load(DATA_DIR / "y_val.npy").astype(np.int8)

    saved_scores = np.load(

        DATA_DIR / "lightgbm_selected_val_scores.npy"

    )

    if len(y) != len(saved_scores):

        raise ValueError("Validation label and score lengths differ.")

    alerts = saved_scores >= threshold

    example_masks = {

        "true_positive": (y == 1) & alerts,

        "false_positive": (y == 0) & alerts,

        "false_negative": (y == 1) & ~alerts,

    }

    example_indices = {}

    for name, mask in example_masks.items():

        candidates = np.flatnonzero(mask)

        if len(candidates) == 0:

            print(f"No {name} example available.")

            continue

        # Pick the highest-scoring transaction in this group.

        selected = candidates[

            np.argmax(saved_scores[candidates])

        ]

        example_indices[name] = int(selected)

    rng = np.random.default_rng(SEED)

    global_indices = rng.choice(

        len(y),

        size=min(GLOBAL_SAMPLE_SIZE, len(y)),

        replace=False,

    )

    # Keep random sample first, then any extra local examples.

    selected_indices = list(map(int, global_indices))

    for index in example_indices.values():

        if index not in selected_indices:

            selected_indices.append(index)

    position_lookup = {

        row_index: position

        for position, row_index in enumerate(selected_indices)

    }

    print(f"Selected model trees: {best_iteration}")

    print(f"Global sample size: {len(global_indices)}")

    print(f"Total transactions to explain: {len(selected_indices)}")

    # Load the validation feature file, then retain selected rows.

    frame = pd.read_parquet(

        DATA_DIR / "X_val_fe.parquet",

        columns=feature_cols,

    )

    sampled_frame = frame.iloc[selected_indices].copy()

    del frame

    X = prepare_inputs(

        sampled_frame,

        feature_cols,

        categorical_cols,

    )

    del sampled_frame

    contributions = calculate_contributions(

        booster,

        X,

        best_iteration,

    )

    expected_shape = (len(X), len(feature_cols) + 1)

    if contributions.shape != expected_shape:

        raise ValueError(

            f"Unexpected contribution shape: "

            f"{contributions.shape}, expected {expected_shape}"

        )

    shap_values = contributions[:, :-1]

    base_values = contributions[:, -1]

    raw_scores = booster.predict(

        X,

        raw_score=True,

        num_iteration=best_iteration,

    )

    reconstructed_raw = (

        base_values + shap_values.sum(axis=1)

    )

    np.testing.assert_allclose(

        reconstructed_raw,

        raw_scores,

        rtol=1e-5,

        atol=1e-6,

    )

    model_scores = artifact["model"].predict_proba(

        X,

        num_iteration=best_iteration,

    )[:, 1]

    np.testing.assert_allclose(

        model_scores,

        saved_scores[selected_indices],

        rtol=1e-5,

        atol=1e-7,

    )

    print("\nChecks passed:")

    print("- SHAP contributions reconstruct raw predictions.")

    print("- Predictions match the saved validation scores.")

    explanation = shap.Explanation(

        values=shap_values,

        base_values=base_values,

        data=X.to_numpy(dtype=np.float64),

        feature_names=feature_cols,

    )

    global_count = len(global_indices)

    global_explanation = explanation[:global_count]

    # --------------------------------------------------------

    # GLOBAL IMPORTANCE

    # --------------------------------------------------------

    mean_absolute_shap = np.abs(

        shap_values[:global_count]

    ).mean(axis=0)

    importance = pd.DataFrame({

        "feature": feature_cols,

        "mean_absolute_shap_raw": mean_absolute_shap,

    }).sort_values(

        "mean_absolute_shap_raw",

        ascending=False,

    )

    importance.to_csv(

        SHAP_DIR / "global_shap_importance.csv",

        index=False,

    )

    shap.plots.bar(

        global_explanation,

        max_display=20,

        show=False,

    )

    plt.title("Global SHAP importance: validation sample")

    plt.tight_layout()

    plt.savefig(

        SHAP_DIR / "global_shap_bar.png",

        dpi=150,

        bbox_inches="tight",

    )

    plt.close("all")

    shap.plots.beeswarm(

        global_explanation,

        max_display=20,

        show=False,

    )

    plt.title("SHAP contributions: validation sample")

    plt.tight_layout()

    plt.savefig(

        SHAP_DIR / "global_shap_beeswarm.png",

        dpi=150,

        bbox_inches="tight",

    )

    plt.close("all")

    print("\nTop 10 features by mean absolute SHAP:")

    print(importance.head(10).to_string(index=False))

    # --------------------------------------------------------

    # LOCAL EXAMPLES

    # --------------------------------------------------------

    local_reports = []

    for name, original_index in example_indices.items():

        position = position_lookup[original_index]

        shap.plots.waterfall(

            explanation[position],

            max_display=15,

            show=False,

        )

        plt.title(

            f"{name}: validation transaction explanation"

        )

        plt.tight_layout()

        plt.savefig(

            SHAP_DIR / f"{name}_waterfall.png",

            dpi=150,

            bbox_inches="tight",

        )

        plt.close("all")

        row_values = shap_values[position]

        top_positions = np.argsort(

            -np.abs(row_values)

        )[:10]

        top_features = []

        for feature_position in top_positions:

            value = float(

                X.iloc[position, feature_position]

            )

            contribution = float(

                row_values[feature_position]

            )

            top_features.append({

                "feature": feature_cols[feature_position],

                "model_input_value": (

                    value if np.isfinite(value) else None

                ),

                "shap_raw_contribution": contribution,

                "direction": (

                    "raises_score"

                    if contribution > 0

                    else "lowers_score"

                    if contribution < 0

                    else "no_contribution"

                ),

            })

        report = {

            "example_type": name,

            "validation_row_index": original_index,

            "actual_label": int(y[original_index]),

            "model_score": float(model_scores[position]),

            "threshold": threshold,

            "alert": bool(

                model_scores[position] >= threshold

            ),

            "base_raw_score": float(base_values[position]),

            "raw_score": float(raw_scores[position]),

            "contribution_space": "raw_log_odds",

            "top_features": top_features,

        }

        local_reports.append(report)

        print(f"\n{name.upper()}")

        print(

            f"Actual label: {report['actual_label']} | "

            f"Score: {report['model_score']:.6f} | "

            f"Alert: {report['alert']}"

        )

        print(

            pd.DataFrame(top_features)[

                [

                    "feature",

                    "model_input_value",

                    "shap_raw_contribution",

                    "direction",

                ]

            ].head(5).to_string(index=False)

        )

    with open(

        SHAP_DIR / "local_explanations.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(local_reports, file, indent=2)

    metadata = {

        "dataset": "validation",

        "global_sample_size": global_count,

        "seed": SEED,

        "best_iteration": best_iteration,

        "contribution_space": "raw_log_odds",

        "method": "LightGBM native TreeSHAP",

        "global_sample_row_indices": list(

            map(int, global_indices)

        ),

    }

    with open(

        SHAP_DIR / "explanation_metadata.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(metadata, file, indent=2)

    print("\nSaved explanations to outputs/shap/")

    print("No retraining or threshold changes were performed.")

    print("STEP 9 COMPLETE")


if __name__ == "__main__":

    main()
