# src/models/tune_lightgbm.py

"""

STEP 6B: Bounded Optuna search for LightGBM.

 

Uses:

    Training data for fitting.

    Validation data for early stopping and trial selection.

 

Does not load:

    Final test data.

 

Preserves the existing full-feature model unless tuning improves AP.

"""


from pathlib import Path

import gc

import inspect

import json

import os

import pickle


import lightgbm as lgb

import numpy as np

import optuna

import pandas as pd


from sklearn.metrics import (

    average_precision_score,

    roc_auc_score,

)


ROOT = Path(__file__).resolve().parents[2]


DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "outputs" / "models"

METRIC_DIR = ROOT / "outputs" / "metrics"


for directory in [MODEL_DIR, METRIC_DIR]:

    directory.mkdir(parents=True, exist_ok=True)


TOTAL_TRIALS = 8

SEARCH_TIMEOUT_SECONDS = 2 * 60 * 60

N_THREADS = min(4, os.cpu_count() or 1)


STUDY_NAME = "lightgbm_past_only_v2_search1"


def load_pickle(path):

    # Only load pickle files created by your own trusted scripts.

    with open(path, "rb") as file:

        return pickle.load(file)


def load_inputs(split, feature_cols, categorical_cols):

    X = pd.read_parquet(

        DATA_DIR / f"X_{split}_fe.parquet",

        columns=feature_cols,

    )

    categorical_set = set(categorical_cols)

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

                f"Infinite values in {split}: {col}"

            )

    y = np.load(

        DATA_DIR / f"y_{split}.npy"

    ).astype(np.int8)

    if len(X) != len(y):

        raise ValueError(

            f"Feature and label lengths differ in {split}."

        )

    return X, y


def ap_metric(y_true, y_scores):

    return (

        "average_precision",

        average_precision_score(y_true, y_scores),

        True,

    )


def validation_arguments(X_val, y_val):
    """Support both old and new LightGBM validation interfaces."""

    parameters = inspect.signature(

        lgb.LGBMClassifier.fit

    ).parameters

    if "eval_X" in parameters and "eval_y" in parameters:

        return {

            "eval_X": X_val,

            "eval_y": y_val,

        }

    return {

        "eval_set": [(X_val, y_val)],

    }


def main():

    print("STEP 6B: OPTUNA LIGHTGBM SEARCH")

    preprocessing = load_pickle(

        MODEL_DIR / "preprocessing.pkl"

    )

    feature_artifacts = load_pickle(

        MODEL_DIR / "fe_artifacts.pkl"

    )

    if preprocessing.get("version") != "train_only_v2":

        raise ValueError("Correct Step 3 first.")

    if feature_artifacts.get("version") != "past_only_v2":

        raise ValueError("Run updated Step 4 first.")

    feature_cols = feature_artifacts["feature_cols"]

    categorical_cols = [

        col

        for col in feature_cols

        if col in preprocessing["categorical_cols"]

    ]

    X_train, y_train = load_inputs(

        "train", feature_cols, categorical_cols

    )

    X_val, y_val = load_inputs(

        "val", feature_cols, categorical_cols

    )

    print(f"Training shape: {X_train.shape}")

    print(f"Validation shape: {X_val.shape}")

    print(f"Categorical columns: {len(categorical_cols)}")

    # SQLite records completed trials so the search can be resumed.

    database_path = (

        METRIC_DIR / "optuna_lightgbm.sqlite3"

    ).resolve()

    storage_url = (

        "sqlite:///" + database_path.as_posix()

    )

    study = optuna.create_study(

        study_name=STUDY_NAME,

        storage=storage_url,

        load_if_exists=True,

        direction="maximize",

        sampler=optuna.samplers.TPESampler(seed=42),



        # This first search uses early stopping but no trial pruning.

        pruner=optuna.pruners.NopPruner(),

    )

    # Guard against accidentally reusing a study with a new schema.

    saved_features = study.user_attrs.get("feature_cols")

    if saved_features is None:

        study.set_user_attr("feature_cols", feature_cols)

    elif saved_features != feature_cols:

        raise ValueError(

            "Study feature schema changed. "

            "Use a new STUDY_NAME."

        )

    def objective(trial):

        parameters = {

            "num_leaves": trial.suggest_int(

                "num_leaves", 16, 96

            ),

            "min_child_samples": trial.suggest_int(

                "min_child_samples", 50, 400

            ),

            "colsample_bytree": trial.suggest_float(

                "colsample_bytree", 0.65, 1.0

            ),

            "subsample": trial.suggest_float(

                "subsample", 0.70, 1.0

            ),

            "reg_alpha": trial.suggest_float(

                "reg_alpha", 1e-4, 10.0, log=True

            ),

            "reg_lambda": trial.suggest_float(

                "reg_lambda", 1e-3, 20.0, log=True

            ),

        }

        model = lgb.LGBMClassifier(

            objective="binary",

            metric="None",



            n_estimators=4000,

            learning_rate=0.03,



            # Enables row subsampling.

            subsample_freq=1,



            class_weight="balanced",

            random_state=42,

            n_jobs=N_THREADS,

            verbosity=-1,



            **parameters,

        )

        model.fit(

            X_train,

            y_train,

            **validation_arguments(X_val, y_val),

            eval_metric=ap_metric,

            categorical_feature=categorical_cols,

            callbacks=[

                lgb.early_stopping(

                    stopping_rounds=100,

                    first_metric_only=True,

                    verbose=False,

                ),

                lgb.log_evaluation(period=500),

            ],

        )

        best_iteration = int(model.best_iteration_)

        scores = model.predict_proba(

            X_val,

            num_iteration=best_iteration,

        )[:, 1]

        ap = float(

            average_precision_score(y_val, scores)

        )

        roc_auc = float(

            roc_auc_score(y_val, scores)

        )

        trial.set_user_attr(

            "best_iteration", best_iteration

        )

        trial.set_user_attr("roc_auc", roc_auc)

        # Save each completed candidate so we do not need to

        # retrain the selected trial.

        artifact = {

            "model": model,

            "feature_cols": feature_cols,

            "categorical_cols": categorical_cols,

            "best_iteration": best_iteration,

            "numeric_missing_sentinel": -999.0,

            "feature_artifact_version": "past_only_v2",

            "preprocessing_version": "train_only_v2",

            "trial_number": trial.number,

            "parameters": parameters,

            "average_precision": ap,

            "roc_auc": roc_auc,

        }

        candidate_path = (

            MODEL_DIR

            / f"optuna_trial_{trial.number}.pkl"

        )

        with open(candidate_path, "wb") as file:

            pickle.dump(artifact, file)

        trial.set_user_attr(

            "artifact_name", candidate_path.name

        )

        print(

            f"\nTrial {trial.number}: "

            f"AP={ap:.6f}, "

            f"ROC AUC={roc_auc:.6f}, "

            f"trees={best_iteration}"

        )

        del model, artifact, scores

        gc.collect()

        return ap

    # Count terminal trials, allowing interrupted searches to resume.

    terminal_states = {

        optuna.trial.TrialState.COMPLETE,

        optuna.trial.TrialState.FAIL,

        optuna.trial.TrialState.PRUNED,

    }

    finished = sum(

        trial.state in terminal_states

        for trial in study.trials

    )

    remaining = max(0, TOTAL_TRIALS - finished)

    print(f"\nFinished trials: {finished}")

    print(f"Remaining trial budget: {remaining}")

    if remaining > 0:

        study.optimize(

            objective,

            n_trials=remaining,

            timeout=SEARCH_TIMEOUT_SECONDS,

            n_jobs=1,

            gc_after_trial=True,

        )

    completed = [

        trial

        for trial in study.trials

        if trial.state == optuna.trial.TrialState.COMPLETE

    ]

    if not completed:

        raise RuntimeError(

            "No trial completed. Share the error output."

        )

    best_trial = study.best_trial

    # Compare the best tuning trial with the existing model.

    with open(

        METRIC_DIR / "lightgbm_full_features_validation.json",

        "r",

        encoding="utf-8",

    ) as file:

        incumbent_metrics = json.load(file)

    incumbent_ap = incumbent_metrics["average_precision"]

    if best_trial.value > incumbent_ap:

        selected_path = (

            MODEL_DIR

            / best_trial.user_attrs["artifact_name"]

        )

        selected_source = "optuna"

    else:

        selected_path = (

            MODEL_DIR / "lightgbm_full_features.pkl"

        )

        selected_source = "existing_full_feature_model"

    selected = load_pickle(selected_path)

    selected_scores = selected["model"].predict_proba(

        X_val,

        num_iteration=selected["best_iteration"],

    )[:, 1]

    selected_ap = float(

        average_precision_score(y_val, selected_scores)

    )

    selected_auc = float(

        roc_auc_score(y_val, selected_scores)

    )

    with open(

        MODEL_DIR / "lightgbm_selected.pkl", "wb"

    ) as file:

        pickle.dump(selected, file)

    np.save(

        DATA_DIR / "lightgbm_selected_val_scores.npy",

        selected_scores,

    )

    summary = {

        "selected_source": selected_source,

        "existing_model_ap": incumbent_ap,

        "best_optuna_ap": float(best_trial.value),

        "best_trial_number": best_trial.number,

        "best_trial_parameters": best_trial.params,

        "selected_average_precision": selected_ap,

        "selected_roc_auc": selected_auc,

        "selected_best_iteration": int(

            selected["best_iteration"]

        ),

        "completed_trials": len(completed),

    }

    with open(

        METRIC_DIR / "lightgbm_tuning_summary.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(summary, file, indent=2)

    study.trials_dataframe().to_csv(

        METRIC_DIR / "optuna_trials.csv",

        index=False,

    )

    print("\n" + "=" * 60)

    print("TUNING SUMMARY")

    print("=" * 60)

    print(json.dumps(summary, indent=2))

    print("\nFinal test data was not loaded.")

    print("STEP 6B COMPLETE")


if __name__ == "__main__":

    main()
