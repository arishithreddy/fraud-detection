# src/models/train_mlp.py

"""

STEP 7: Full-feature tabular neural network.

 

Numeric columns:

    Training-only median imputation and scaling.

 

Categorical columns:

    Embeddings using saved training category mappings.

 

Training:

    Mini-batches, Adam, weighted binary cross-entropy.

 

Model selection:

    Validation average precision.

 

Final test:

    Not loaded.

"""


from pathlib import Path

import copy

import gc

import json

import math

import os

import pickle

import random


import numpy as np

import pandas as pd

import torch

from torch import nn


from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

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


SEED = 42

BATCH_SIZE = 1024

EVAL_BATCH_SIZE = 4096

MAX_EPOCHS = 30

PATIENCE = 5

LEARNING_RATE = 0.001


# Use CPU unless a CUDA-capable GPU is available.

DEVICE = torch.device(

    "cuda" if torch.cuda.is_available() else "cpu"

)


torch.set_num_threads(min(4, os.cpu_count() or 1))


def set_seed():

    random.seed(SEED)

    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(SEED)

    # Helps repeatability, although exact results can still differ

    # across hardware and library versions.

    torch.backends.cudnn.benchmark = False

    torch.backends.cudnn.deterministic = True


def load_pickle(path):

    # Only load artifacts created by your own trusted scripts.

    with open(path, "rb") as file:

        return pickle.load(file)


def load_raw_arrays(

    split,

    numeric_cols,

    categorical_cols,

    category_sizes,

):

    frame = pd.read_parquet(

        DATA_DIR / f"X_{split}_fe.parquet",

        columns=numeric_cols + categorical_cols,

    )

    numeric = frame[numeric_cols].to_numpy(

        dtype=np.float32,

        copy=True,

    )

    numeric[numeric == -999] = np.nan

    if np.isinf(numeric).any():

        raise ValueError(

            f"Infinite numeric values found in {split}."

        )

    categorical = np.empty(

        (len(frame), len(categorical_cols)),

        dtype=np.int64,

    )

    for index, col in enumerate(categorical_cols):

        codes = frame[col].to_numpy(dtype=np.int64)

        # Reserved index 0 represents an unknown category.

        valid = (

            (codes >= 0)

            & (codes < category_sizes[index] - 1)

        )

        categorical[:, index] = np.where(

            valid, codes + 1, 0

        )

    y = np.load(

        DATA_DIR / f"y_{split}.npy"

    ).astype(np.float32)

    if len(frame) != len(y):

        raise ValueError(

            f"Feature and label lengths differ in {split}."

        )

    if set(np.unique(y)) != {0.0, 1.0}:

        raise ValueError(

            f"Expected both classes in {split}."

        )

    del frame

    gc.collect()

    return numeric, categorical, y


class TabularMLP(nn.Module):

    def __init__(

        self,

        numeric_count,

        category_sizes,

        embedding_dims,

    ):

        super().__init__()

        self.embeddings = nn.ModuleList([

            nn.Embedding(

                num_embeddings=size,

                embedding_dim=dimension,

                padding_idx=0,

            )

            for size, dimension in zip(

                category_sizes, embedding_dims

            )

        ])

        input_size = numeric_count + sum(embedding_dims)

        self.network = nn.Sequential(

            nn.Linear(input_size, 256),

            nn.ReLU(),

            nn.Dropout(0.20),



            nn.Linear(256, 128),

            nn.ReLU(),

            nn.Dropout(0.20),



            nn.Linear(128, 1),

        )

    def forward(self, numeric, categorical):

        pieces = [numeric]

        for index, embedding in enumerate(self.embeddings):

            pieces.append(

                embedding(categorical[:, index])

            )

        combined = torch.cat(pieces, dim=1)

        # One logit per transaction.

        return self.network(combined).squeeze(1)


def predict_scores(model, numeric, categorical):

    model.eval()

    scores = np.empty(len(numeric), dtype=np.float32)

    with torch.no_grad():

        for start in range(0, len(numeric), EVAL_BATCH_SIZE):

            end = min(start + EVAL_BATCH_SIZE, len(numeric))

            numeric_batch = torch.from_numpy(

                numeric[start:end]

            ).to(DEVICE)

            categorical_batch = torch.from_numpy(

                categorical[start:end]

            ).to(DEVICE)

            logits = model(

                numeric_batch,

                categorical_batch,

            )

            scores[start:end] = (

                torch.sigmoid(logits)

                .cpu()

                .numpy()

            )

    return scores


def main():

    set_seed()

    print("STEP 7: FULL-FEATURE MLP WITH ADAM")

    print(f"Device: {DEVICE}")

    preprocessing = load_pickle(

        MODEL_DIR / "preprocessing.pkl"

    )

    feature_artifacts = load_pickle(

        MODEL_DIR / "fe_artifacts.pkl"

    )

    if preprocessing.get("version") != "train_only_v2":

        raise ValueError("Run corrected Step 3 first.")

    if feature_artifacts.get("version") != "past_only_v2":

        raise ValueError("Run updated Step 4 first.")

    feature_cols = feature_artifacts["feature_cols"]

    categorical_set = set(

        preprocessing["categorical_cols"]

    )

    categorical_cols = [

        col for col in feature_cols

        if col in categorical_set

    ]

    numeric_cols = [

        col for col in feature_cols

        if col not in categorical_set

    ]

    # Known category count plus one reserved unknown index.

    category_sizes = [

        len(preprocessing["category_maps"][col]) + 1

        for col in categorical_cols

    ]

    # A small bounded embedding-size heuristic.

    embedding_dims = [

        min(16, max(2, math.ceil(math.sqrt(size))))

        for size in category_sizes

    ]

    print(f"Source features: {len(feature_cols)}")

    print(f"Numeric columns: {len(numeric_cols)}")

    print(f"Categorical columns: {len(categorical_cols)}")

    print(

        "Internal network input size:",

        len(numeric_cols) + sum(embedding_dims),

    )

    train_num, train_cat, y_train = load_raw_arrays(

        "train",

        numeric_cols,

        categorical_cols,

        category_sizes,

    )

    val_num, val_cat, y_val = load_raw_arrays(

        "val",

        numeric_cols,

        categorical_cols,

        category_sizes,

    )

    print("\nFitting numeric preprocessing on training only...")

    imputer = SimpleImputer(

        strategy="median",

        keep_empty_features=True,

        add_indicator=False,

    )

    train_num = imputer.fit_transform(

        train_num

    ).astype(np.float32, copy=False)

    val_num = imputer.transform(

        val_num

    ).astype(np.float32, copy=False)

    scaler = StandardScaler(copy=False)

    train_num = scaler.fit_transform(

        train_num

    ).astype(np.float32, copy=False)

    val_num = scaler.transform(

        val_num

    ).astype(np.float32, copy=False)

    train_num = np.ascontiguousarray(train_num)

    val_num = np.ascontiguousarray(val_num)

    if not np.isfinite(train_num).all():

        raise ValueError("Invalid processed training inputs.")

    if not np.isfinite(val_num).all():

        raise ValueError("Invalid processed validation inputs.")

    print(f"Training numeric shape: {train_num.shape}")

    print(f"Validation numeric shape: {val_num.shape}")

    model = TabularMLP(

        numeric_count=len(numeric_cols),

        category_sizes=category_sizes,

        embedding_dims=embedding_dims,

    ).to(DEVICE)

    positive_count = float(y_train.sum())

    negative_count = float(len(y_train) - positive_count)

    positive_weight = negative_count / positive_count

    loss_function = nn.BCEWithLogitsLoss(

        pos_weight=torch.tensor(

            positive_weight,

            dtype=torch.float32,

            device=DEVICE,

        )

    )

    optimizer = torch.optim.Adam(

        model.parameters(),

        lr=LEARNING_RATE,

        weight_decay=1e-5,

    )

    best_ap = -np.inf

    best_epoch = 0

    best_state = None

    epochs_without_improvement = 0

    history = []

    rng = np.random.default_rng(SEED)

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()

        # Shuffle training rows, but preserve feature-label alignment.

        order = rng.permutation(len(y_train))

        total_loss = 0.0

        for start in range(0, len(order), BATCH_SIZE):

            indices = order[start:start + BATCH_SIZE]

            numeric_batch = torch.from_numpy(

                train_num[indices]

            ).to(DEVICE)

            categorical_batch = torch.from_numpy(

                train_cat[indices]

            ).to(DEVICE)

            target_batch = torch.from_numpy(

                y_train[indices]

            ).to(DEVICE)

            optimizer.zero_grad(set_to_none=True)

            logits = model(

                numeric_batch,

                categorical_batch,

            )

            loss = loss_function(logits, target_batch)

            if not torch.isfinite(loss):

                raise RuntimeError(

                    "Training loss became non-finite."

                )

            loss.backward()

            # Protect against excessively large gradient updates.

            nn.utils.clip_grad_norm_(

                model.parameters(), max_norm=5.0

            )

            optimizer.step()

            total_loss += loss.item() * len(indices)

        validation_scores = predict_scores(

            model, val_num, val_cat

        )

        ap = float(

            average_precision_score(

                y_val, validation_scores

            )

        )

        auc = float(

            roc_auc_score(

                y_val, validation_scores

            )

        )

        mean_loss = total_loss / len(y_train)

        history.append({

            "epoch": epoch,

            "training_loss": mean_loss,

            "validation_ap": ap,

            "validation_roc_auc": auc,

        })

        print(

            f"Epoch {epoch:02d} | "

            f"loss={mean_loss:.5f} | "

            f"val AP={ap:.6f} | "

            f"val ROC AUC={auc:.6f}"

        )

        if ap > best_ap:

            best_ap = ap

            best_epoch = epoch

            epochs_without_improvement = 0

            # Independent CPU copy of the best weights.

            best_state = {

                name: tensor.detach().cpu().clone()

                for name, tensor in model.state_dict().items()

            }

            torch.save(

                best_state,

                MODEL_DIR / "mlp_full_best_weights.pt",

            )

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping: validation AP stopped improving.")

            break

    if best_state is None:

        raise RuntimeError("No valid model was selected.")

    model.load_state_dict(best_state)

    selected_scores = predict_scores(

        model, val_num, val_cat

    )

    selected_ap = float(

        average_precision_score(y_val, selected_scores)

    )

    selected_auc = float(

        roc_auc_score(y_val, selected_scores)

    )

    artifacts = {

        "numeric_cols": numeric_cols,

        "categorical_cols": categorical_cols,

        "category_sizes": category_sizes,

        "embedding_dims": embedding_dims,

        "imputer": imputer,

        "scaler": scaler,

        "hidden_sizes": [256, 128],

        "dropout": 0.20,

        "unknown_embedding_index": 0,

        "category_code_shift": 1,

        "numeric_missing_sentinel": -999.0,

        "feature_artifact_version": "past_only_v2",

        "preprocessing_version": "train_only_v2",

    }

    with open(

        MODEL_DIR / "mlp_full_preprocessing.pkl", "wb"

    ) as file:

        pickle.dump(artifacts, file)

    np.save(

        DATA_DIR / "mlp_full_val_scores.npy",

        selected_scores,

    )

    metrics = {

        "model": "full_feature_embedding_mlp",

        "source_feature_count": len(feature_cols),

        "numeric_feature_count": len(numeric_cols),

        "categorical_feature_count": len(categorical_cols),

        "best_epoch": best_epoch,

        "epochs_run": len(history),

        "average_precision": selected_ap,

        "roc_auc": selected_auc,

        "positive_class_weight": positive_weight,

        "device": str(DEVICE),

    }

    with open(

        METRIC_DIR / "mlp_full_validation.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(metrics, file, indent=2)

    pd.DataFrame(history).to_csv(

        METRIC_DIR / "mlp_training_history.csv",

        index=False,

    )

    with open(

        METRIC_DIR / "lightgbm_tuning_summary.json",

        "r",

        encoding="utf-8",

    ) as file:

        lightgbm_summary = json.load(file)

    comparison = pd.DataFrame([

        {

            "model": "Selected LightGBM",

            "source_features": len(feature_cols),

            "average_precision": lightgbm_summary[

                "selected_average_precision"

            ],

            "roc_auc": lightgbm_summary[

                "selected_roc_auc"

            ],

        },

        {

            "model": "Full-feature embedding MLP",

            "source_features": len(feature_cols),

            "average_precision": selected_ap,

            "roc_auc": selected_auc,

        },

    ])

    comparison.to_csv(

        METRIC_DIR / "lightgbm_vs_mlp.csv",

        index=False,

    )

    print("\nVALIDATION COMPARISON")

    print(comparison.round(6).to_string(index=False))

    print(f"\nBest MLP epoch: {best_epoch}")

    print("Final test data was not loaded.")

    print("STEP 7 COMPLETE")


if __name__ == "__main__":

    main()
