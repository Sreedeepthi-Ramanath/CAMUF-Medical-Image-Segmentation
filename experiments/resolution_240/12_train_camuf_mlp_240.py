from __future__ import annotations

import json
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import torch
import torch.nn as nn

from torch.utils.data import (
    Dataset,
    DataLoader,
)

from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    log_loss,
)


# ============================================================
# CONFIGURATION
# ============================================================

EXPERIMENT_DIR = Path(__file__).resolve().parent

TRAIN_PATH = (
    EXPERIMENT_DIR
    / "results"
    / "camuf"
    / "camuf_training_features_240.npz"
)

VALIDATION_PATH = (
    EXPERIMENT_DIR
    / "results"
    / "camuf"
    / "camuf_validation_features_240.npz"
)

MODEL_OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "camuf"
    / "models"
)

EVALUATION_OUTPUT_DIR = (
    EXPERIMENT_DIR
    / "results"
    / "evaluation"
)

MODEL_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

EVALUATION_OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


BEST_MODEL_PATH = (
    MODEL_OUTPUT_DIR
    / "camuf_mlp_240_best.pth"
)

SCALER_PATH = (
    MODEL_OUTPUT_DIR
    / "camuf_mlp_240_scaler.joblib"
)


# Exact settings from original CAMUF-MLP.
RANDOM_SEED = 42

BATCH_SIZE = 4096
NUM_WORKERS = 2

HIDDEN_1 = 32
HIDDEN_2 = 16
DROPOUT = 0.2

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

NUM_EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5


# ============================================================
# REPRODUCIBILITY
# ============================================================

random.seed(
    RANDOM_SEED
)

np.random.seed(
    RANDOM_SEED
)

torch.manual_seed(
    RANDOM_SEED
)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(
        RANDOM_SEED
    )


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD FEATURE DATASETS
# ============================================================

if not TRAIN_PATH.exists():

    raise FileNotFoundError(
        TRAIN_PATH
    )

if not VALIDATION_PATH.exists():

    raise FileNotFoundError(
        VALIDATION_PATH
    )


with np.load(
    TRAIN_PATH,
    allow_pickle=True,
) as data:

    X_train = data[
        "X"
    ].astype(
        np.float32
    )

    y_train = data[
        "y"
    ].astype(
        np.float32
    )

    train_weights = data[
        "sample_weights"
    ].astype(
        np.float32
    )

    feature_names = data[
        "feature_names"
    ].tolist()

    train_true_error_rate = float(
        data[
            "true_error_rate"
        ]
    )


with np.load(
    VALIDATION_PATH,
    allow_pickle=True,
) as data:

    X_validation = data[
        "X"
    ].astype(
        np.float32
    )

    y_validation = data[
        "y"
    ].astype(
        np.float32
    )

    validation_weights = data[
        "sample_weights"
    ].astype(
        np.float32
    )

    validation_feature_names = data[
        "feature_names"
    ].tolist()

    validation_true_error_rate = float(
        data[
            "true_error_rate"
        ]
    )


if feature_names != validation_feature_names:

    raise RuntimeError(
        "Training and validation "
        "feature names differ."
    )


if X_train.shape[1] != 13:

    raise RuntimeError(
        "Expected 13 CAMUF features."
    )


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler()

X_train_scaled = (
    scaler.fit_transform(
        X_train
    )
    .astype(
        np.float32
    )
)

X_validation_scaled = (
    scaler.transform(
        X_validation
    )
    .astype(
        np.float32
    )
)


if not np.isfinite(
    X_train_scaled
).all():

    raise RuntimeError(
        "Non-finite training values "
        "after scaling."
    )


if not np.isfinite(
    X_validation_scaled
).all():

    raise RuntimeError(
        "Non-finite validation values "
        "after scaling."
    )


# ============================================================
# DATASET
# ============================================================

class CAMUFDataset(Dataset):

    def __init__(
        self,
        features,
        labels,
        sample_weights,
    ):

        self.features = (
            torch.from_numpy(
                features
            ).float()
        )

        self.labels = (
            torch.from_numpy(
                labels
            ).float()
        )

        self.sample_weights = (
            torch.from_numpy(
                sample_weights
            ).float()
        )

    def __len__(self):

        return len(
            self.labels
        )

    def __getitem__(
        self,
        index,
    ):

        return (
            self.features[
                index
            ],
            self.labels[
                index
            ],
            self.sample_weights[
                index
            ],
        )


train_dataset = CAMUFDataset(
    X_train_scaled,
    y_train,
    train_weights,
)

validation_dataset = CAMUFDataset(
    X_validation_scaled,
    y_validation,
    validation_weights,
)


generator = torch.Generator()

generator.manual_seed(
    RANDOM_SEED
)


train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=(
        torch.cuda.is_available()
    ),
    generator=generator,
)


validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=(
        torch.cuda.is_available()
    ),
)


# ============================================================
# CAMUF MLP
# ============================================================

class CAMUFMLP(nn.Module):

    def __init__(
        self,
        input_features,
        hidden_1=32,
        hidden_2=16,
        dropout=0.2,
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                input_features,
                hidden_1,
            ),

            nn.BatchNorm1d(
                hidden_1
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_1,
                hidden_2,
            ),

            nn.BatchNorm1d(
                hidden_2
            ),

            nn.ReLU(),

            nn.Dropout(
                dropout
            ),

            nn.Linear(
                hidden_2,
                1,
            ),
        )

    def forward(
        self,
        features,
    ):

        return self.network(
            features
        ).squeeze(
            1
        )


model = CAMUFMLP(
    input_features=len(
        feature_names
    ),
    hidden_1=HIDDEN_1,
    hidden_2=HIDDEN_2,
    dropout=DROPOUT,
).to(
    device
)


# ============================================================
# LOSS / OPTIMIZER
# ============================================================

criterion = (
    nn.BCEWithLogitsLoss(
        reduction="none"
    )
)


optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


scheduler = (
    torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )
)


# ============================================================
# METRICS
# ============================================================

def weighted_brier_score(
    labels,
    probabilities,
    sample_weight,
):

    squared_errors = (
        probabilities
        - labels
    ) ** 2

    return float(
        np.average(
            squared_errors,
            weights=sample_weight,
        )
    )


def expected_calibration_error(
    probabilities,
    labels,
    sample_weight,
    n_bins=15,
):

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.float64,
    )

    sample_weight = np.asarray(
        sample_weight,
        dtype=np.float64,
    )

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    bin_indices = np.digitize(
        probabilities,
        bin_edges[1:-1],
    )

    total_weight = (
        sample_weight.sum()
    )

    ece = 0.0

    bin_statistics = []

    for bin_index in range(
        n_bins
    ):

        mask = (
            bin_indices
            == bin_index
        )

        if not mask.any():

            continue

        current_weights = (
            sample_weight[
                mask
            ]
        )

        mean_probability = (
            np.average(
                probabilities[
                    mask
                ],
                weights=(
                    current_weights
                ),
            )
        )

        observed_error_rate = (
            np.average(
                labels[
                    mask
                ],
                weights=(
                    current_weights
                ),
            )
        )

        weight_fraction = (
            current_weights.sum()
            / max(
                total_weight,
                1e-12,
            )
        )

        ece += (
            weight_fraction
            * abs(
                mean_probability
                - observed_error_rate
            )
        )

        bin_statistics.append(
            {
                "mean_probability":
                    float(
                        mean_probability
                    ),

                "observed_error_rate":
                    float(
                        observed_error_rate
                    ),

                "weight_fraction":
                    float(
                        weight_fraction
                    ),
            }
        )

    return (
        float(ece),
        bin_statistics,
    )


def weighted_threshold_metrics(
    labels,
    probabilities,
    sample_weights,
    threshold,
):

    predictions = (
        probabilities
        >= threshold
    )

    labels = labels.astype(
        bool
    )

    true_positive = (
        sample_weights[
            predictions
            & labels
        ].sum()
    )

    false_positive = (
        sample_weights[
            predictions
            & ~labels
        ].sum()
    )

    false_negative = (
        sample_weights[
            ~predictions
            & labels
        ].sum()
    )

    true_negative = (
        sample_weights[
            ~predictions
            & ~labels
        ].sum()
    )

    precision = (
        true_positive
        / max(
            true_positive
            + false_positive,
            1e-12,
        )
    )

    recall = (
        true_positive
        / max(
            true_positive
            + false_negative,
            1e-12,
        )
    )

    f1 = (
        2.0
        * precision
        * recall
        / max(
            precision
            + recall,
            1e-12,
        )
    )

    specificity = (
        true_negative
        / max(
            true_negative
            + false_positive,
            1e-12,
        )
    )

    return {
        "threshold":
            float(
                threshold
            ),

        "precision":
            float(
                precision
            ),

        "recall":
            float(
                recall
            ),

        "f1":
            float(
                f1
            ),

        "specificity":
            float(
                specificity
            ),
    }


# ============================================================
# EVALUATION
# ============================================================

def evaluate_mlp(
    model,
    dataloader,
    device,
):

    model.eval()

    probabilities = []
    labels = []
    sample_weights = []

    weighted_loss_sum = 0.0
    total_weight = 0.0

    with torch.no_grad():

        for (
            features,
            targets,
            weights,
        ) in dataloader:

            features = features.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            weights = weights.to(
                device,
                non_blocking=True,
            )

            logits = model(
                features
            )

            per_sample_loss = (
                criterion(
                    logits,
                    targets,
                )
            )

            weighted_loss_sum += float(
                (
                    per_sample_loss
                    * weights
                ).sum().item()
            )

            total_weight += float(
                weights.sum().item()
            )

            batch_probabilities = (
                torch.sigmoid(
                    logits
                )
            )

            probabilities.append(
                batch_probabilities
                .cpu()
                .numpy()
            )

            labels.append(
                targets
                .cpu()
                .numpy()
            )

            sample_weights.append(
                weights
                .cpu()
                .numpy()
            )


    probabilities = (
        np.concatenate(
            probabilities
        )
    )

    labels = (
        np.concatenate(
            labels
        )
    )

    sample_weights = (
        np.concatenate(
            sample_weights
        )
    )


    average_loss = (
        weighted_loss_sum
        / max(
            total_weight,
            1e-12,
        )
    )


    auroc = roc_auc_score(
        labels,
        probabilities,
    )


    weighted_auprc = (
        average_precision_score(
            labels,
            probabilities,
            sample_weight=(
                sample_weights
            ),
        )
    )


    brier = (
        weighted_brier_score(
            labels,
            probabilities,
            sample_weights,
        )
    )


    (
        ece,
        reliability_bins,
    ) = (
        expected_calibration_error(
            probabilities,
            labels,
            sample_weights,
            n_bins=15,
        )
    )


    clipped_probabilities = (
        np.clip(
            probabilities,
            1e-7,
            1.0 - 1e-7,
        )
    )


    weighted_log_loss = (
        log_loss(
            labels,
            clipped_probabilities,
            sample_weight=(
                sample_weights
            ),
            labels=[
                0,
                1,
            ],
        )
    )


    return {
        "loss":
            float(
                average_loss
            ),

        "auroc":
            float(
                auroc
            ),

        "weighted_auprc":
            float(
                weighted_auprc
            ),

        "brier":
            float(
                brier
            ),

        "ece":
            float(
                ece
            ),

        "log_loss":
            float(
                weighted_log_loss
            ),

        "probabilities":
            probabilities,

        "labels":
            labels,

        "sample_weights":
            sample_weights,

        "reliability_bins":
            reliability_bins,
    }


# ============================================================
# TRAIN
# ============================================================

def main():

    print("=" * 78)
    print(
        "240 x 240 CAMUF-MLP TRAINING"
    )
    print("=" * 78)

    print(
        "Device:",
        device,
    )

    if torch.cuda.is_available():

        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
        )

    print()
    print(
        "Training features:",
        X_train.shape,
    )

    print(
        "Validation features:",
        X_validation.shape,
    )

    print(
        "Number of features:",
        len(
            feature_names
        ),
    )

    print(
        "Training true error rate:",
        train_true_error_rate,
    )

    print(
        "Validation true error rate:",
        validation_true_error_rate,
    )

    print()
    print(
        "Scaled training mean:"
    )

    print(
        X_train_scaled.mean(
            axis=0
        )
    )

    print(
        "Scaled training std:"
    )

    print(
        X_train_scaled.std(
            axis=0
        )
    )

    print()
    print(
        "Training batches:",
        len(
            train_loader
        ),
    )

    print(
        "Validation batches:",
        len(
            validation_loader
        ),
    )

    print()
    print(
        model
    )

    print(
        "Trainable parameters:",
        sum(
            parameter.numel()
            for parameter
            in model.parameters()
            if parameter.requires_grad
        ),
    )


    best_validation_auprc = (
        -np.inf
    )

    epochs_without_improvement = 0


    history = {
        "train_loss":
            [],

        "validation_loss":
            [],

        "validation_auroc":
            [],

        "validation_weighted_auprc":
            [],

        "validation_brier":
            [],

        "validation_ece":
            [],

        "learning_rate":
            [],
    }


    start_time = time.time()


    for epoch in range(
        NUM_EPOCHS
    ):

        epoch_start = (
            time.time()
        )

        model.train()

        weighted_train_loss_sum = 0.0

        train_weight_sum = 0.0


        for (
            features,
            targets,
            weights,
        ) in train_loader:

            features = features.to(
                device,
                non_blocking=True,
            )

            targets = targets.to(
                device,
                non_blocking=True,
            )

            weights = weights.to(
                device,
                non_blocking=True,
            )


            optimizer.zero_grad(
                set_to_none=True
            )


            logits = model(
                features
            )


            per_sample_loss = (
                criterion(
                    logits,
                    targets,
                )
            )


            loss = (
                (
                    per_sample_loss
                    * weights
                ).sum()
                / weights.sum().clamp_min(
                    1e-12
                )
            )


            loss.backward()


            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )


            optimizer.step()


            weighted_train_loss_sum += float(
                (
                    per_sample_loss.detach()
                    * weights
                ).sum().item()
            )


            train_weight_sum += float(
                weights.sum().item()
            )


        average_train_loss = (
            weighted_train_loss_sum
            / max(
                train_weight_sum,
                1e-12,
            )
        )


        validation_metrics = (
            evaluate_mlp(
                model,
                validation_loader,
                device,
            )
        )


        scheduler.step(
            validation_metrics[
                "weighted_auprc"
            ]
        )


        current_learning_rate = (
            optimizer.param_groups[
                0
            ][
                "lr"
            ]
        )


        history[
            "train_loss"
        ].append(
            average_train_loss
        )


        history[
            "validation_loss"
        ].append(
            validation_metrics[
                "loss"
            ]
        )


        history[
            "validation_auroc"
        ].append(
            validation_metrics[
                "auroc"
            ]
        )


        history[
            "validation_weighted_auprc"
        ].append(
            validation_metrics[
                "weighted_auprc"
            ]
        )


        history[
            "validation_brier"
        ].append(
            validation_metrics[
                "brier"
            ]
        )


        history[
            "validation_ece"
        ].append(
            validation_metrics[
                "ece"
            ]
        )


        history[
            "learning_rate"
        ].append(
            current_learning_rate
        )


        epoch_minutes = (
            time.time()
            - epoch_start
        ) / 60.0


        print()
        print(
            f"Epoch "
            f"{epoch + 1}/{NUM_EPOCHS}"
        )

        print(
            "Train loss:",
            f"{average_train_loss:.6f}",
        )

        print(
            "Validation loss:",
            f"{validation_metrics['loss']:.6f}",
        )

        print(
            "Validation AUROC:",
            f"{validation_metrics['auroc']:.6f}",
        )

        print(
            "Validation weighted AUPRC:",
            f"{validation_metrics['weighted_auprc']:.6f}",
        )

        print(
            "Validation Brier:",
            f"{validation_metrics['brier']:.6f}",
        )

        print(
            "Validation ECE:",
            f"{validation_metrics['ece']:.6f}",
        )

        print(
            "Learning rate:",
            f"{current_learning_rate:.2e}",
        )

        print(
            "Epoch time:",
            f"{epoch_minutes:.2f} min",
        )


        current_auprc = (
            validation_metrics[
                "weighted_auprc"
            ]
        )


        if (
            current_auprc
            > best_validation_auprc
        ):

            best_validation_auprc = (
                current_auprc
            )

            epochs_without_improvement = 0


            torch.save(
                {
                    "epoch":
                        epoch + 1,

                    "resolution":
                        240,

                    "model_state_dict":
                        model.state_dict(),

                    "optimizer_state_dict":
                        optimizer.state_dict(),

                    "scheduler_state_dict":
                        scheduler.state_dict(),

                    "input_features":
                        len(
                            feature_names
                        ),

                    "hidden_1":
                        HIDDEN_1,

                    "hidden_2":
                        HIDDEN_2,

                    "dropout":
                        DROPOUT,

                    "feature_names":
                        feature_names,

                    "validation_weighted_auprc":
                        current_auprc,

                    "validation_auroc":
                        validation_metrics[
                            "auroc"
                        ],

                    "validation_brier":
                        validation_metrics[
                            "brier"
                        ],

                    "validation_ece":
                        validation_metrics[
                            "ece"
                        ],
                },
                BEST_MODEL_PATH,
            )


            print(
                "✓ Saved new best "
                "CAMUF-MLP."
            )


        else:

            epochs_without_improvement += 1


            print(
                "No AUPRC improvement for",
                epochs_without_improvement,
                "epoch(s).",
            )


            if (
                epochs_without_improvement
                >= EARLY_STOPPING_PATIENCE
            ):

                print(
                    "Early stopping "
                    "at epoch",
                    epoch + 1,
                )

                break


    # ========================================================
    # LOAD BEST MODEL
    # ========================================================

    best_checkpoint = (
        torch.load(
            BEST_MODEL_PATH,
            map_location=device,
            weights_only=False,
        )
    )


    best_model = CAMUFMLP(
        input_features=(
            best_checkpoint[
                "input_features"
            ]
        ),
        hidden_1=(
            best_checkpoint[
                "hidden_1"
            ]
        ),
        hidden_2=(
            best_checkpoint[
                "hidden_2"
            ]
        ),
        dropout=(
            best_checkpoint[
                "dropout"
            ]
        ),
    ).to(
        device
    )


    best_model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ]
    )

    best_model.eval()


    # ========================================================
    # FINAL VALIDATION
    # ========================================================

    validation_results = (
        evaluate_mlp(
            best_model,
            validation_loader,
            device,
        )
    )


    print()
    print("=" * 78)
    print(
        "BEST CAMUF-MLP VALIDATION RESULTS"
    )
    print("=" * 78)

    print(
        "Best epoch:",
        best_checkpoint[
            "epoch"
        ],
    )

    print(
        "AUROC:",
        validation_results[
            "auroc"
        ],
    )

    print(
        "Weighted AUPRC:",
        validation_results[
            "weighted_auprc"
        ],
    )

    print(
        "Brier:",
        validation_results[
            "brier"
        ],
    )

    print(
        "ECE:",
        validation_results[
            "ece"
        ],
    )

    print(
        "Log loss:",
        validation_results[
            "log_loss"
        ],
    )


    # ========================================================
    # THRESHOLD SEARCH
    # ========================================================

    threshold_rows = []


    for threshold in np.linspace(
        0.001,
        0.5,
        300,
    ):

        threshold_rows.append(
            weighted_threshold_metrics(
                labels=(
                    validation_results[
                        "labels"
                    ]
                ),
                probabilities=(
                    validation_results[
                        "probabilities"
                    ]
                ),
                sample_weights=(
                    validation_results[
                        "sample_weights"
                    ]
                ),
                threshold=threshold,
            )
        )


    threshold_table = (
        pd.DataFrame(
            threshold_rows
        )
    )


    best_threshold_row = (
        threshold_table.loc[
            threshold_table[
                "f1"
            ].idxmax()
        ]
    )


    print()
    print(
        "Selected threshold:",
        float(
            best_threshold_row[
                "threshold"
            ]
        ),
    )

    print(
        "Precision:",
        float(
            best_threshold_row[
                "precision"
            ]
        ),
    )

    print(
        "Recall:",
        float(
            best_threshold_row[
                "recall"
            ]
        ),
    )

    print(
        "F1:",
        float(
            best_threshold_row[
                "f1"
            ]
        ),
    )

    print(
        "Specificity:",
        float(
            best_threshold_row[
                "specificity"
            ]
        ),
    )


    # ========================================================
    # SAVE SCALER
    # ========================================================

    joblib.dump(
        scaler,
        SCALER_PATH,
    )


    # ========================================================
    # SAVE HISTORY
    # ========================================================

    history_table = pd.DataFrame(
        {
            "epoch":
                np.arange(
                    1,
                    len(
                        history[
                            "train_loss"
                        ]
                    )
                    + 1,
                ),

            "train_loss":
                history[
                    "train_loss"
                ],

            "validation_loss":
                history[
                    "validation_loss"
                ],

            "validation_auroc":
                history[
                    "validation_auroc"
                ],

            "validation_weighted_auprc":
                history[
                    "validation_weighted_auprc"
                ],

            "validation_brier":
                history[
                    "validation_brier"
                ],

            "validation_ece":
                history[
                    "validation_ece"
                ],

            "learning_rate":
                history[
                    "learning_rate"
                ],
        }
    )


    HISTORY_PATH = (
        EVALUATION_OUTPUT_DIR
        / "camuf_mlp_240_training_history.csv"
    )


    history_table.to_csv(
        HISTORY_PATH,
        index=False,
    )


    # ========================================================
    # SAVE THRESHOLD ANALYSIS
    # ========================================================

    THRESHOLD_PATH = (
        EVALUATION_OUTPUT_DIR
        / "camuf_mlp_240_threshold_analysis.csv"
    )


    threshold_table.to_csv(
        THRESHOLD_PATH,
        index=False,
    )


    # ========================================================
    # SAVE SUMMARY
    # ========================================================

    summary = {

        "resolution":
            240,

        "best_epoch":
            int(
                best_checkpoint[
                    "epoch"
                ]
            ),

        "validation_auroc":
            float(
                validation_results[
                    "auroc"
                ]
            ),

        "validation_weighted_auprc":
            float(
                validation_results[
                    "weighted_auprc"
                ]
            ),

        "validation_brier_score":
            float(
                validation_results[
                    "brier"
                ]
            ),

        "validation_ece":
            float(
                validation_results[
                    "ece"
                ]
            ),

        "validation_log_loss":
            float(
                validation_results[
                    "log_loss"
                ]
            ),

        "selected_threshold":
            float(
                best_threshold_row[
                    "threshold"
                ]
            ),

        "threshold_precision":
            float(
                best_threshold_row[
                    "precision"
                ]
            ),

        "threshold_recall":
            float(
                best_threshold_row[
                    "recall"
                ]
            ),

        "threshold_f1":
            float(
                best_threshold_row[
                    "f1"
                ]
            ),

        "threshold_specificity":
            float(
                best_threshold_row[
                    "specificity"
                ]
            ),

        "feature_names":
            feature_names,

        "hidden_layers":
            [
                HIDDEN_1,
                HIDDEN_2,
            ],

        "dropout":
            DROPOUT,

        "batch_size":
            BATCH_SIZE,

        "learning_rate":
            LEARNING_RATE,

        "weight_decay":
            WEIGHT_DECAY,

        "training_samples":
            int(
                X_train.shape[
                    0
                ]
            ),

        "validation_samples":
            int(
                X_validation.shape[
                    0
                ]
            ),

        "training_true_error_rate":
            train_true_error_rate,

        "validation_true_error_rate":
            validation_true_error_rate,
    }


    SUMMARY_PATH = (
        EVALUATION_OUTPUT_DIR
        / "camuf_mlp_240_validation_summary.json"
    )


    with SUMMARY_PATH.open(
        "w"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )


    runtime_minutes = (
        time.time()
        - start_time
    ) / 60.0


    print()
    print("=" * 78)
    print(
        "CAMUF-MLP 240 TRAINING COMPLETE"
    )
    print("=" * 78)

    print(
        "Runtime:",
        f"{runtime_minutes:.2f} min",
    )

    print(
        "Model:",
        BEST_MODEL_PATH,
    )

    print(
        "Scaler:",
        SCALER_PATH,
    )

    print(
        "Summary:",
        SUMMARY_PATH,
    )

    print(
        "Threshold analysis:",
        THRESHOLD_PATH,
    )

    print(
        "History:",
        HISTORY_PATH,
    )

    print("=" * 78)


if __name__ == "__main__":
    main()
