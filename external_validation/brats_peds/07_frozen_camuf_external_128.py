from pathlib import Path
import json
import joblib
import numpy as np
import torch
import torch.nn as nn

from scipy.ndimage import (
    distance_transform_edt,
    sobel,
    uniform_filter,
)

# ============================================================
# Configuration
# ============================================================

ROOT = Path(".")
PED_ROOT = ROOT / "external_validation/brats_peds/pilot30"

PROCESSED_DIR = PED_ROOT / "processed_128"

CACHE_DIRS = {
    "mc_dropout": PED_ROOT / "results/uncertainty/mc",
    "tta": PED_ROOT / "results/uncertainty/tta",
    "deep_ensemble": PED_ROOT / "results/uncertainty/ensemble",
}

CALIBRATOR_PATHS = {
    "mc_dropout": ROOT / "results/calibrators/mc_dropout_calibrator.joblib",
    "tta": ROOT / "results/calibrators/tta_calibrator.joblib",
    "deep_ensemble": ROOT / "results/calibrators/deep_ensemble_calibrator.joblib",
}

SCALER_PATH = ROOT / "results/camuf/models/camuf_mlp_scaler.joblib"
MODEL_PATH = ROOT / "results/camuf/models/camuf_mlp_best.pth"

OUTPUT_DIR = PED_ROOT / "results/camuf_frozen"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CACHE_OUTPUT_DIR = OUTPUT_DIR / "probabilities"
CACHE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

REFERENCE_THRESHOLD = 0.5
LOCAL_WINDOW_SIZE = 5

FEATURE_NAMES = [
    "mc_calibrated_error_probability",
    "tta_calibrated_error_probability",
    "ensemble_calibrated_error_probability",
    "reference_segmentation_probability",
    "reference_entropy",
    "reference_confidence_margin",
    "prediction_disagreement",
    "calibrated_uncertainty_disagreement",
    "boundary_proximity",
    "local_mean_mc_probability",
    "local_mean_tta_probability",
    "local_mean_ensemble_probability",
    "flair_gradient_magnitude",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# CAMUF MLP
# ============================================================

class CAMUFMLP(nn.Module):
    def __init__(
        self,
        input_features=13,
        hidden_1=32,
        hidden_2=16,
        dropout=0.2,
    ):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, hidden_1),
            nn.BatchNorm1d(hidden_1),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_1, hidden_2),
            nn.BatchNorm1d(hidden_2),
            nn.ReLU(),
            nn.Dropout(dropout),

            nn.Linear(hidden_2, 1),
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


# ============================================================
# Feature functions
# ============================================================

def binary_entropy(probability):
    probability = np.clip(probability, 1e-7, 1.0 - 1e-7)

    return -(
        probability * np.log(probability)
        + (1.0 - probability) * np.log(1.0 - probability)
    )


def calculate_boundary_proximity(binary_mask):
    binary_mask = binary_mask.astype(bool)

    distance_inside = distance_transform_edt(binary_mask)
    distance_outside = distance_transform_edt(~binary_mask)

    distance_to_boundary = np.minimum(
        distance_inside,
        distance_outside,
    )

    proximity = 1.0 / (1.0 + distance_to_boundary)

    return proximity.astype(np.float32)


def calculate_gradient_magnitude(image):
    gradient_x = sobel(image, axis=1, mode="nearest")
    gradient_y = sobel(image, axis=0, mode="nearest")

    magnitude = np.sqrt(
        gradient_x ** 2 + gradient_y ** 2
    )

    scale = np.percentile(magnitude, 99)

    if scale > 0:
        magnitude = magnitude / scale

    magnitude = np.clip(magnitude, 0.0, 1.0)

    return magnitude.astype(np.float32)


def apply_saved_calibrator(bundle, uncertainty):
    calibrator = bundle["calibrator"]

    original_shape = uncertainty.shape

    calibrated = calibrator.predict(
        uncertainty.reshape(-1)
    )

    return calibrated.reshape(original_shape).astype(np.float32)


# ============================================================
# Cache loading
# ============================================================

def load_uncertainty_cache(path):
    with np.load(path) as data:
        return {
            "prediction": np.asarray(
                data["mean"],
                dtype=np.float32,
            ).squeeze(),

            "uncertainty": np.asarray(
                data["uncertainty"],
                dtype=np.float32,
            ).squeeze(),
        }


def find_processed_image(filename):
    direct = PROCESSED_DIR / "images" / f"{filename}.npy"

    if direct.exists():
        return direct

    matches = list(PROCESSED_DIR.rglob(f"{filename}.npy"))

    matches = [
        p for p in matches
        if "mask" not in str(p).lower()
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Could not uniquely find processed image for {filename}. "
            f"Matches={matches}"
        )

    return matches[0]


def find_processed_mask(filename):
    direct = PROCESSED_DIR / "masks" / f"{filename}.npy"

    if direct.exists():
        return direct

    matches = list(PROCESSED_DIR.rglob(f"{filename}.npy"))

    matches = [
        p for p in matches
        if "mask" in str(p).lower()
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Could not uniquely find processed mask for {filename}. "
            f"Matches={matches}"
        )

    return matches[0]


# ============================================================
# Load frozen Adult artifacts
# ============================================================

print("=" * 80)
print("FROZEN ADULT CAMUF -> PEDIATRIC EXTERNAL VALIDATION")
print("=" * 80)

print("Device:", DEVICE)

calibrator_bundles = {
    name: joblib.load(path)
    for name, path in CALIBRATOR_PATHS.items()
}

for name, bundle in calibrator_bundles.items():
    print(
        f"{name}:",
        bundle["calibrator_type"],
        type(bundle["calibrator"]).__name__,
    )

scaler = joblib.load(SCALER_PATH)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
)

if checkpoint["feature_names"] != FEATURE_NAMES:
    raise RuntimeError(
        "Feature order does not match frozen CAMUF checkpoint."
    )

if scaler.n_features_in_ != 13:
    raise RuntimeError(
        f"Scaler expected {scaler.n_features_in_} features, not 13."
    )

camuf_mlp = CAMUFMLP(
    input_features=checkpoint["input_features"],
    hidden_1=checkpoint["hidden_1"],
    hidden_2=checkpoint["hidden_2"],
    dropout=checkpoint["dropout"],
).to(DEVICE)

camuf_mlp.load_state_dict(
    checkpoint["model_state_dict"]
)

camuf_mlp.eval()

print("CAMUF checkpoint epoch:", checkpoint["epoch"])
print(
    "Adult validation weighted AUPRC:",
    checkpoint["validation_weighted_auprc"],
)
print(
    "Adult validation AUROC:",
    checkpoint["validation_auroc"],
)
print("Features:", len(FEATURE_NAMES))


# ============================================================
# Identify external slices
# ============================================================

mc_files = sorted(
    CACHE_DIRS["mc_dropout"].glob("*.npz")
)

if not mc_files:
    raise RuntimeError(
        f"No MC caches found in {CACHE_DIRS['mc_dropout']}"
    )

filenames = [p.stem for p in mc_files]

print("External slices found:", len(filenames))


# ============================================================
# Frozen CAMUF inference
# ============================================================

summary_rows = []

with torch.no_grad():

    for index, filename in enumerate(filenames, start=1):

        mc_path = CACHE_DIRS["mc_dropout"] / f"{filename}.npz"
        tta_path = CACHE_DIRS["tta"] / f"{filename}.npz"
        de_path = CACHE_DIRS["deep_ensemble"] / f"{filename}.npz"

        if not tta_path.exists():
            raise FileNotFoundError(tta_path)

        if not de_path.exists():
            raise FileNotFoundError(de_path)

        mc = load_uncertainty_cache(mc_path)
        tta = load_uncertainty_cache(tta_path)
        de = load_uncertainty_cache(de_path)

        # ----------------------------------------------------
        # Frozen Adult isotonic calibration
        # ----------------------------------------------------

        mc_calibrated = apply_saved_calibrator(
            calibrator_bundles["mc_dropout"],
            mc["uncertainty"],
        )

        tta_calibrated = apply_saved_calibrator(
            calibrator_bundles["tta"],
            tta["uncertainty"],
        )

        ensemble_calibrated = apply_saved_calibrator(
            calibrator_bundles["deep_ensemble"],
            de["uncertainty"],
        )

        # ----------------------------------------------------
        # Deep Ensemble reference segmentation
        # ----------------------------------------------------

        reference_probability = de["prediction"]

        reference_prediction = (
            reference_probability >= REFERENCE_THRESHOLD
        )

        # ----------------------------------------------------
        # Ground truth and CAMUF error target
        # ----------------------------------------------------

        mask_path = find_processed_mask(filename)

        ground_truth = np.load(mask_path).squeeze() >= 0.5

        error_target = (
            reference_prediction != ground_truth
        ).astype(np.uint8)

        # ----------------------------------------------------
        # Contextual features
        # ----------------------------------------------------

        entropy = binary_entropy(
            reference_probability
        ).astype(np.float32)

        confidence_margin = (
            2.0 * np.abs(
                reference_probability - 0.5
            )
        ).astype(np.float32)

        prediction_disagreement = np.std(
            np.stack(
                [
                    mc["prediction"],
                    tta["prediction"],
                    de["prediction"],
                ],
                axis=0,
            ),
            axis=0,
        ).astype(np.float32)

        calibrated_disagreement = np.std(
            np.stack(
                [
                    mc_calibrated,
                    tta_calibrated,
                    ensemble_calibrated,
                ],
                axis=0,
            ),
            axis=0,
        ).astype(np.float32)

        boundary_proximity = calculate_boundary_proximity(
            reference_prediction
        )

        local_mc = uniform_filter(
            mc_calibrated,
            size=LOCAL_WINDOW_SIZE,
            mode="nearest",
        ).astype(np.float32)

        local_tta = uniform_filter(
            tta_calibrated,
            size=LOCAL_WINDOW_SIZE,
            mode="nearest",
        ).astype(np.float32)

        local_ensemble = uniform_filter(
            ensemble_calibrated,
            size=LOCAL_WINDOW_SIZE,
            mode="nearest",
        ).astype(np.float32)

        image_path = find_processed_image(filename)

        image = np.load(image_path)

        if image.shape[0] != 4:
            raise RuntimeError(
                f"{filename}: expected 4 MRI channels, got {image.shape}"
            )

        # Channel 0 = T2-FLAIR
        flair = image[0]

        flair_gradient = calculate_gradient_magnitude(
            flair
        )

        # ----------------------------------------------------
        # Exact 13-feature CAMUF tensor
        # ----------------------------------------------------

        features = np.stack(
            [
                mc_calibrated,
                tta_calibrated,
                ensemble_calibrated,
                reference_probability,
                entropy,
                confidence_margin,
                prediction_disagreement,
                calibrated_disagreement,
                boundary_proximity,
                local_mc,
                local_tta,
                local_ensemble,
                flair_gradient,
            ],
            axis=-1,
        ).astype(np.float32)

        if features.shape != (128, 128, 13):
            raise RuntimeError(
                f"{filename}: unexpected feature shape {features.shape}"
            )

        flat_features = features.reshape(-1, 13)

        scaled_features = scaler.transform(
            flat_features
        ).astype(np.float32)

        feature_tensor = torch.from_numpy(
            scaled_features
        ).to(DEVICE)

        logits = camuf_mlp(feature_tensor)

        camuf_probability = torch.sigmoid(
            logits
        ).cpu().numpy().reshape(128, 128).astype(np.float32)

        # ----------------------------------------------------
        # Save external CAMUF output
        # ----------------------------------------------------

        np.savez_compressed(
            CACHE_OUTPUT_DIR / f"{filename}.npz",
            camuf_probability=camuf_probability,
            error_target=error_target,
            reference_probability=reference_probability.astype(np.float32),
            reference_prediction=reference_prediction.astype(np.uint8),
            ground_truth=ground_truth.astype(np.uint8),

            mc_raw_uncertainty=mc["uncertainty"],
            tta_raw_uncertainty=tta["uncertainty"],
            ensemble_raw_uncertainty=de["uncertainty"],

            mc_calibrated=mc_calibrated,
            tta_calibrated=tta_calibrated,
            ensemble_calibrated=ensemble_calibrated,

            source_filename=filename,
        )

        summary_rows.append(
            {
                "filename": filename,
                "error_pixels": int(error_target.sum()),
                "total_pixels": int(error_target.size),
                "error_rate": float(error_target.mean()),
                "camuf_mean_probability": float(
                    camuf_probability.mean()
                ),
                "camuf_max_probability": float(
                    camuf_probability.max()
                ),
            }
        )

        if (
            index == 1
            or index % 100 == 0
            or index == len(filenames)
        ):
            print(
                f"[{index:4d}/{len(filenames)}] "
                f"{filename} | "
                f"error={error_target.mean():.5f} | "
                f"CAMUF mean={camuf_probability.mean():.5f} | "
                f"max={camuf_probability.max():.5f}"
            )


# ============================================================
# Save run metadata
# ============================================================

total_pixels = sum(
    row["total_pixels"]
    for row in summary_rows
)

total_errors = sum(
    row["error_pixels"]
    for row in summary_rows
)

metadata = {
    "dataset": "BraTS-PEDs-v1 pilot30",
    "external_slice_count": len(summary_rows),

    "reference_segmentation":
        "deep_ensemble_mean_prediction",

    "reference_threshold":
        REFERENCE_THRESHOLD,

    "error_target":
        "deep_ensemble_reference_prediction != ground_truth",

    "feature_count":
        len(FEATURE_NAMES),

    "feature_names":
        FEATURE_NAMES,

    "local_window_size":
        LOCAL_WINDOW_SIZE,

    "frozen_adult_calibrators": {
        name: str(path)
        for name, path in CALIBRATOR_PATHS.items()
    },

    "frozen_adult_scaler":
        str(SCALER_PATH),

    "frozen_adult_camuf_mlp":
        str(MODEL_PATH),

    "ped_total_pixels":
        int(total_pixels),

    "ped_error_pixels":
        int(total_errors),

    "ped_error_prevalence":
        float(total_errors / total_pixels),

    "external_retraining":
        False,

    "external_recalibration":
        False,

    "external_threshold_tuning":
        False,
}

with open(
    OUTPUT_DIR / "run_metadata.json",
    "w",
) as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 80)
print("FROZEN CAMUF INFERENCE COMPLETE")
print("=" * 80)

print("Slices:", len(summary_rows))
print("Total pixels:", total_pixels)
print("Error pixels:", total_errors)
print(
    "DE reference error prevalence:",
    total_errors / total_pixels,
)

print(
    "Saved probabilities:",
    CACHE_OUTPUT_DIR,
)

print(
    "Saved metadata:",
    OUTPUT_DIR / "run_metadata.json",
)
