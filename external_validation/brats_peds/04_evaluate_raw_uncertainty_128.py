import os
import glob
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.environ.get(
    "CAMUF_PROJECT_ROOT",
    "/home/pa_ss26_fayaz_group3/"
    "Uncertainity_aware_Medical_imaage_segmentation"
)

MASK_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "processed_128/masks"
)

UNCERTAINTY_ROOT = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "results/uncertainty"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "external_validation/brats_peds/pilot30/"
    "results/raw_uncertainty_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

METHODS = [
    "mc",
    "tta",
    "ensemble"
]

SEG_THRESHOLD = 0.5
EPS = 1e-12


# ============================================================
# STORAGE
# ============================================================

global_data = {
    method: {
        "errors": [],
        "uncertainty": []
    }
    for method in METHODS
}

patient_data = {
    method: {}
    for method in METHODS
}


# ============================================================
# FILES
# ============================================================

mask_files = sorted(
    glob.glob(
        os.path.join(
            MASK_DIR,
            "*.npy"
        )
    )
)

print("=" * 72)
print("RAW EXTERNAL UNCERTAINTY EVALUATION")
print("=" * 72)

print("Slices:", len(mask_files))


# ============================================================
# COLLECT PIXELS
# ============================================================

for i, mask_path in enumerate(mask_files):

    filename = os.path.basename(mask_path)

    stem = filename.replace(
        ".npy",
        ""
    )

    patient = stem.split(
        "_slice_"
    )[0]

    mask = np.load(
        mask_path
    )[0].astype(np.uint8)

    for method in METHODS:

        cache_path = os.path.join(
            UNCERTAINTY_ROOT,
            method,
            filename.replace(
                ".npy",
                ".npz"
            )
        )

        cache = np.load(cache_path)

        mean_prediction = cache[
            "mean"
        ].astype(np.float32)

        uncertainty = cache[
            "uncertainty"
        ].astype(np.float32)

        prediction = (
            mean_prediction >= SEG_THRESHOLD
        ).astype(np.uint8)

        error = (
            prediction != mask
        ).astype(np.uint8)

        error_flat = error.reshape(-1)
        uncertainty_flat = uncertainty.reshape(-1)

        global_data[
            method
        ]["errors"].append(
            error_flat
        )

        global_data[
            method
        ]["uncertainty"].append(
            uncertainty_flat
        )

        if patient not in patient_data[method]:

            patient_data[method][patient] = {
                "errors": [],
                "uncertainty": []
            }

        patient_data[
            method
        ][patient][
            "errors"
        ].append(error_flat)

        patient_data[
            method
        ][patient][
            "uncertainty"
        ].append(
            uncertainty_flat
        )

    if (
        (i + 1) % 200 == 0
        or i == 0
    ):
        print(
            f"Loaded {i+1}/{len(mask_files)}"
        )


# ============================================================
# GLOBAL METRICS
# ============================================================

global_records = []
patient_records = []

print("\n" + "=" * 72)
print("GLOBAL PIXEL-LEVEL RESULTS")
print("=" * 72)


for method in METHODS:

    errors = np.concatenate(
        global_data[
            method
        ]["errors"]
    )

    uncertainty = np.concatenate(
        global_data[
            method
        ]["uncertainty"]
    )

    total_pixels = len(errors)

    error_pixels = int(
        errors.sum()
    )

    correct_pixels = (
        total_pixels - error_pixels
    )

    error_rate = float(
        errors.mean()
    )

    auroc = roc_auc_score(
        errors,
        uncertainty
    )

    auprc = average_precision_score(
        errors,
        uncertainty
    )

    error_uncertainty = (
        uncertainty[
            errors == 1
        ]
    )

    correct_uncertainty = (
        uncertainty[
            errors == 0
        ]
    )

    mean_error_unc = float(
        error_uncertainty.mean()
    )

    mean_correct_unc = float(
        correct_uncertainty.mean()
    )

    uncertainty_ratio = (
        mean_error_unc
        / (
            mean_correct_unc
            + EPS
        )
    )

    lift_over_prevalence = (
        auprc
        / (
            error_rate
            + EPS
        )
    )

    global_records.append({
        "method": method,
        "total_pixels": total_pixels,
        "error_pixels": error_pixels,
        "correct_pixels": correct_pixels,
        "error_rate": error_rate,
        "auroc": auroc,
        "auprc": auprc,
        "random_auprc_baseline": error_rate,
        "auprc_lift_over_prevalence":
            lift_over_prevalence,
        "mean_uncertainty_error":
            mean_error_unc,
        "mean_uncertainty_correct":
            mean_correct_unc,
        "error_correct_uncertainty_ratio":
            uncertainty_ratio
    })

    print(f"\n{method.upper()}")
    print("-" * 40)

    print(
        "Total pixels:",
        total_pixels
    )

    print(
        "Error pixels:",
        error_pixels
    )

    print(
        "Error rate:",
        error_rate
    )

    print(
        "AUROC:",
        auroc
    )

    print(
        "AUPRC:",
        auprc
    )

    print(
        "Random AUPRC baseline:",
        error_rate
    )

    print(
        "AUPRC / prevalence:",
        lift_over_prevalence
    )

    print(
        "Mean uncertainty on errors:",
        mean_error_unc
    )

    print(
        "Mean uncertainty on correct:",
        mean_correct_unc
    )

    print(
        "Error/correct uncertainty ratio:",
        uncertainty_ratio
    )


# ============================================================
# PATIENT-LEVEL METRICS
# ============================================================

for method in METHODS:

    for patient, values in (
        patient_data[method].items()
    ):

        errors = np.concatenate(
            values["errors"]
        )

        uncertainty = np.concatenate(
            values["uncertainty"]
        )

        error_rate = float(
            errors.mean()
        )

        # AUROC/AUPRC require both classes for
        # meaningful patient-level error detection.
        if len(np.unique(errors)) < 2:

            auroc = np.nan
            auprc = np.nan

        else:

            auroc = roc_auc_score(
                errors,
                uncertainty
            )

            auprc = average_precision_score(
                errors,
                uncertainty
            )

        patient_records.append({
            "method": method,
            "patient": patient,
            "n_pixels": len(errors),
            "error_pixels": int(
                errors.sum()
            ),
            "error_rate": error_rate,
            "auroc": auroc,
            "auprc": auprc
        })


# ============================================================
# SAVE TABLES
# ============================================================

global_df = pd.DataFrame(
    global_records
)

patient_df = pd.DataFrame(
    patient_records
)

global_csv = os.path.join(
    OUTPUT_DIR,
    "global_raw_uncertainty_metrics.csv"
)

patient_csv = os.path.join(
    OUTPUT_DIR,
    "patient_raw_uncertainty_metrics.csv"
)

global_df.to_csv(
    global_csv,
    index=False
)

patient_df.to_csv(
    patient_csv,
    index=False
)


# ============================================================
# PATIENT SUMMARY
# ============================================================

summary_records = []

print("\n" + "=" * 72)
print("PATIENT-LEVEL SUMMARY")
print("=" * 72)


for method in METHODS:

    sub = patient_df[
        patient_df["method"] == method
    ]

    valid_auroc = sub[
        "auroc"
    ].dropna()

    valid_auprc = sub[
        "auprc"
    ].dropna()

    summary = {
        "method": method,

        "n_patients":
            len(sub),

        "mean_error_rate":
            sub["error_rate"].mean(),

        "mean_auroc":
            valid_auroc.mean(),

        "sd_auroc":
            valid_auroc.std(ddof=1),

        "median_auroc":
            valid_auroc.median(),

        "q1_auroc":
            valid_auroc.quantile(0.25),

        "q3_auroc":
            valid_auroc.quantile(0.75),

        "mean_auprc":
            valid_auprc.mean(),

        "sd_auprc":
            valid_auprc.std(ddof=1),

        "median_auprc":
            valid_auprc.median(),

        "q1_auprc":
            valid_auprc.quantile(0.25),

        "q3_auprc":
            valid_auprc.quantile(0.75),
    }

    summary_records.append(
        summary
    )

    print(f"\n{method.upper()}")

    print(
        "Mean error rate:",
        summary["mean_error_rate"]
    )

    print(
        "AUROC mean ± SD:",
        summary["mean_auroc"],
        "±",
        summary["sd_auroc"]
    )

    print(
        "AUROC median [Q1,Q3]:",
        summary["median_auroc"],
        "[",
        summary["q1_auroc"],
        ",",
        summary["q3_auroc"],
        "]"
    )

    print(
        "AUPRC mean ± SD:",
        summary["mean_auprc"],
        "±",
        summary["sd_auprc"]
    )

    print(
        "AUPRC median [Q1,Q3]:",
        summary["median_auprc"],
        "[",
        summary["q1_auprc"],
        ",",
        summary["q3_auprc"],
        "]"
    )


summary_df = pd.DataFrame(
    summary_records
)

summary_csv = os.path.join(
    OUTPUT_DIR,
    "patient_summary.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False
)


print("\n" + "=" * 72)
print("SAVED")
print("=" * 72)

print(global_csv)
print(patient_csv)
print(summary_csv)

print("\nRAW UNCERTAINTY EVALUATION COMPLETE")
