from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

# ============================================================
# PATHS / SETTINGS
# ============================================================

PROB_DIR = Path(
    "external_validation/brats_africa/"
    "results/camuf_frozen/probabilities"
)

OUTPUT_DIR = Path(
    "external_validation/brats_africa/"
    "results/camuf_frozen/bootstrap"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAPS = 1000
SAMPLES_PER_CLASS_PER_SLICE = 200
RANDOM_SEED = 42

METHODS = {
    "MC raw": "mc_raw_uncertainty",
    "TTA raw": "tta_raw_uncertainty",
    "DE raw": "ensemble_raw_uncertainty",
    "CAMUF": "camuf_probability",
}


# ============================================================
# HELPERS
# ============================================================

def patient_from_filename(filename):
    return filename.split("_slice_")[0]


def weighted_auprc(y_true, y_score, weights):
    return average_precision_score(
        y_true,
        y_score,
        sample_weight=weights
    )


# ============================================================
# FILE DISCOVERY
# ============================================================

files = sorted(PROB_DIR.glob("*.npz"))

if not files:
    raise RuntimeError(
        f"No probability files found in {PROB_DIR}"
    )

patients = sorted({
    patient_from_filename(f.name)
    for f in files
})

print("=" * 78)
print("BRATS-AFRICA PATIENT-LEVEL PAIRED BOOTSTRAP")
print("=" * 78)

print("Slices:", len(files))
print("Patients:", len(patients))
print("Bootstrap repetitions:", N_BOOTSTRAPS)
print(
    "Sampling:",
    f"up to {SAMPLES_PER_CLASS_PER_SLICE} "
    "error + correct pixels per slice"
)

if len(patients) != 95:
    print(
        "WARNING: Expected 95 patients, found",
        len(patients)
    )


# ============================================================
# BUILD MEMORY-SAFE PATIENT DATA
# ============================================================

rng_sampling = np.random.default_rng(
    RANDOM_SEED
)

patient_data = {}

for patient in patients:
    patient_data[patient] = {
        "target": [],
        "weight": [],
    }

    for method in METHODS:
        patient_data[patient][method] = []


for index, path in enumerate(files, 1):

    patient = patient_from_filename(
        path.name
    )

    with np.load(path) as data:

        target = data[
            "error_target"
        ].astype(
            np.uint8
        ).reshape(-1)

        error_idx = np.flatnonzero(
            target == 1
        )

        correct_idx = np.flatnonzero(
            target == 0
        )

        n_errors = len(error_idx)
        n_correct = len(correct_idx)

        n_error_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            n_errors
        )

        n_correct_sample = min(
            SAMPLES_PER_CLASS_PER_SLICE,
            n_correct
        )

        if n_error_sample > 0:
            selected_error = (
                rng_sampling.choice(
                    error_idx,
                    size=n_error_sample,
                    replace=False
                )
            )
        else:
            selected_error = np.array(
                [],
                dtype=np.int64
            )

        if n_correct_sample > 0:
            selected_correct = (
                rng_sampling.choice(
                    correct_idx,
                    size=n_correct_sample,
                    replace=False
                )
            )
        else:
            selected_correct = np.array(
                [],
                dtype=np.int64
            )

        selected = np.concatenate(
            [
                selected_error,
                selected_correct
            ]
        )

        slice_weights = np.concatenate(
            [
                np.full(
                    n_error_sample,
                    (
                        n_errors /
                        n_error_sample
                    )
                    if n_error_sample > 0
                    else 0.0,
                    dtype=np.float64
                ),

                np.full(
                    n_correct_sample,
                    (
                        n_correct /
                        n_correct_sample
                    )
                    if n_correct_sample > 0
                    else 0.0,
                    dtype=np.float64
                ),
            ]
        )

        patient_data[patient][
            "target"
        ].append(
            target[selected]
        )

        patient_data[patient][
            "weight"
        ].append(
            slice_weights
        )

        for method, key in METHODS.items():

            values = data[
                key
            ].reshape(-1)

            patient_data[
                patient
            ][method].append(
                values[
                    selected
                ].astype(
                    np.float32
                )
            )

    if (
        index % 500 == 0
        or index == len(files)
    ):
        print(
            f"Prepared {index}/{len(files)} slices"
        )


# ============================================================
# CONCATENATE WITHIN EACH PATIENT
# ============================================================

for patient in patients:

    patient_data[patient]["target"] = (
        np.concatenate(
            patient_data[patient][
                "target"
            ]
        )
    )

    patient_data[patient]["weight"] = (
        np.concatenate(
            patient_data[patient][
                "weight"
            ]
        )
    )

    for method in METHODS:

        patient_data[
            patient
        ][method] = np.concatenate(
            patient_data[
                patient
            ][method]
        )


print("\nPatient data prepared.")


# ============================================================
# ORIGINAL COHORT ESTIMATES
# ============================================================

def combine_patients(
    selected_patients
):

    y_parts = []
    w_parts = []

    method_parts = {
        method: []
        for method in METHODS
    }

    for patient in selected_patients:

        d = patient_data[patient]

        y_parts.append(
            d["target"]
        )

        w_parts.append(
            d["weight"]
        )

        for method in METHODS:

            method_parts[
                method
            ].append(
                d[method]
            )

    y = np.concatenate(
        y_parts
    )

    w = np.concatenate(
        w_parts
    )

    scores = {
        method: np.concatenate(
            method_parts[method]
        )
        for method in METHODS
    }

    return y, w, scores


y_original, w_original, scores_original = (
    combine_patients(
        patients
    )
)


original_results = {}

print("\n" + "=" * 78)
print("ORIGINAL WEIGHTED COHORT AUPRC")
print("=" * 78)

for method in METHODS:

    value = weighted_auprc(
        y_original,
        scores_original[method],
        w_original
    )

    original_results[method] = value

    print(
        f"{method:10s}: "
        f"{value:.6f}"
    )


original_difference = (
    original_results["CAMUF"]
    - original_results["DE raw"]
)

print(
    "\nCAMUF - DE raw:",
    f"{original_difference:.6f}"
)


# ============================================================
# PAIRED PATIENT BOOTSTRAP
# ============================================================

rng_bootstrap = np.random.default_rng(
    RANDOM_SEED
)

bootstrap_rows = []

print("\n" + "=" * 78)
print("BOOTSTRAPPING")
print("=" * 78)


for b in range(N_BOOTSTRAPS):

    sampled_patients = (
        rng_bootstrap.choice(
            patients,
            size=len(patients),
            replace=True
        )
    )

    y, w, scores = combine_patients(
        sampled_patients
    )

    result = {
        "bootstrap": b
    }

    for method in METHODS:

        result[method] = (
            weighted_auprc(
                y,
                scores[method],
                w
            )
        )

    result["CAMUF_minus_DE_raw"] = (
        result["CAMUF"]
        - result["DE raw"]
    )

    bootstrap_rows.append(
        result
    )

    if (
        (b + 1) % 100 == 0
        or b == 0
    ):
        print(
            f"Completed "
            f"{b + 1}/{N_BOOTSTRAPS}"
        )


bootstrap_df = pd.DataFrame(
    bootstrap_rows
)


# ============================================================
# CONFIDENCE INTERVALS
# ============================================================

summary_rows = []

for method in METHODS:

    values = bootstrap_df[
        method
    ].values

    summary_rows.append({
        "metric": method,
        "original": (
            original_results[method]
        ),
        "bootstrap_mean": (
            values.mean()
        ),
        "ci_2.5": np.percentile(
            values,
            2.5
        ),
        "ci_97.5": np.percentile(
            values,
            97.5
        ),
    })


diff_values = bootstrap_df[
    "CAMUF_minus_DE_raw"
].values

summary_rows.append({
    "metric": "CAMUF - DE raw",
    "original": original_difference,
    "bootstrap_mean": diff_values.mean(),
    "ci_2.5": np.percentile(
        diff_values,
        2.5
    ),
    "ci_97.5": np.percentile(
        diff_values,
        97.5
    ),
})


summary_df = pd.DataFrame(
    summary_rows
)


# ============================================================
# PROBABILITY CAMUF > DE
# ============================================================

prob_camuf_better = float(
    np.mean(
        diff_values > 0
    )
)


print("\n" + "=" * 78)
print("PATIENT-LEVEL BOOTSTRAP RESULTS")
print("=" * 78)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

print(
    "\nProportion of bootstrap samples "
    "where CAMUF AUPRC > DE raw AUPRC:"
)

print(
    f"{prob_camuf_better:.4f}"
)


# ============================================================
# SAVE
# ============================================================

bootstrap_df.to_csv(
    OUTPUT_DIR /
    "patient_bootstrap_auprc_samples.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR /
    "patient_bootstrap_auprc_summary.csv",
    index=False
)

metadata = pd.DataFrame([
    {
        "dataset":
            "BraTS-Africa Glioma95",
        "patients":
            len(patients),
        "slices":
            len(files),
        "bootstrap_repetitions":
            N_BOOTSTRAPS,
        "sampling_per_class_per_slice":
            SAMPLES_PER_CLASS_PER_SLICE,
        "random_seed":
            RANDOM_SEED,
        "probability_camuf_gt_de":
            prob_camuf_better,
    }
])

metadata.to_csv(
    OUTPUT_DIR /
    "patient_bootstrap_metadata.csv",
    index=False
)

print(
    "\nSaved to:",
    OUTPUT_DIR
)
