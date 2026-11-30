
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from utils.config import PROJECT_ROOT
from utils import results
from utils.theme import data_unavailable, page_header, text_table


# ============================================================
# PAGE CONFIGURATION
# ============================================================



page_header(
    "BraTS-Africa External Validation",
    "Evaluate the frozen Adult BraTS-trained CAMUF model on BraTS-Africa without "
    "retraining or recalibration. Explore segmentation predictions, uncertainty maps, "
    "error detection and selective-review performance.",
    eyebrow="Case explorer",
    tags=["95 patients", "7,058 slices", "Frozen threshold 0.268"],
)


# ============================================================
# PATHS
# ============================================================

ROOT = PROJECT_ROOT / "external_validation/brats_africa"

MRI_DIR = ROOT / "processed_128/images"

CAMUF_DIR = (
    ROOT / "results/camuf_frozen/probabilities"
)

MC_DIR = ROOT / "results/uncertainty/mc"
TTA_DIR = ROOT / "results/uncertainty/tta"
DE_DIR = ROOT / "results/uncertainty/ensemble"

METRICS_PATH = (
    ROOT
    / "results/camuf_frozen/evaluation_weighted"
    / "global_weighted_metrics.csv"
)

BOOTSTRAP_PATH = (
    ROOT
    / "results/camuf_frozen/bootstrap"
    / "patient_bootstrap_auprc_summary.csv"
)

# Frozen review threshold from Adult BraTS validation.
# Do not optimize this threshold on external test labels.
CAMUF_REVIEW_THRESHOLD = 0.2680234113712375

MODALITIES = ["FLAIR", "T1", "T1ce", "T2"]


# ============================================================
# DATA LOADING
# ============================================================

@st.cache_data(show_spinner=False)
def discover_patients():

    patients = {}

    for path in sorted(CAMUF_DIR.glob("*.npz")):

        if "_slice_" not in path.name:
            continue

        patient_id = path.name.split("_slice_")[0]

        patients.setdefault(
            patient_id, []
        ).append(path.name)

    return patients


@st.cache_data(show_spinner=False, max_entries=80)
def load_npz(path):

    with np.load(path, allow_pickle=False) as data:
        return {
            key: data[key].copy()
            for key in data.files
        }


@st.cache_data(show_spinner=False, max_entries=80)
def load_npy(path):

    return np.load(path)


@st.cache_data(show_spinner=False)
def load_csv(path):

    if not path.exists():
        return None

    return pd.read_csv(path)


@st.cache_data(show_spinner=False, max_entries=20)
def rank_patient_slices_by_errors(patient, filenames):

    """
    Rank a patient's slices by the number of actual
    Deep Ensemble segmentation-error pixels.

    This ranking is for retrospective visualization.
    It must not be interpreted as a prospective
    error-detection procedure.
    """

    rankings = []

    for filename in filenames:

        path = CAMUF_DIR / filename

        try:
            with np.load(
                path,
                allow_pickle=False,
            ) as data:

                error_count = int(
                    np.count_nonzero(
                        data["error_target"]
                    )
                )

                tumor_count = int(
                    np.count_nonzero(
                        data["ground_truth"]
                    )
                )

            rankings.append(
                (
                    filename,
                    error_count,
                    tumor_count,
                )
            )

        except (OSError, KeyError, ValueError):
            continue

    rankings.sort(
        key=lambda item: (
            item[1],
            item[2],
        ),
        reverse=True,
    )

    return rankings


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_mri_channel(image, channel_index):

    image = np.asarray(image)

    if image.ndim != 3:
        raise ValueError(
            f"Expected 3D multimodal MRI, got {image.shape}"
        )

    if image.shape[0] == 4:
        return image[channel_index]

    if image.shape[-1] == 4:
        return image[..., channel_index]

    raise ValueError(
        f"Unexpected MRI shape: {image.shape}"
    )


def normalize_mri(image):

    image = np.asarray(
        image,
        dtype=np.float32,
    )

    valid = image[np.isfinite(image)]

    if valid.size == 0:
        return np.zeros_like(image)

    low, high = np.percentile(
        valid,
        [1, 99],
    )

    if high <= low:
        return np.zeros_like(image)

    return np.clip(
        (image - low) / (high - low),
        0,
        1,
    )


def dice_score(prediction, ground_truth):

    prediction = np.asarray(prediction) > 0
    ground_truth = np.asarray(ground_truth) > 0

    intersection = np.logical_and(
        prediction,
        ground_truth,
    ).sum()

    denominator = (
        prediction.sum()
        + ground_truth.sum()
    )

    if denominator == 0:
        return 1.0

    return float(
        2 * intersection / denominator
    )


def robust_limit(array, percentile=99.5):

    values = np.asarray(
        array,
        dtype=np.float32,
    )

    values = values[
        np.isfinite(values) & (values > 0)
    ]

    if values.size == 0:
        return 1.0

    return max(
        float(
            np.percentile(
                values,
                percentile,
            )
        ),
        1e-8,
    )


def slice_review_statistics(
    probability,
    actual_error,
    threshold,
):

    flagged = probability >= threshold

    actual_error = (
        np.asarray(actual_error) > 0
    )

    tp = int(
        np.count_nonzero(
            flagged & actual_error
        )
    )

    fp = int(
        np.count_nonzero(
            flagged & ~actual_error
        )
    )

    fn = int(
        np.count_nonzero(
            ~flagged & actual_error
        )
    )

    tn = int(
        np.count_nonzero(
            ~flagged & ~actual_error
        )
    )

    flagged_pixels = tp + fp

    total_errors = tp + fn

    precision = (
        tp / flagged_pixels
        if flagged_pixels > 0
        else np.nan
    )

    recall = (
        tp / total_errors
        if total_errors > 0
        else np.nan
    )

    review_fraction = (
        flagged_pixels / flagged.size
    )

    return {
        "flagged": flagged,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged_pixels": flagged_pixels,
        "total_errors": total_errors,
        "precision": precision,
        "recall": recall,
        "review_fraction": review_fraction,
    }


def draw_mri(ax, image, title):

    ax.imshow(
        normalize_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_mask(ax, mask, title):

    ax.imshow(
        mask,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_error_overlay(
    ax,
    image,
    error,
    title,
):

    ax.imshow(
        normalize_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    overlay = np.ma.masked_where(
        ~error,
        error.astype(float),
    )

    ax.imshow(
        overlay,
        cmap="Reds",
        vmin=0,
        vmax=1,
        alpha=0.9,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_uncertainty(
    ax,
    uncertainty,
    title,
    vmax,
):

    image = ax.imshow(
        uncertainty,
        cmap="inferno",
        vmin=0,
        vmax=vmax,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=11)
    ax.axis("off")

    return image


def draw_probability_overlay(
    ax,
    image,
    probability,
    title,
    vmax,
):

    ax.imshow(
        normalize_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    normalized = np.clip(
        probability / max(vmax, 1e-8),
        0,
        1,
    )

    alpha = np.where(
        normalized >= 0.05,
        0.85 * normalized,
        0.0,
    )

    ax.imshow(
        probability,
        cmap="inferno",
        vmin=0,
        vmax=vmax,
        alpha=alpha,
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=11)
    ax.axis("off")


def draw_review_overlay(
    ax,
    image,
    flagged,
    actual_error,
):

    ax.imshow(
        normalize_mri(image),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    # 0 = unflagged, no error
    # 1 = true positive
    # 2 = false positive
    # 3 = false negative

    classification = np.zeros(
        flagged.shape,
        dtype=np.uint8,
    )

    classification[
        flagged & actual_error
    ] = 1

    classification[
        flagged & ~actual_error
    ] = 2

    classification[
        ~flagged & actual_error
    ] = 3

    from matplotlib.colors import ListedColormap

    cmap = ListedColormap(
        [
            "#00000000",
            "#00cc66",
            "#ffb000",
            "#e63946",
        ]
    )

    masked = np.ma.masked_where(
        classification == 0,
        classification,
    )

    ax.imshow(
        masked,
        cmap=cmap,
        vmin=0,
        vmax=3,
        interpolation="nearest",
        alpha=0.9,
    )

    ax.set_title(
        "CAMUF Selective Review",
        fontsize=11,
    )

    ax.axis("off")


# ============================================================
# PATIENT SELECTION
# ============================================================

patients = discover_patients()

if not patients:

    data_unavailable(
        "BraTS-Africa caches are not available on this machine",
        "The slice viewer needs the external MRI slices, uncertainty maps and frozen "
        "CAMUF probabilities, which are not stored in git. The cohort-level results "
        "below are read from tracked files.",
        [
            ("MRI slices", MRI_DIR),
            ("Frozen CAMUF probabilities", CAMUF_DIR),
            ("MC Dropout uncertainty", MC_DIR),
            ("Enhanced TTA uncertainty", TTA_DIR),
            ("Deep Ensemble uncertainty", DE_DIR),
        ],
        PROJECT_ROOT,
    )

    tracked_metrics = results.africa_metrics()
    tracked_bootstrap = results.africa_bootstrap()

    if tracked_metrics is not None:
        st.subheader("Cohort-level error detection")
        st.dataframe(
            text_table(
                tracked_metrics,
                {"AUROC": "{:.4f}", "AUPRC": "{:.4f}", "AUPRC lift": "{:.1f}×", "Brier": "{:.4f}", "ECE": "{:.4f}"},
            ),
            hide_index=True,
            width="stretch",
        )

    if tracked_bootstrap is not None:
        st.subheader("Patient-level bootstrap AUPRC (95% CI)")
        st.dataframe(
            text_table(
                tracked_bootstrap,
                {"AUPRC": "{:.4f}", "Bootstrap mean": "{:.4f}", "CI low": "{:.4f}", "CI high": "{:.4f}"},
            ),
            hide_index=True,
            width="stretch",
        )

    st.page_link(
        "pages/05_Results_Overview.py",
        label="Open Results Overview (works without local data)",
        icon=":material/monitoring:",
    )

    st.stop()


st.subheader("Select BraTS-Africa MRI")

col1, col2, col3 = st.columns(3)

with col1:

    patient = st.selectbox(
        "Patient",
        sorted(patients.keys()),
    )


ranked_slices = rank_patient_slices_by_errors(
    patient,
    tuple(patients[patient]),
)

if not ranked_slices:

    st.error(
        f"No readable slices found for {patient}."
    )

    st.stop()


ranked_filenames = [
    item[0]
    for item in ranked_slices
]

error_counts = {
    item[0]: item[1]
    for item in ranked_slices
}


with col2:

    filename = st.selectbox(
        "Slice",
        ranked_filenames,
        format_func=lambda name: (
            name.split("_slice_")[-1]
            .replace(".npz", "")
            + f" — {error_counts[name]} errors"
        ),
        key=f"africa_slice_{patient}",
    )


with col3:

    modality = st.selectbox(
        "MRI modality",
        MODALITIES,
        index=0,
    )


st.caption(
    "Slices are ordered by actual Deep Ensemble "
    "error count, with the most informative "
    "retrospective example first. "
    "This uses ground-truth labels only for "
    "visualization selection, not for model inference."
)


# ============================================================
# LOAD SELECTED SLICE
# ============================================================

required_files = {
    "CAMUF": CAMUF_DIR / filename,
    "MC Dropout": MC_DIR / filename,
    "TTA": TTA_DIR / filename,
    "Deep Ensemble": DE_DIR / filename,
}

missing = [
    f"{name}: {path}"
    for name, path in required_files.items()
    if not path.exists()
]

if missing:

    st.error(
        "Missing uncertainty cache files:\n\n"
        + "\n\n".join(missing)
    )

    st.stop()


camuf_data = load_npz(
    required_files["CAMUF"]
)

mc_data = load_npz(
    required_files["MC Dropout"]
)

tta_data = load_npz(
    required_files["TTA"]
)

de_data = load_npz(
    required_files["Deep Ensemble"]
)


source_filename = (
    Path(
        str(
            camuf_data[
                "source_filename"
            ].item()
        )
    )
    .with_suffix(".npy")
    .name
)

mri_path = MRI_DIR / source_filename

if not mri_path.exists():

    st.error(
        f"MRI image not found: {mri_path}"
    )

    st.stop()


mri_data = load_npy(mri_path)

mri = get_mri_channel(
    mri_data,
    MODALITIES.index(modality),
)


camuf = np.asarray(
    camuf_data["camuf_probability"],
    dtype=np.float32,
)

gt = np.asarray(
    camuf_data["ground_truth"],
) > 0

prediction = np.asarray(
    camuf_data["reference_prediction"],
) > 0

error = np.asarray(
    camuf_data["error_target"],
) > 0


mc_uncertainty = np.asarray(
    mc_data["uncertainty"],
    dtype=np.float32,
)

tta_uncertainty = np.asarray(
    tta_data["uncertainty"],
    dtype=np.float32,
)

de_uncertainty = np.asarray(
    de_data["uncertainty"],
    dtype=np.float32,
)


# ============================================================
# DATA VALIDATION
# ============================================================

if not np.array_equal(
    error,
    prediction != gt,
):

    st.error(
        "Saved error target is inconsistent with "
        "Deep Ensemble segmentation and ground truth."
    )

    st.stop()


arrays_to_check = {
    "MRI": mri,
    "CAMUF": camuf,
    "Ground truth": gt,
    "Segmentation": prediction,
    "MC Dropout": mc_uncertainty,
    "TTA": tta_uncertainty,
    "Deep Ensemble": de_uncertainty,
}

for name, array in arrays_to_check.items():

    if array.shape != camuf.shape:

        st.error(
            f"{name} shape mismatch: "
            f"{array.shape} vs {camuf.shape}"
        )

        st.stop()


# ============================================================
# VISUALIZATION SETTINGS
# ============================================================

st.subheader("Visualization Settings")

settings1, settings2 = st.columns(2)

with settings1:

    camuf_scale = st.radio(
        "CAMUF probability display",
        [
            "Enhanced contrast",
            "Absolute probability (0–1)",
        ],
        horizontal=True,
    )

with settings2:

    show_overlay = st.checkbox(
        "Show CAMUF overlay on MRI",
        value=True,
    )


if camuf_scale == "Enhanced contrast":

    camuf_vmax = robust_limit(
        camuf,
        percentile=99.5,
    )

else:

    camuf_vmax = 1.0


# ============================================================
# MRI AND SEGMENTATION VISUALIZATION
# ============================================================

st.subheader("MRI and Segmentation")

fig1, axes1 = plt.subplots(
    1,
    4,
    figsize=(16, 4.2),
    constrained_layout=True,
)

draw_mri(
    axes1[0],
    mri,
    f"Input MRI ({modality})",
)

draw_mask(
    axes1[1],
    gt,
    "Ground Truth",
)

draw_mask(
    axes1[2],
    prediction,
    "Deep Ensemble Segmentation",
)

draw_error_overlay(
    axes1[3],
    mri,
    error,
    "Actual Segmentation Errors",
)

st.pyplot(
    fig1,
    width="stretch",
)

plt.close(fig1)


# ============================================================
# UNCERTAINTY COMPARISON
# ============================================================

st.subheader("Uncertainty Method Comparison")

fig2, axes2 = plt.subplots(
    1,
    4,
    figsize=(16, 4.2),
    constrained_layout=True,
)

methods = [
    (
        "MC Dropout",
        mc_uncertainty,
        robust_limit(mc_uncertainty),
    ),
    (
        "Enhanced TTA",
        tta_uncertainty,
        robust_limit(tta_uncertainty),
    ),
    (
        "Deep Ensemble",
        de_uncertainty,
        robust_limit(de_uncertainty),
    ),
    (
        "CAMUF",
        camuf,
        camuf_vmax,
    ),
]

for ax, (name, array, vmax) in zip(
    axes2,
    methods,
):

    draw_uncertainty(
        ax,
        array,
        name,
        vmax,
    )


st.pyplot(
    fig2,
    width="stretch",
)

plt.close(fig2)

st.caption(
    "MC Dropout, TTA, and Deep Ensemble use "
    "method-specific visualization scaling. "
    "CAMUF estimates segmentation-error "
    "probability. Heatmap brightness is not "
    "directly comparable across methods."
)


# ============================================================
# CAMUF OVERLAY
# ============================================================

if show_overlay:

    st.subheader(
        "CAMUF Error-Probability Overlay"
    )

    fig3, axes3 = plt.subplots(
        1,
        2,
        figsize=(11, 5),
        constrained_layout=True,
    )

    draw_probability_overlay(
        axes3[0],
        mri,
        camuf,
        "CAMUF Probability Overlay",
        camuf_vmax,
    )

    draw_error_overlay(
        axes3[1],
        mri,
        error,
        "Actual Error Locations",
    )

    st.pyplot(
        fig3,
        width="stretch",
    )

    plt.close(fig3)


# ============================================================
# SLICE METRICS
# ============================================================

st.subheader("Selected Slice Statistics")

slice_dice = dice_score(
    prediction,
    gt,
)

error_pixels = int(
    np.count_nonzero(error)
)

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric(
    "Deep Ensemble Dice",
    f"{slice_dice:.4f}",
)

metric2.metric(
    "Actual Error Pixels",
    f"{error_pixels:,}",
)

metric3.metric(
    "Error Pixel Fraction",
    f"{np.mean(error):.3%}",
)

metric4.metric(
    "Maximum CAMUF Probability",
    f"{np.max(camuf):.4f}",
)


# ============================================================
# SELECTIVE REVIEW ANALYSIS
# ============================================================

st.subheader("CAMUF Selective Review")

st.write(
    "CAMUF flags pixels for human review when "
    "their estimated error probability exceeds "
    "the threshold selected on Adult BraTS "
    "validation data."
)

st.info(
    "Frozen Adult CAMUF review threshold: "
    f"{CAMUF_REVIEW_THRESHOLD:.6f}. "
    "The threshold is not tuned using "
    "BraTS-Africa test labels."
)


review = slice_review_statistics(
    camuf,
    error,
    CAMUF_REVIEW_THRESHOLD,
)


review_col1, review_col2, review_col3 = (
    st.columns(3)
)

review_col1.metric(
    "Flagged Pixels",
    f"{review['flagged_pixels']:,}",
)

review_col2.metric(
    "True Positive Pixels",
    f"{review['tp']:,}",
)

review_col3.metric(
    "False Positive Pixels",
    f"{review['fp']:,}",
)


review_col4, review_col5, review_col6 = (
    st.columns(3)
)

review_col4.metric(
    "Error Recall",
    (
        f"{review['recall']:.2%}"
        if np.isfinite(review["recall"])
        else "N/A"
    ),
)

review_col5.metric(
    "Review Precision",
    (
        f"{review['precision']:.2%}"
        if np.isfinite(review["precision"])
        else "N/A"
    ),
)

review_col6.metric(
    "Review Fraction",
    f"{review['review_fraction']:.2%}",
)


fig4, axes4 = plt.subplots(
    1,
    2,
    figsize=(11, 5),
    constrained_layout=True,
)

draw_review_overlay(
    axes4[0],
    mri,
    review["flagged"],
    error,
)

draw_error_overlay(
    axes4[1],
    mri,
    error,
    "Actual Segmentation Errors",
)

st.pyplot(
    fig4,
    width="stretch",
)

plt.close(fig4)

st.markdown(
    "**Overlay legend:** "
    "🟢 True positive (correctly flagged error) · "
    "🟠 False positive (unnecessary review) · "
    "🔴 False negative (missed error)"
)

st.caption(
    "These selective-review results describe "
    "only the currently selected slice. "
    "They are not aggregate external-test "
    "performance estimates."
)


# ============================================================
# GLOBAL EXTERNAL EVALUATION
# ============================================================

st.subheader(
    "Quantitative External Validation"
)

metrics = load_csv(
    METRICS_PATH
)

if metrics is not None:

    display_metrics = metrics.rename(
        columns={
            "method": "Method",
            "auroc": "AUROC ↑",
            "auprc": "AUPRC ↑",
            "prevalence": "Error Prevalence",
            "auprc_prevalence_lift": "AUPRC Lift",
            "brier": "Brier ↓",
            "ece_15": "ECE ↓",
        }
    ).copy()

    st.dataframe(
        display_metrics,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(
                format="%.6f"
            )
            for column in display_metrics.select_dtypes(
                include="number"
            ).columns
        },
    )

    st.caption(
        "Full external evaluation: 95 patients, "
        "7,058 slices, 128 × 128 resolution. "
        "AUROC and AUPRC measure error-ranking "
        "performance; Brier and ECE measure "
        "probability calibration."
    )

else:

    st.warning(
        f"Metrics file not found: {METRICS_PATH}"
    )


# ============================================================
# PATIENT BOOTSTRAP
# ============================================================

st.subheader(
    "Patient-Level Bootstrap Analysis"
)

bootstrap = load_csv(
    BOOTSTRAP_PATH
)

if bootstrap is not None:

    st.dataframe(
        bootstrap,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(
                format="%.6f"
            )
            for column in bootstrap.select_dtypes(
                include="number"
            ).columns
        },
    )

    difference = bootstrap.loc[
        bootstrap["metric"] == "CAMUF - DE raw"
    ]

    if not difference.empty:

        row = difference.iloc[0]

        st.success(
            "CAMUF has higher external AUPRC "
            "than raw Deep Ensemble uncertainty. "
            f"Observed difference: "
            f"{row['original']:.4f}; "
            f"patient-bootstrap 95% CI: "
            f"[{row['ci_2.5']:.4f}, "
            f"{row['ci_97.5']:.4f}]."
        )

else:

    st.warning(
        f"Bootstrap file not found: {BOOTSTRAP_PATH}"
    )


# ============================================================
# RESEARCH INTERPRETATION
# ============================================================

st.subheader("Research Interpretation")

st.markdown(
    """
    **1. External generalization**

    CAMUF was trained on Adult BraTS and evaluated
    on BraTS-Africa without retraining or
    recalibration. This provides evidence of
    transfer to a different dataset.

    **2. Error-detection performance**

    CAMUF achieves the highest AUPRC among the
    evaluated external uncertainty methods.

    **3. AUROC and AUPRC are different**

    Deep Ensemble achieves a higher AUROC,
    whereas CAMUF achieves a higher AUPRC.
    Because segmentation errors are relatively
    rare, AUPRC is particularly informative.

    **4. Selective review**

    CAMUF can prioritize pixels for review
    using a frozen threshold. Review precision,
    error recall, and review fraction describe
    the trade-off between detecting errors and
    reviewing additional pixels.

    **5. Calibration**

    Higher AUPRC does not automatically imply
    better probability calibration. In this
    external evaluation, calibrated Deep
    Ensemble achieves lower ECE than CAMUF.

    **6. Limitations**

    External validation supports the study of
    cross-dataset generalization, but does not
    establish clinical safety or universal
    robustness across hospitals and scanners.
    """
)


with st.expander("Experimental Details"):

    st.markdown(
        f"""
        - Dataset: BraTS-Africa
        - Patients: 95
        - Slices: 7,058
        - Image size: 128 × 128
        - Modalities: FLAIR, T1, T1ce, T2
        - Segmentation reference: Deep Ensemble
        - Error target: Deep Ensemble prediction
          differs from ground truth
        - CAMUF output: estimated pixelwise
          segmentation-error probability
        - Frozen review threshold:
          `{CAMUF_REVIEW_THRESHOLD:.15f}`
        - No external retraining or recalibration
        """
    )
