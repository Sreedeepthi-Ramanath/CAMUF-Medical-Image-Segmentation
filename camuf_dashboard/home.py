
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from utils import charts, results
from utils.theme import (
    METHOD_COLORS,
    case_gallery,
    footer,
    hero,
    info_card,
    kpi_cards,
    note,
    panel_heading,
    pipeline,
    section_header,
    team,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# HEADER
# ============================================================

hero(
    kicker="Praktikum project · Medical image processing · 2026",
    title="CAMUF",
    subtitle="Calibrated Adaptive Multi-source Uncertainty Fusion for brain tumour segmentation",
    lead=(
        "CAMUF combines complementary uncertainty signals from Monte Carlo Dropout, Enhanced "
        "Test-Time Augmentation and Deep Ensembles to estimate the probability that each pixel "
        "of a segmentation is wrong. It does not replace the segmentation model: it points to "
        "the regions that most need a second look."
    ),
    stats=[
        (f"{results.PATIENT_SPLIT['Patients'].sum():,}", "adult patients"),
        ("3", "cohorts"),
        ("4", "methods"),
        ("13", "features"),
    ],
    image="case/overlay.jpg",
    image_title="CAMUF error-probability map",
    image_caption="FLAIR slice with the predicted error probability overlaid",
)


# ============================================================
# HEADLINE RESULTS
# ============================================================

adult = results.adult_test_metrics()
res = results.resolution_methods()
boot = results.africa_bootstrap()
ops = results.review_operating_points()
CAMUF_COLOR = METHOD_COLORS["CAMUF"]
BASELINE_COLOR = "#b9c8c7"

cards = []
if adult is not None:
    row = adult.set_index("Method").loc["CAMUF"]
    best = adult[adult["Method"] != "CAMUF"].sort_values("AUPRC").iloc[-1]
    cards.append(
        {
            "label": "Adult test AUPRC",
            "value": f"{row['AUPRC']:.3f}",
            "icon": "target",
            "delta": f"{(row['AUPRC'] / best['AUPRC'] - 1) * 100:+.1f}%",
            "bars": [
                ("CAMUF", row["AUPRC"], CAMUF_COLOR, f"{row['AUPRC']:.3f}"),
                (best["Method"], best["AUPRC"], BASELINE_COLOR, f"{best['AUPRC']:.3f}"),
            ],
        }
    )
if ops is not None:
    one = ops.iloc[(ops["Review coverage (%)"] - 1.0).abs().argmin()]
    cards.append(
        {
            "label": "Errors caught at 1% review",
            "value": f"{one['Errors captured (%)']:.0f}%",
            "icon": "search",
            "progress": (one["Errors captured (%)"] / 100, CAMUF_COLOR),
            "note": "Reviewing only the top 1% of pixels",
        }
    )
if res is not None:
    at240 = res[res["Resolution"] == "240 × 240"].set_index("Method")
    if "CAMUF" in at240.index:
        base240 = at240.drop("CAMUF")["AUPRC"].astype(float)
        cards.append(
            {
                "label": "240 × 240 AUPRC",
                "value": f"{at240.loc['CAMUF', 'AUPRC']:.3f}",
                "icon": "grid",
                "delta": f"{(at240.loc['CAMUF', 'AUPRC'] / base240.max() - 1) * 100:+.1f}%",
                "bars": [
                    ("CAMUF", at240.loc["CAMUF", "AUPRC"], CAMUF_COLOR, f"{at240.loc['CAMUF', 'AUPRC']:.3f}"),
                    (base240.idxmax(), base240.max(), BASELINE_COLOR, f"{base240.max():.3f}"),
                ],
            }
        )
if boot is not None:
    camuf = boot[boot["Method"] == "CAMUF"]
    de = boot[boot["Method"] == "DE raw"]
    if not camuf.empty and not de.empty:
        c, d = camuf.iloc[0], de.iloc[0]
        cards.append(
            {
                "label": "BraTS-Africa AUPRC",
                "value": f"{c['AUPRC']:.3f}",
                "icon": "globe",
                "delta": f"{(c['AUPRC'] / d['AUPRC'] - 1) * 100:+.1f}%",
                "bars": [
                    ("CAMUF", c["AUPRC"], CAMUF_COLOR, f"{c['AUPRC']:.3f}"),
                    ("Deep Ensemble", d["AUPRC"], BASELINE_COLOR, f"{d['AUPRC']:.3f}"),
                ],
            }
        )
if cards:
    kpi_cards(cards)


# ============================================================
# RESULTS AT A GLANCE
# ============================================================

section_header(1, "Results at a glance", "Error detection in all three cohorts and how much review effort it saves.")

cohorts = results.cohort_auprc()
gain = results.cohort_gain()
curve = results.review_curve()

left, right = st.columns([1.1, 1], gap="medium")

with left, st.container(border=True):
    panel_heading(
        "Error detection across cohorts",
        "AUPRC, higher is better. CAMUF ranks first in all three cohorts.",
    )
    if cohorts is not None:
        st.altair_chart(
            charts.cohort_slopes(cohorts, "AUPRC", "AUPRC", results.COHORTS),
            width="stretch",
        )

with right, st.container(border=True):
    panel_heading(
        "CAMUF gain over the best single method",
        "Relative AUPRC improvement over the strongest baseline in each cohort.",
    )
    if gain is not None:
        gain_view = gain.assign(
            Label=gain["Cohort"] + "  (vs " + gain["Best baseline"] + ")"
        )
        st.altair_chart(
            charts.value_bars(
                gain_view,
                "Label",
                "Relative gain (%)",
                "Relative AUPRC gain (%)",
                value_format="+.1f",
                label_suffix="%",
                height=300,
                color=CAMUF_COLOR,
            ),
            width="stretch",
        )

with st.container(border=True):
    panel_heading(
        "Review effort vs errors caught",
        "Adult test cohort. Pixels are reviewed in order of CAMUF error probability.",
    )
    if curve is not None and ops is not None:
        marks = ops[(ops["Review coverage (%)"] >= 0.2) & (ops["Review coverage (%)"] <= 1.5)].copy()
        marks = marks.rename(columns={"Review coverage (%)": "Reviewed (%)"})
        marks["label"] = marks.apply(
            lambda r: f"{r['Reviewed (%)']:.2f}% → {r['Errors captured (%)']:.0f}%", axis=1
        )
        st.altair_chart(
            charts.single_line(
                curve,
                "Reviewed (%)",
                "Errors captured (%)",
                "Pixels reviewed (%, log scale)",
                "Errors captured (%)",
                color=CAMUF_COLOR,
                x_log=True,
                x_format=".2f",
                highlight=marks,
                x_domain=(0.01, 100),
                height=280,
                area=True,
            ),
            width="stretch",
        )

st.page_link(
    "pages/05_Results_Overview.py",
    label="Open the full results",
    icon=":material/arrow_forward:",
)


# ============================================================
# ONE CASE, STEP BY STEP
# ============================================================

section_header(2, "On a real case", "One slice from the adult BraTS 2023 data, taken from the report figures.")

case_gallery(
    title="From MRI to a review map",
    subtitle="The segmentation network outlines the tumour; CAMUF marks where that outline is likely wrong.",
    badge="BraTS-GLI-00028-000 · slice 62",
    steps=[
        ("case/flair.jpg", "FLAIR MRI", "One of the four input modalities"),
        ("case/segmentation.jpg", "Deep Ensemble segmentation", "Reference tumour mask"),
        ("case/overlay.jpg", "CAMUF error probability", "Brighter means more likely wrong"),
        ("case/review_region.jpg", "Region flagged for review", "Outline of the high-probability pixels"),
    ],
    maps_title="Same slice, four uncertainty maps",
    maps=[
        ("case/true_errors.jpg", "True errors", "Where the mask is actually wrong", "#94a3b8"),
        ("case/map_mc.jpg", "MC Dropout", "Single source", METHOD_COLORS["MC Dropout"]),
        ("case/map_tta.jpg", "Enhanced TTA", "Single source", METHOD_COLORS["Enhanced TTA"]),
        ("case/map_de.jpg", "Deep Ensemble", "Single source", METHOD_COLORS["Deep Ensemble"]),
        ("case/map_camuf.jpg", "CAMUF", "Calibrated fusion", METHOD_COLORS["CAMUF"]),
    ],
    footnote=(
        "Purple outline: true error boundary. In this example the single-method maps light up only "
        "small parts of the error region, while the CAMUF map covers most of it. One slice is an "
        "illustration, not evidence; the cohort-level numbers are in section 01."
    ),
)


# ============================================================
# ARCHITECTURE AND WORKFLOW
# ============================================================

section_header(3, "How CAMUF works", "Six steps from multimodal MRI to a pixelwise error-probability map.")

pipeline(
    [
        {
            "title": "Multimodal MRI",
            "body": "Four co-registered MRI sequences per slice are the model inputs.",
            "icon": "scan",
            "chips": ["FLAIR", "T1", "T1ce", "T2"],
        },
        {
            "title": "Segmentation",
            "body": "A multimodal 2D U-Net segments the tumour; the Deep Ensemble mask is the reference.",
            "icon": "unet",
        },
        {
            "title": "Uncertainty",
            "body": "Three estimators measure how unsure the model is at each pixel.",
            "icon": "layers",
            "branches": [
                ("MC Dropout", METHOD_COLORS["MC Dropout"]),
                ("Enhanced TTA", METHOD_COLORS["Enhanced TTA"]),
                ("Deep Ensemble", METHOD_COLORS["Deep Ensemble"]),
            ],
        },
        {
            "title": "Calibration",
            "body": "Isotonic regression per branch turns each signal into an error probability.",
            "icon": "sliders",
        },
        {
            "title": "Learned fusion",
            "body": "13 calibrated and prediction-derived features feed a small MLP.",
            "icon": "fusion",
            "chips": ["13 → 32 → 16 → 1"],
            "highlight": True,
        },
        {
            "title": "Error map",
            "body": "Pixelwise error probability; the highest-ranked pixels are flagged for review.",
            "icon": "flag",
        },
    ]
)

def add_box(ax, x, y, w, h, title, subtitle="", color="#edf3fa"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.4,
        edgecolor="#52667b",
        facecolor=color,
    )
    ax.add_patch(patch)

    ax.text(
        x + w / 2,
        y + h * (0.63 if subtitle else 0.5),
        title,
        ha="center",
        va="center",
        fontsize=10.5,
        fontweight="bold",
        color="#182638",
    )

    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.31,
            subtitle,
            ha="center",
            va="center",
            fontsize=8.1,
            color="#435467",
        )


def arrow(ax, start, end):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color="#52667b",
            connectionstyle="arc3,rad=0",
        )
    )


def architecture_figure():
    fig, ax = plt.subplots(figsize=(13, 11))
    fig.patch.set_facecolor("white")

    ax.set_xlim(0, 12)
    ax.set_ylim(0, 11.5)
    ax.axis("off")

    add_box(
        ax, 4.3, 10.35, 3.4, 0.75,
        "Multimodal Brain MRI",
        "FLAIR | T1 | T1ce | T2",
        "#e7f1ff",
    )

    add_box(
        ax, 0.5, 8.65, 3.2, 0.85,
        "MC Dropout",
        "Stochastic forward passes",
        "#edf3fa",
    )

    add_box(
        ax, 4.4, 8.65, 3.2, 0.85,
        "Enhanced TTA",
        "Augmented predictions",
        "#edf3fa",
    )

    add_box(
        ax, 8.3, 8.65, 3.2, 0.85,
        "Deep Ensemble",
        "Multiple model predictions",
        "#edf3fa",
    )

    for x in [2.1, 6.0, 9.9]:
        arrow(ax, (6.0, 10.35), (x, 9.5))

    for x, title in [
        (0.5, "MC Calibration"),
        (4.4, "TTA Calibration"),
        (8.3, "Ensemble Calibration"),
    ]:
        add_box(
            ax, x, 7.1, 3.2, 0.8,
            title,
            "Isotonic regression",
            "#eaf7f2",
        )

    for x in [2.1, 6.0, 9.9]:
        arrow(ax, (x, 8.65), (x, 7.9))

    add_box(
        ax, 3.7, 5.35, 4.6, 0.9,
        "13-Dimensional Fusion Features",
        "Calibrated signals + prediction-derived features",
        "#fff2db",
    )

    for x in [2.1, 6.0, 9.9]:
        arrow(ax, (x, 7.1), (6.0, 6.25))

    add_box(
        ax, 3.7, 3.7, 4.6, 0.9,
        "Learned CAMUF Fusion",
        "MLP: 13 -> 32 -> 16 -> 1",
        "#f2eafe",
    )

    arrow(ax, (6.0, 5.35), (6.0, 4.6))

    add_box(
        ax, 3.7, 2.0, 4.6, 0.9,
        "Pixelwise Error Probability",
        "Estimated likelihood of segmentation error",
        "#ffe9e7",
    )

    arrow(ax, (6.0, 3.7), (6.0, 2.9))

    add_box(
        ax, 3.7, 0.4, 4.6, 0.8,
        "Uncertainty Heatmap",
        "Potential regions for review",
        "#e7f1ff",
    )

    arrow(ax, (6.0, 2.0), (6.0, 1.2))

    fig.tight_layout(pad=1)
    return fig


with st.expander("Architecture diagram", expanded=False, icon=":material/account_tree:"):
    fig = architecture_figure()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "Conceptual architecture. Deep Ensemble provides the reference segmentation used "
        "to define the error target. CAMUF predicts errors relative to this reference."
    )


# ============================================================
# THE DATA
# ============================================================

section_header(4, "The data", "Patient-level split of BraTS 2023 and the cohorts used for evaluation.")

sizes = results.cohort_sizes()
split_col, size_col = st.columns([1, 1.1], gap="medium")

with split_col, st.container(border=True):
    panel_heading(
        "Patient-level split of BraTS 2023",
        f"{results.PATIENT_SPLIT['Patients'].sum():,} adult glioma patients. No patient appears in more than one split.",
    )
    st.altair_chart(
        charts.donut(results.PATIENT_SPLIT, "Split", "Patients", list(results.PATIENT_SPLIT["Split"])),
        width="stretch",
    )

with size_col, st.container(border=True):
    panel_heading(
        "Evaluated cohorts",
        "Tumour-containing slices evaluated per cohort (patients in brackets).",
    )
    if sizes is not None:
        size_view = sizes.assign(Label=sizes["Cohort"] + "  (" + sizes["Patients"].astype(str) + ")")
        st.altair_chart(
            charts.value_bars(
                size_view,
                "Label",
                "Slices",
                "Slices",
                height=260,
                highlight=size_view["Label"].iloc[0],
            ),
            width="stretch",
        )

note(
    "CAMUF estimates pixelwise segmentation-error probability. "
    "It does not generate a new segmentation mask.",
    title="Note.",
)


# ============================================================
# RESEARCH QUESTIONS
# ============================================================

section_header(5, "What the experiments examine")

q1, q2, q3 = st.columns(3, gap="medium")
with q1:
    info_card(
        "Error detection on BraTS Adult",
        "Does learned fusion find segmentation errors better than MC Dropout, TTA or a "
        "Deep Ensemble alone? Evaluated on 251 held-out patients.",
        icon_name="target",
        link="Results Overview",
    )
with q2:
    info_card(
        "Resolution",
        "The full pipeline was repeated at 240 × 240 to see how CAMUF behaves at native "
        "resolution compared with 128 × 128.",
        icon_name="grid",
        link="Resolution Comparison",
    )
with q3:
    info_card(
        "Generalization",
        "The frozen adult CAMUF model was applied to BraTS-Africa without retraining or "
        "recalibration, plus an exploratory pediatric pilot.",
        icon_name="globe",
        link="BraTS-Africa Validation",
    )

st.write("")
st.markdown(
    "The principal contribution is a **learned, calibrated multi-source uncertainty fusion "
    "framework**. Instead of relying on a single uncertainty estimator, CAMUF combines "
    "complementary signals and learns to identify segmentation errors relative to a "
    "reference segmentation."
)

section_header(6, "Project team", "Praktikum report, October 2026.")

team(
    [
        (
            "Student team",
            [
                ("Roshan Kumar Gupta", "Praktikum student"),
                ("Manisha Samal", "Praktikum student"),
                ("Sreedeepthi Ramanath", "Praktikum student"),
            ],
            False,
        ),
        (
            "Supervision",
            [
                ("Prof. Dr. Radu Timofte", "Supervisor"),
                ("Dr. Fayaz Ali", "Project advisor"),
            ],
            True,
        ),
    ]
)

st.write("")
note(
    "CAMUF has not been validated for autonomous clinical decision-making.",
    kind="caution",
    title="Research prototype only.",
)

footer()
