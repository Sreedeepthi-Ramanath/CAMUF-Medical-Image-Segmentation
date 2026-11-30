"""Results Overview: every headline result, read from tracked files only."""

import pandas as pd
import streamlit as st

from utils import charts, results
from utils.config import PROJECT_ROOT
from utils.theme import METHOD_COLORS, METHOD_ORDER, footer, kpi_cards, method_name, note, page_header, panel_heading, text_table


page_header(
    "Results Overview",
    "Segmentation-error detection, calibration, review efficiency, feature ablation, "
    "resolution and external validation. Every number on this page is read from result "
    "files in the repository, so the page works without the large prediction caches.",
    eyebrow="Evaluation",
    tags=["Adult BraTS 2023 test cohort", "251 patients · 16,434 slices", "Error target: Deep Ensemble segmentation error"],
)

metrics = results.adult_test_metrics()
summary = results.camuf_exact_summary()

if metrics is None:
    st.warning("The result files in `results/final_results/` were not found.")
    st.stop()

by_method = metrics.set_index("Method")
camuf_auprc = by_method.loc["CAMUF", "AUPRC"]
baseline_best = by_method.drop(index="CAMUF")["AUPRC"].astype(float)
best_name, best_auprc = baseline_best.idxmax(), baseline_best.max()

ops = results.review_operating_points()
capture_1pct = None
if ops is not None:
    row = ops.iloc[(ops["Review coverage (%)"] - 1.0).abs().argmin()]
    capture_1pct = row["Errors captured (%)"]

kpi_cards(
    [
        {
            "label": "CAMUF AUPRC",
            "value": f"{camuf_auprc:.3f}",
            "icon": "target",
            "delta": f"{(camuf_auprc / best_auprc - 1) * 100:+.1f}%",
            "bars": [
                ("CAMUF", camuf_auprc, METHOD_COLORS["CAMUF"], f"{camuf_auprc:.3f}"),
                (best_name, best_auprc, "#b9c8c7", f"{best_auprc:.3f}"),
            ],
        },
        {
            "label": "Relative AUPRC gain",
            "value": f"{(camuf_auprc / best_auprc - 1) * 100:+.1f}%",
            "icon": "chart",
            "note": f"vs the best single method, {best_name}",
        },
        {
            "label": "Errors caught at 1% review",
            "value": f"{capture_1pct:.0f}%" if capture_1pct is not None else "–",
            "icon": "search",
            "progress": (capture_1pct / 100, METHOD_COLORS["CAMUF"]) if capture_1pct is not None else None,
            "note": "Pixels ranked by CAMUF probability",
        },
        {
            "label": "Test pixels evaluated",
            "value": f"{summary['total_pixels'] / 1e6:.0f} M" if summary and "total_pixels" in summary else "≈269 M",
            "icon": "grid",
            "note": f"Error prevalence {summary['true_error_rate'] * 100:.2f}%" if summary and "true_error_rate" in summary else "",
        },
    ]
)

tabs = st.tabs(
    [
        "Error detection",
        "Calibration",
        "Review efficiency",
        "Feature ablation",
        "Resolution study",
        "External validation",
        "Report figures",
    ]
)


# ============================================================
# ERROR DETECTION
# ============================================================

with tabs[0]:
    st.subheader("Which method best finds segmentation errors?")
    st.caption(
        "Errors are rare (about 0.3% of pixels), so AUPRC is the most informative metric. "
        "AUROC is close to 0.99 for every method and hides the differences."
    )
    with st.expander("Which evaluation do these numbers come from?", icon=":material/info:"):
        st.markdown(
            "This tab uses the full-test evaluation in `results/final_results/` "
            "(`full_test_*_summary.csv` and the curve files). The controlled histogram-based "
            "evaluation (`evaluate_controlled_auroc_auprc_log.py`, shown in the report figure "
            "*Controlled precision recall curve*) scores the same Deep Ensemble error target but "
            "gives slightly different baseline AUPRC values: MC Dropout 0.288, Enhanced TTA 0.188, "
            "Deep Ensemble 0.310 and CAMUF 0.325 (`results/evaluation/controlled_auroc_auprc_log_sensitivity.csv`). "
            "CAMUF has the highest AUPRC under both."
        )

    left, right = st.columns([1, 1], gap="medium")
    with left, st.container(border=True):
        panel_heading("AUPRC", "Higher is better. Bars start at zero.")
        st.altair_chart(charts.method_bars(metrics, "AUPRC", "AUPRC"), width="stretch")
    with right, st.container(border=True):
        panel_heading("AUROC", "Higher is better. Zoomed axis: all methods are close to 0.99.")
        st.altair_chart(charts.method_dots(metrics, "AUROC", "AUROC"), width="stretch")

    st.dataframe(
        metrics[["Method", "AUROC", "AUPRC"]].style.format({"AUROC": "{:.4f}", "AUPRC": "{:.4f}"}).highlight_max(
            subset=["AUROC", "AUPRC"], props="font-weight:700"
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption("Bold marks the best value in each column.")

    pr = results.pr_curves()
    if pr is not None:
        with st.container(border=True):
            panel_heading("Precision–recall curves", "Hover to compare methods at the same recall.")
            st.altair_chart(
                charts.method_lines(
                    pr, "Recall", "Precision", "Recall", "Precision", x_domain=(0, 1), y_domain=(0, 0.6), y_format=".2f", x_format=".2f"
                ),
                width="stretch",
            )

    roc = results.roc_curves()
    if roc is not None:
        with st.container(border=True):
            panel_heading("ROC curves", "The log scale shows the low false-positive region, where the methods differ.")
            log_fpr = st.toggle("Log-scale false-positive rate", value=True)
            roc_view = roc[roc["FPR"] > 0] if log_fpr else roc
            st.altair_chart(
                charts.method_lines(
                    roc_view,
                    "FPR",
                    "TPR",
                    "False-positive rate",
                    "True-positive rate",
                    x_log=log_fpr,
                    x_domain=(1e-5, 1) if log_fpr else (0, 1),
                    y_domain=(0, 1),
                    x_format=".5f" if log_fpr else ".3f",
                    y_format=".2f",
                    reference_line=not log_fpr,
                ),
                width="stretch",
            )

    sens = results.sensitivity_at_fpr()
    if sens is not None:
        with st.container(border=True):
            panel_heading(
                "Sensitivity at fixed false-positive rates",
                "Share of error pixels detected when the given share of correct pixels is falsely flagged.",
            )
            st.altair_chart(
                charts.method_lines(
                    sens.assign(Method=sens["Method"].astype(str)),
                    "FPR (%)",
                    "Sensitivity (%)",
                    "False-positive rate (%, log scale)",
                    "Sensitivity (%)",
                    x_log=True,
                    x_domain=(0.1, 2),
                    y_domain=(0, 100),
                    x_format=".2f",
                    y_format=".0f",
                    height=300,
                    show_points=True,
                ),
                width="stretch",
            )
        table = sens.pivot_table(index="Method", columns="FPR (%)", values="Sensitivity (%)", observed=True)
        table.columns = [f"FPR {c:g}%" for c in table.columns]
        st.dataframe(
            table.reset_index().style.format({c: "{:.1f}%" for c in table.columns}).highlight_max(
                subset=list(table.columns), props="font-weight:700"
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("Bold marks the most sensitive method at each false-positive rate.")


# ============================================================
# CALIBRATION
# ============================================================

with tabs[1]:
    st.subheader("Are the predicted error probabilities trustworthy?")
    st.caption(
        "Points on the dashed diagonal are perfectly calibrated. Bins with fewer than "
        "1,000 pixels are hidden because their error rates are too noisy to read."
    )
    rel = results.reliability()
    if rel is not None:
        with st.container(border=True):
            panel_heading("Reliability diagram", "Observed error rate in each bin of predicted error probability.")
            st.altair_chart(
                charts.method_lines(
                    rel,
                    "Predicted",
                    "Observed",
                    "Mean predicted error probability",
                    "Observed error rate",
                    x_domain=(0, 0.5),
                    y_domain=(0, 0.5),
                    x_format=".2f",
                    y_format=".2f",
                    reference_line=True,
                ),
                width="stretch",
            )
    ece_col, brier_col = st.columns(2, gap="medium")
    with ece_col, st.container(border=True):
        panel_heading("Expected calibration error", "Lower is better. Bars start at zero.")
        st.altair_chart(charts.method_bars(metrics, "ECE", "ECE", value_format=".4f"), width="stretch")
    with brier_col, st.container(border=True):
        panel_heading("Brier score", "Lower is better. Zoomed axis: the four methods are almost identical.")
        st.altair_chart(charts.method_dots(metrics, "Brier", "Brier score", value_format=".5f", axis_format=".5f"), width="stretch")
    st.dataframe(
        metrics[["Method", "ECE", "Brier"]].style.format({"ECE": "{:.5f}", "Brier": "{:.5f}"}).highlight_min(
            subset=["ECE", "Brier"], props="font-weight:700"
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Lower is better. The calibrated single-method baselines have a lower ECE than CAMUF on the test "
        "cohort, while all four have a similar Brier score."
    )


# ============================================================
# REVIEW EFFICIENCY
# ============================================================

with tabs[2]:
    st.subheader("How much review effort finds how many errors?")
    st.caption(
        "Pixels are ranked by CAMUF error probability and reviewed from the top. "
        "The curve shows the share of all segmentation-error pixels found."
    )
    curve = results.review_curve()
    if curve is not None and ops is not None:
        marks = ops[(ops["Review coverage (%)"] >= 0.2) & (ops["Review coverage (%)"] <= 1.5)].copy()
        marks = marks.rename(columns={"Review coverage (%)": "Reviewed (%)"})
        marks["label"] = marks.apply(lambda r: f"{r['Reviewed (%)']:.2f}% → {r['Errors captured (%)']:.0f}%", axis=1)
        with st.container(border=True):
            panel_heading("Errors captured vs pixels reviewed", "Adult test cohort, CAMUF-MLP.")
            st.altair_chart(
                charts.single_line(
                    curve,
                    "Reviewed (%)",
                    "Errors captured (%)",
                    "Pixels reviewed (%, log scale)",
                    "Errors captured (%)",
                    color=METHOD_COLORS["CAMUF"],
                    x_log=True,
                    x_format=".2f",
                    highlight=marks,
                    x_domain=(0.01, 100),
                ),
                width="stretch",
            )
        with st.container(border=True):
            panel_heading(
                "Errors captured at each review budget",
                "Share of all error pixels found when reviewing the given share of pixels.",
            )
            budget = ops.assign(Budget=ops["Review coverage (%)"].map(lambda v: f"{v:.2g}%"))
            st.altair_chart(
                charts.columns(
                    budget,
                    "Budget",
                    "Errors captured (%)",
                    "Errors captured (%)",
                    "Pixels reviewed",
                    label_suffix="%",
                    color=METHOD_COLORS["CAMUF"],
                ),
                width="stretch",
            )
        st.markdown("**Operating points**")
        st.dataframe(
            ops.style.format(
                {"Review coverage (%)": "{:.2f}%", "Errors captured (%)": "{:.1f}%", "Probability threshold": "{:.4f}"}
            ),
            hide_index=True,
            width="stretch",
        )


# ============================================================
# FEATURE ABLATION
# ============================================================

with tabs[3]:
    st.subheader("What does each feature group add?")
    st.caption(
        "Feature groups are added one at a time, from the three calibrated uncertainty "
        "signals up to the full 13-feature CAMUF model (validation data)."
    )
    abl = results.feature_ablation()
    if abl is not None:
        dots_col, gain_col = st.columns([1.1, 1], gap="medium")
        with dots_col, st.container(border=True):
            panel_heading("Weighted AUPRC by feature set", "Cumulative feature groups; the full 13-feature model is highlighted.")
            st.altair_chart(
                charts.ablation_dots(abl, "Weighted AUPRC", "Weighted AUPRC", "Full CAMUF", METHOD_COLORS["CAMUF"]),
                width="stretch",
            )
        with gain_col, st.container(border=True):
            panel_heading("Change from adding each group", "Blue: AUPRC went up. Orange: it went down.")
            steps = abl.assign(Change=abl["Weighted AUPRC"].diff()).dropna(subset=["Change"])
            st.altair_chart(
                charts.diverging_bars(steps, "Configuration", "Change", "AUPRC change", height=230),
                width="stretch",
            )
        st.dataframe(
            abl.style.format(
                {"AUROC": "{:.4f}", "Weighted AUPRC": "{:.4f}", "Brier score": "{:.5f}", "ECE": "{:.5f}"}
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("The AUPRC axis does not start at zero; the differences between groups are small.")


# ============================================================
# RESOLUTION STUDY
# ============================================================

with tabs[4]:
    st.subheader("128 × 128 versus 240 × 240")
    st.caption(
        "The full pipeline was repeated at native resolution on the same 251 test patients. "
        "The two runs are separate pipelines, so the comparison does not isolate resolution alone."
    )
    res = results.resolution_methods()
    if res is not None:
        settings = res.rename(columns={"Resolution": "Setting"})
        auprc_col, dice_col = st.columns(2, gap="medium")
        with auprc_col, st.container(border=True):
            panel_heading("Error detection: AUPRC", "Light dot 128 × 128, dark dot 240 × 240.")
            st.altair_chart(
                charts.dumbbell(settings, "AUPRC", "AUPRC", "128 × 128", "240 × 240"),
                width="stretch",
            )
        with dice_col, st.container(border=True):
            panel_heading("Segmentation: Dice", "Every model segments better at 240 × 240.")
            st.altair_chart(
                charts.dumbbell(settings, "Dice", "Dice", "128 × 128", "240 × 240"),
                width="stretch",
            )
        wide = res.pivot_table(
            index="Method", columns="Resolution", values=["Dice", "AUROC", "AUPRC"], observed=False, dropna=False
        )
        ordered = [(m, r) for m in ["Dice", "AUROC", "AUPRC"] for r in ["128 × 128", "240 × 240"]]
        wide = wide[ordered].reindex([m for m in METHOD_ORDER if m in wide.index])
        wide.columns = [f"{metric} · {resolution}" for metric, resolution in wide.columns]
        # Format here: st.dataframe shows missing values as "None" otherwise.
        wide = wide.apply(lambda col: col.map(lambda v: f"{v:.3f}" if pd.notna(v) else "–"))
        st.dataframe(wide.reset_index(), hide_index=True, width="stretch")
        st.caption("Dice is not defined for CAMUF, which predicts errors rather than a segmentation.")

    vt = results.resolution_validation_vs_test()
    if vt is not None:
        st.markdown("**CAMUF validation vs held-out test**")
        st.dataframe(vt.style.format(precision=4), hide_index=True, width="stretch")


# ============================================================
# EXTERNAL VALIDATION
# ============================================================

with tabs[5]:
    st.subheader("BraTS-Africa (95 patients, frozen models)")
    st.caption(
        "The adult-trained U-Nets, calibrators, CAMUF model and threshold were applied "
        "without retraining, recalibration or threshold tuning."
    )
    boot = results.africa_bootstrap()
    if boot is not None:
        dots = boot[boot["Method"] != "CAMUF - DE raw"].copy()
        dots["Method"] = dots["Method"].map(method_name)
        with st.container(border=True):
            panel_heading("AUPRC with 95% confidence intervals", "Patient-level bootstrap, 1,000 resamples.")
            st.altair_chart(charts.interval_dots(dots, "AUPRC"), width="stretch")
        diff = boot[boot["Method"] == "CAMUF - DE raw"]
        if not diff.empty:
            d = diff.iloc[0]
            note(
                f"CAMUF − Deep Ensemble AUPRC: {d['AUPRC']:+.3f} "
                f"(95% CI {d['CI low']:+.3f} to {d['CI high']:+.3f}). The interval excludes zero.",
                kind="finding",
                title="Key finding.",
            )
    capture = results.africa_review_capture()
    africa = results.africa_metrics()
    review_col, lift_col = st.columns([1.2, 1], gap="medium")
    if capture is not None:
        with review_col, st.container(border=True):
            panel_heading("Errors captured at each review budget", "BraTS-Africa, all four methods.")
            st.altair_chart(
                charts.method_lines(
                    capture,
                    "Reviewed (%)",
                    "Errors captured (%)",
                    "Pixels reviewed (%, log scale)",
                    "Errors captured (%)",
                    x_log=True,
                    x_domain=(0.1, 10),
                    y_domain=(0, 100),
                    x_format=".2f",
                    y_format=".0f",
                    height=300,
                    show_points=True,
                ),
                width="stretch",
            )
    if africa is not None:
        with lift_col, st.container(border=True):
            panel_heading("AUPRC lift over chance", "AUPRC divided by the error prevalence (0.54%).")
            lift = africa[africa["Method"].isin(["MC raw", "TTA raw", "DE raw", "CAMUF"])].copy()
            lift["Method"] = lift["Method"].map(method_name)
            st.altair_chart(
                charts.method_bars(lift, "AUPRC lift", "AUPRC lift (×)", value_format=".1f", height=300),
                width="stretch",
            )
    if africa is not None:
        st.dataframe(
            text_table(
                africa,
                {"AUROC": "{:.4f}", "AUPRC": "{:.4f}", "AUPRC lift": "{:.1f}×", "Brier": "{:.4f}", "ECE": "{:.4f}"},
            ),
            hide_index=True,
            width="stretch",
        )
        st.caption("Brier score and ECE apply to calibrated probabilities only, so they are not reported for raw uncertainty.")

    st.divider()
    st.subheader("BraTS-PEDs pilot (30 patients, exploratory)")
    seg = results.peds_segmentation_summary()
    peds = results.peds_metrics()
    if seg:
        kpi_cards(
            [
                ("Mean patient Dice", f"{float(seg.get('Patient Dice mean', 'nan')):.2f}", "Frozen adult U-Net"),
                ("Median patient Dice", f"{float(seg.get('Patient Dice median', 'nan')):.2f}", "Adult test cohort: 0.95"),
                ("Slices", f"{int(seg['Slices']):,}" if seg.get("Slices", "").isdigit() else "–", f"{seg.get('Patients', '30')} patients"),
            ]
        )
    dice = results.patient_dice()
    if dice is not None:
        with st.container(border=True):
            panel_heading(
                "Per-patient Dice of the frozen adult U-Net",
                "Each dot is one patient; the box shows the quartiles and the median.",
            )
            st.altair_chart(
                charts.distribution_strip(dice, "Dice", "Cohort", "Patient Dice", list(dice["Cohort"].unique())),
                width="stretch",
            )
    note(
        "The adult U-Net heavily over-segments pediatric tumours, so these uncertainty results "
        "describe a very different error distribution and are reported as exploratory only.",
        kind="caution",
        title="Exploratory.",
    )
    if peds is not None:
        st.dataframe(
            text_table(peds, {"AUROC": "{:.4f}", "AUPRC": "{:.4f}", "Brier": "{:.4f}", "ECE": "{:.4f}"}),
            hide_index=True,
            width="stretch",
        )


# ============================================================
# REPORT FIGURES
# ============================================================

with tabs[6]:
    st.subheader("Final report figures")
    figures = results.report_figures()
    if not figures:
        st.info("No figures found in `results/figures/final_report/`.")
    else:
        def _label(path):
            stem = path.stem.replace("figure_", "Figure ").replace("figure5_", "Figure 5 · ").replace("_", " ")
            return stem[:1].upper() + stem[1:]

        choice = st.selectbox("Figure", figures, format_func=_label)
        _, figure_col, _ = st.columns([1, 6, 1])
        with figure_col:
            st.image(str(choice), width="stretch")
            st.caption(f"Source: `{choice.relative_to(PROJECT_ROOT).as_posix()}`")

footer()
