"""Altair chart builders with one consistent style.

Marks follow the dashboard rules: 2px lines, thin rounded bars, recessive
axes and grid, method colours fixed by entity, hover tooltips everywhere.
"""

from __future__ import annotations

import math
from typing import Sequence

import altair as alt
import pandas as pd

from utils.theme import (
    BORDER,
    METHOD_COLORS,
    METHOD_ORDER,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
)


def _method_scale(methods: Sequence[str] = METHOD_ORDER) -> alt.Scale:
    return alt.Scale(domain=list(methods), range=[METHOD_COLORS[m] for m in methods])


def _style(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height, width="container", background="transparent")
        .configure_view(stroke=None)
        .configure_axis(
            domainColor=BORDER,
            gridColor="#eef0f3",
            tickColor=BORDER,
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFontSize=11,
            titleFontSize=12,
            titleFontWeight="normal",
        )
        .configure_legend(
            orient="top",
            columns=2,
            columnPadding=18,
            labelColor=TEXT_SECONDARY,
            titleColor=TEXT_SECONDARY,
            labelFontSize=12,
            symbolType="stroke",
            symbolStrokeWidth=3,
            title=None,
        )
        .configure_title(color=TEXT_PRIMARY, fontSize=13, anchor="start")
    )


def method_lines(
    df: pd.DataFrame,
    x: str,
    y: str,
    x_title: str,
    y_title: str,
    x_log: bool = False,
    x_domain: tuple | None = None,
    y_domain: tuple | None = None,
    x_format: str = ".3f",
    y_format: str = ".3f",
    height: int = 360,
    methods: Sequence[str] = METHOD_ORDER,
    reference_line: bool = False,
    show_points: bool = False,
) -> alt.Chart:
    """One line per method with a hover rule and tooltip.

    show_points draws every data point, for lines with only a few points.
    """
    x_scale = alt.Scale(
        type="log" if x_log else "linear",
        domain=list(x_domain) if x_domain else alt.Undefined,
        nice=not x_domain,
    )
    y_scale = alt.Scale(domain=list(y_domain) if y_domain else alt.Undefined, clamp=True)
    color = alt.Color("Method:N", scale=_method_scale(methods), sort=list(methods))

    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=x_scale, axis=alt.Axis(format=x_format if not x_log else "~g", tickCount=10)),
        y=alt.Y(f"{y}:Q", title=y_title, scale=y_scale, axis=alt.Axis(format=y_format)),
        color=color,
    )
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False, clear="pointerout")

    lines = base.mark_line(strokeWidth=2, clip=True)
    points = base.mark_point(size=60, filled=True, clip=True).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[
            alt.Tooltip("Method:N"),
            alt.Tooltip(f"{x}:Q", title=x_title, format=x_format),
            alt.Tooltip(f"{y}:Q", title=y_title, format=y_format),
        ],
    ).add_params(hover)
    rule = (
        alt.Chart(df)
        .mark_rule(color="#9ca3af", strokeWidth=1)
        .encode(x=f"{x}:Q")
        .transform_filter(hover)
    )

    layers = [lines, points, rule]
    if show_points:
        layers.insert(1, base.mark_point(size=45, filled=True, opacity=1, clip=True))
    if reference_line:
        lo, hi = (x_domain or (0, 1))
        diagonal = pd.DataFrame({x: [lo, hi], y: [lo, hi]})
        layers.insert(
            0,
            alt.Chart(diagonal).mark_line(color="#9ca3af", strokeDash=[4, 4], strokeWidth=1).encode(
                x=f"{x}:Q", y=f"{y}:Q"
            ),
        )
    return _style(alt.layer(*layers), height)


def single_line(
    df: pd.DataFrame,
    x: str,
    y: str,
    x_title: str,
    y_title: str,
    color: str,
    x_log: bool = False,
    x_format: str = ".2f",
    y_format: str = ".1f",
    height: int = 340,
    highlight: pd.DataFrame | None = None,
    x_domain: tuple | None = None,
    area: bool = False,
) -> alt.Chart:
    """Single-series line (no legend) with optional labelled points and gradient fill."""
    x_scale = alt.Scale(
        type="log" if x_log else "linear",
        domain=list(x_domain) if x_domain else alt.Undefined,
        nice=not x_domain,
    )
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:Q", title=x_title, scale=x_scale, axis=alt.Axis(format="~g" if x_log else x_format)),
        y=alt.Y(f"{y}:Q", title=y_title, axis=alt.Axis(format=y_format)),
    )
    hover = alt.selection_point(fields=[x], nearest=True, on="pointerover", empty=False, clear="pointerout")
    line = base.mark_line(color=color, strokeWidth=2, clip=True)
    points = base.mark_point(size=60, filled=True, color=color).encode(
        opacity=alt.condition(hover, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip(f"{x}:Q", title=x_title, format=x_format), alt.Tooltip(f"{y}:Q", title=y_title, format=y_format)],
    ).add_params(hover)
    layers = [line, points]
    if area:
        fill = alt.Gradient(
            gradient="linear",
            stops=[alt.GradientStop(color="#ffffff", offset=0), alt.GradientStop(color=color, offset=1)],
            x1=1, x2=1, y1=1, y2=0,
        )
        layers.insert(0, base.mark_area(color=fill, opacity=0.22, clip=True))
    if highlight is not None and not highlight.empty:
        marks = alt.Chart(highlight).encode(x=f"{x}:Q", y=f"{y}:Q")
        layers.append(marks.mark_point(size=80, filled=True, color=color, stroke="#ffffff", strokeWidth=2))
        layers.append(
            marks.mark_text(align="left", dx=9, dy=12, fontSize=11, color=TEXT_PRIMARY).encode(text="label:N")
        )
    return _style(alt.layer(*layers), height)


def method_bars(
    df: pd.DataFrame,
    value: str,
    title: str,
    value_format: str = ".3f",
    height: int = 190,
    methods: Sequence[str] = METHOD_ORDER,
) -> alt.Chart:
    """Horizontal zero-based bars, one per method, with direct value labels."""
    present = [m for m in methods if m in set(df["Method"])]
    # Leave headroom on the right for the direct value labels.
    scale = alt.Scale(domain=[0, float(df[value].max()) * 1.18], zero=True, nice=False)
    base = alt.Chart(df).encode(
        y=alt.Y("Method:N", sort=present, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=title, scale=scale, stack=None, axis=alt.Axis(format=value_format)),
        tooltip=[alt.Tooltip("Method:N"), alt.Tooltip(f"{value}:Q", title=title, format=value_format)],
    )
    bars = base.mark_bar(cornerRadiusEnd=4, size=18, clip=True).encode(
        color=alt.Color("Method:N", scale=_method_scale(present), legend=None)
    )
    labels = base.mark_text(align="left", dx=6, fontSize=11, color=TEXT_SECONDARY).encode(
        text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _style(alt.layer(bars, labels), height)


def interval_dots(
    df: pd.DataFrame,
    title: str,
    height: int = 200,
    methods: Sequence[str] = METHOD_ORDER,
) -> alt.Chart:
    """Point estimate with a 95 % interval per method (columns AUPRC, CI low, CI high)."""
    present = [m for m in methods if m in set(df["Method"])]
    base = alt.Chart(df).encode(
        y=alt.Y("Method:N", sort=present, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False)),
        color=alt.Color("Method:N", scale=_method_scale(present), legend=None),
        tooltip=[
            alt.Tooltip("Method:N"),
            alt.Tooltip("AUPRC:Q", format=".3f"),
            alt.Tooltip("CI low:Q", title="95% CI low", format=".3f"),
            alt.Tooltip("CI high:Q", title="95% CI high", format=".3f"),
        ],
    )
    # Headroom on the right for the value labels.
    domain = [float(df["CI low"].min()) - 0.01, float(df["CI high"].max()) + 0.03]
    rules = base.mark_rule(strokeWidth=2).encode(
        x=alt.X(
            "CI low:Q",
            title=title,
            scale=alt.Scale(domain=domain, zero=False, nice=False),
            axis=alt.Axis(format=".2f", tickMinStep=0.01),
        ),
        x2="CI high:Q",
    )
    dots = base.mark_point(size=110, filled=True, stroke="#ffffff", strokeWidth=2, opacity=1).encode(x="AUPRC:Q")
    labels = base.mark_text(align="left", dx=8, fontSize=11).encode(
        x="CI high:Q", text=alt.Text("AUPRC:Q", format=".3f"), color=alt.value(TEXT_SECONDARY)
    )
    return _style(alt.layer(rules, dots, labels), height)


def ablation_dots(df: pd.DataFrame, value: str, title: str, highlight: str, color: str, height: int = 260) -> alt.Chart:
    """Dot plot for cumulative feature groups (values are close, so no bars)."""
    order = list(df["Configuration"])
    lo, hi = float(df[value].min()), float(df[value].max())
    span = max(hi - lo, 1e-6)
    base = alt.Chart(df).encode(
        y=alt.Y("Configuration:N", sort=order, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False, labelLimit=220)),
        x=alt.X(
            f"{value}:Q",
            title=title,
            scale=alt.Scale(domain=[lo - 0.15 * span, hi + 0.35 * span], zero=False, nice=False),
            axis=alt.Axis(format=".3f", tickCount=6, labelFlush=True),
        ),
        tooltip=[alt.Tooltip("Configuration:N"), alt.Tooltip("Feature count:Q"), alt.Tooltip(f"{value}:Q", format=".4f")],
    )
    stems = base.mark_rule(color="#d1d5db", strokeWidth=1).encode(x2=alt.value(0))
    dots = base.mark_point(size=110, filled=True, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.condition(alt.datum.Configuration == highlight, alt.value(color), alt.value("#8b95a5"))
    )
    labels = base.mark_text(align="left", dx=10, fontSize=11, color=TEXT_SECONDARY).encode(
        text=alt.Text(f"{value}:Q", format=".3f")
    )
    return _style(alt.layer(stems, dots, labels), height)


def cohort_slopes(
    df: pd.DataFrame,
    value: str,
    title: str,
    cohorts: Sequence[str],
    height: int = 300,
    methods: Sequence[str] = METHOD_ORDER,
) -> alt.Chart:
    """One line per method across cohorts (columns Method, Cohort, value).

    The first cohort, where the methods are furthest apart, carries direct
    labels as well as the legend, so identity does not rely on colour.
    """
    present = [m for m in methods if m in set(df["Method"])]
    base = alt.Chart(df).encode(
        x=alt.X(
            "Cohort:N",
            sort=list(cohorts),
            title=None,
            scale=alt.Scale(paddingOuter=0.8),
            axis=alt.Axis(labelAngle=0, labelColor=TEXT_PRIMARY, labelFontSize=12, ticks=False, domain=False),
        ),
        y=alt.Y(f"{value}:Q", title=title, scale=alt.Scale(zero=False, padding=12), axis=alt.Axis(format=".2f")),
        color=alt.Color("Method:N", scale=_method_scale(present), sort=present),
        tooltip=[alt.Tooltip("Method:N"), alt.Tooltip("Cohort:N"), alt.Tooltip(f"{value}:Q", title=title, format=".3f")],
    )
    lines = base.mark_line(strokeWidth=2)
    dots = base.mark_point(size=70, filled=True, opacity=1, stroke="#ffffff", strokeWidth=1.5)
    first = df[df["Cohort"] == cohorts[0]]
    labels = (
        alt.Chart(first)
        .mark_text(align="right", dx=-10, fontSize=11)
        .encode(
            x=alt.X("Cohort:N", sort=list(cohorts)),
            y=f"{value}:Q",
            text="Method:N",
            color=alt.value(TEXT_SECONDARY),
        )
    )
    return _style(alt.layer(lines, dots, labels), height)


def method_dots(
    df: pd.DataFrame,
    value: str,
    title: str,
    value_format: str = ".4f",
    height: int = 190,
    methods: Sequence[str] = METHOD_ORDER,
    axis_format: str = ".3f",
) -> alt.Chart:
    """One dot per method on a zoomed axis, for values that differ only slightly."""
    present = [m for m in methods if m in set(df["Method"])]
    lo, hi = float(df[value].min()), float(df[value].max())
    span = max(hi - lo, 1e-6)
    domain = [lo - 0.15 * span, hi + 0.45 * span]
    base = alt.Chart(df).encode(
        y=alt.Y("Method:N", sort=present, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=domain, zero=False, nice=False), axis=alt.Axis(format=axis_format, tickCount=5, labelFlush=True)),
        tooltip=[alt.Tooltip("Method:N"), alt.Tooltip(f"{value}:Q", title=title, format=value_format)],
    )
    stems = base.mark_rule(color="#d6deea", strokeWidth=1).encode(x2=alt.value(0))
    dots = base.mark_point(size=120, filled=True, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color("Method:N", scale=_method_scale(present), legend=None)
    )
    labels = base.mark_text(align="left", dx=10, fontSize=11, color=TEXT_SECONDARY).encode(
        text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _style(alt.layer(stems, dots, labels), height)


# ============================================================
# NON-METHOD CHARTS (interface teals, not the method palette)
# ============================================================

TEAL_STEPS = ["#0b3b3c", "#0e7c7b", "#3fb3ac", "#a7ddd8"]
POSITIVE = "#0e7c7b"
NEGATIVE = "#c2410c"


def donut(
    df: pd.DataFrame,
    category: str,
    value: str,
    order: Sequence[str],
    height: int = 260,
    colors: Sequence[str] = TEAL_STEPS,
) -> alt.Chart:
    """Donut with a legend that shows each part's value."""
    data = df.copy()
    data["share"] = data[value] / data[value].sum()
    data["legend"] = data.apply(lambda r: f"{r[category]}  ·  {r[value]:,} ({r['share']:.0%})", axis=1)
    legend_order = [data.loc[data[category] == c, "legend"].iloc[0] for c in order]
    base = alt.Chart(data).encode(
        theta=alt.Theta(f"{value}:Q", stack=True),
        order=alt.Order("rank:Q"),
        color=alt.Color(
            "legend:N",
            sort=legend_order,
            scale=alt.Scale(domain=legend_order, range=list(colors)[: len(order)]),
            legend=alt.Legend(orient="bottom", columns=2, offset=22, symbolType="circle", labelLimit=320),
        ),
        tooltip=[
            alt.Tooltip(f"{category}:N"),
            alt.Tooltip(f"{value}:Q", format=","),
            alt.Tooltip("share:Q", title="Share", format=".0%"),
        ],
    ).transform_calculate(rank=f"indexof({list(order)}, datum['{category}'])")
    arcs = base.mark_arc(innerRadius=56, outerRadius=95, stroke="#ffffff", strokeWidth=2)
    return _style(arcs, height).configure_legend(
        orient="bottom", columns=2, columnPadding=20, offset=22, labelColor=TEXT_PRIMARY, labelFontSize=12,
        symbolSize=140, title=None,
    )


def value_bars(
    df: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    value_format: str = ",.0f",
    color: str = POSITIVE,
    height: int = 200,
    highlight: str | None = None,
    highlight_color: str | None = None,
    label_suffix: str = "",
) -> alt.Chart:
    """Horizontal zero-based bars in one colour, with direct labels."""
    order = list(df[category])
    scale = alt.Scale(domain=[0, float(df[value].max()) * 1.22], zero=True, nice=False)
    base = alt.Chart(df).encode(
        y=alt.Y(f"{category}:N", sort=order, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False, labelLimit=220)),
        x=alt.X(f"{value}:Q", title=title, scale=scale, stack=None, axis=alt.Axis(format=value_format, tickCount=5)),
        tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", title=title, format=value_format)],
    )
    if highlight is not None:
        fill = alt.condition(alt.datum[category] == highlight, alt.value(highlight_color or color), alt.value("#a7ddd8"))
    else:
        fill = alt.value(color)
    bars = base.mark_bar(cornerRadiusEnd=4, size=20).encode(color=fill)
    labels = base.transform_calculate(
        label=f"format(datum['{value}'], '{value_format}') + '{label_suffix}'"
    ).mark_text(align="left", dx=6, fontSize=11, color=TEXT_SECONDARY).encode(text="label:N")
    return _style(alt.layer(bars, labels), height)


def columns(
    df: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    category_title: str,
    value_format: str = ".0f",
    label_suffix: str = "",
    color: str = POSITIVE,
    height: int = 260,
) -> alt.Chart:
    """Vertical zero-based columns in one colour, labelled on top."""
    order = list(df[category])
    base = alt.Chart(df).encode(
        x=alt.X(f"{category}:N", sort=order, title=category_title, axis=alt.Axis(labelAngle=0, labelColor=TEXT_PRIMARY)),
        y=alt.Y(f"{value}:Q", title=title, scale=alt.Scale(domain=[0, float(df[value].max()) * 1.15], nice=False), axis=alt.Axis(format=value_format)),
        tooltip=[alt.Tooltip(f"{category}:N", title=category_title), alt.Tooltip(f"{value}:Q", title=title, format=".1f")],
    )
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34, color=color)
    labels = base.transform_calculate(
        label=f"format(datum['{value}'], '{value_format}') + '{label_suffix}'"
    ).mark_text(dy=-8, fontSize=11, color=TEXT_SECONDARY).encode(text="label:N")
    return _style(alt.layer(bars, labels), height)


def diverging_bars(
    df: pd.DataFrame,
    category: str,
    value: str,
    title: str,
    value_format: str = "+.4f",
    height: int = 230,
) -> alt.Chart:
    """Bars left or right of zero: blue for a gain, orange for a loss."""
    order = list(df[category])
    span = float(df[value].abs().max()) * 1.45
    # Evenly spaced ticks that stay clear of the chart edges.
    raw_step = span / 3
    magnitude = 10 ** math.floor(math.log10(raw_step))
    step = max(round(raw_step / magnitude), 1) * magnitude
    ticks = [k * step for k in range(-3, 4) if abs(k * step) <= span * 0.9]
    base = alt.Chart(df).encode(
        y=alt.Y(f"{category}:N", sort=order, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False, labelLimit=220)),
        x=alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[-span, span], nice=False), axis=alt.Axis(format="+.3f", values=ticks)),
        tooltip=[alt.Tooltip(f"{category}:N"), alt.Tooltip(f"{value}:Q", title=title, format=value_format)],
    )
    bars = base.mark_bar(size=18, cornerRadius=3).encode(
        color=alt.condition(f"datum['{value}'] >= 0", alt.value(POSITIVE), alt.value(NEGATIVE))
    )
    zero = alt.Chart(pd.DataFrame({"z": [0]})).mark_rule(color="#9ca3af", strokeWidth=1).encode(x="z:Q")
    pos = base.transform_filter(f"datum['{value}'] >= 0").mark_text(align="left", dx=6, fontSize=11, color=TEXT_SECONDARY).encode(
        text=alt.Text(f"{value}:Q", format=value_format)
    )
    neg = base.transform_filter(f"datum['{value}'] < 0").mark_text(align="right", dx=-6, fontSize=11, color=TEXT_SECONDARY).encode(
        text=alt.Text(f"{value}:Q", format=value_format)
    )
    return _style(alt.layer(zero, bars, pos, neg), height)


def dumbbell(
    df: pd.DataFrame,
    value: str,
    title: str,
    start: str,
    end: str,
    value_format: str = ".3f",
    height: int = 200,
    methods: Sequence[str] = METHOD_ORDER,
) -> alt.Chart:
    """Each method's value at two settings (columns Method, Setting, value)."""
    data = df.dropna(subset=[value])
    present = [m for m in methods if m in set(data["Method"])]
    setting_scale = alt.Scale(domain=[start, end], range=["#a7ddd8", "#0b3b3c"])
    lo, hi = float(data[value].min()), float(data[value].max())
    pad = max(hi - lo, 1e-6) * 0.25
    x = alt.X(f"{value}:Q", title=title, scale=alt.Scale(domain=[lo - pad, hi + pad], zero=False, nice=False), axis=alt.Axis(format=value_format, tickCount=6))
    y = alt.Y("Method:N", sort=present, title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False))
    link = alt.Chart(data).mark_line(color="#c9d6e8", strokeWidth=4).encode(x=x, y=y, detail="Method:N")
    dots = alt.Chart(data).mark_point(size=130, filled=True, opacity=1, stroke="#ffffff", strokeWidth=1.5).encode(
        x=x,
        y=y,
        color=alt.Color("Setting:N", scale=setting_scale, sort=[start, end], legend=alt.Legend(symbolType="circle", symbolStrokeWidth=0)),
        tooltip=[alt.Tooltip("Method:N"), alt.Tooltip("Setting:N"), alt.Tooltip(f"{value}:Q", title=title, format=value_format)],
    )
    return _style(alt.layer(link, dots), height)


def distribution_strip(
    df: pd.DataFrame,
    value: str,
    group: str,
    title: str,
    order: Sequence[str],
    colors: Sequence[str] = (POSITIVE, NEGATIVE),
    height: int = 220,
) -> alt.Chart:
    """Every patient as a dot (jittered), plus a box for the quartiles and median."""
    color = alt.Color(f"{group}:N", scale=alt.Scale(domain=list(order), range=list(colors)), legend=None)
    y = alt.Y(f"{group}:N", sort=list(order), title=None, axis=alt.Axis(labelColor=TEXT_PRIMARY, ticks=False, domain=False, labelLimit=240))
    x = alt.X(
        f"{value}:Q",
        title=title,
        scale=alt.Scale(domain=[0, 1]),
        axis=alt.Axis(format=".1f", values=[i / 10 for i in range(11)]),
    )
    box = alt.Chart(df).mark_boxplot(
        size=30,
        extent="min-max",
        box={"opacity": 0.28, "stroke": "#0f1f36", "strokeWidth": 1},
        median={"color": "#0f1f36", "strokeWidth": 2.5},
        ticks=False,
        rule={"color": "#9ca3af"},
    ).encode(x=x, y=y, color=color)
    dots = (
        alt.Chart(df)
        .transform_calculate(jitter="(random() - 0.5) * 22")
        .mark_circle(size=26, opacity=0.65)
        .encode(
            x=x,
            y=y,
            yOffset=alt.YOffset("jitter:Q", scale=alt.Scale(domain=[-30, 30])),
            color=color,
            tooltip=[alt.Tooltip(f"{group}:N"), alt.Tooltip("patient:N"), alt.Tooltip(f"{value}:Q", format=".3f")],
        )
    )
    return _style(alt.layer(dots, box), height)
