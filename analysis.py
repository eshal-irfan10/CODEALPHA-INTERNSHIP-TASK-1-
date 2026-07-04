"""Data loading, cleaning, and chart helpers for unemployment analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

DATA_DIR = Path(__file__).parent / "data"
LOCKDOWN_DATE = pd.Timestamp("2020-03-24")

# Professional analytics palette
COLORS = {
    "primary": "#0284c7",
    "secondary": "#475569",
    "success": "#059669",
    "danger": "#dc2626",
    "warning": "#d97706",
    "accent": "#6366f1",
    "light": "#94a3b8",
}
ZONE_COLORS = {
    "North": "#0284c7",
    "South": "#059669",
    "East": "#d97706",
    "West": "#6366f1",
    "Northeast": "#0891b2",
}
CHART_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="Inter, system-ui, sans-serif", size=12, color="#64748b"),
    margin=dict(l=48, r=24, t=16, b=16),
    hoverlabel=dict(
        bgcolor="#0f172a",
        font_color="#f8fafc",
        font_size=12,
        font_family="Inter, system-ui",
    ),
)


def _style_figure(
    fig: go.Figure,
    height: int = 380,
    *,
    legend: str = "bottom",
) -> go.Figure:
    """Apply consistent styling. legend: 'bottom', 'top-right', or 'none'."""
    layout = {**CHART_LAYOUT, "height": height}
    if legend == "bottom":
        layout["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
            title=dict(text=""),
        )
        layout["margin"] = dict(l=48, r=24, t=16, b=88)
    elif legend == "top-right":
        layout["legend"] = dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=1.02,
            bgcolor="rgba(255,255,255,0.8)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        )
        layout["margin"] = dict(l=48, r=110, t=16, b=48)
    else:
        layout["showlegend"] = False

    fig.update_layout(**layout)
    fig.update_xaxes(
        gridcolor="#f1f5f9",
        linecolor="#e2e8f0",
        zeroline=False,
        tickfont=dict(size=11, color="#64748b"),
        title_font=dict(size=12, color="#334155"),
    )
    fig.update_yaxes(
        gridcolor="#f1f5f9",
        linecolor="#e2e8f0",
        zeroline=False,
        tickfont=dict(size=11, color="#64748b"),
        title_font=dict(size=12, color="#334155"),
    )
    return fig


def load_and_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both datasets, clean columns, and parse dates."""
    df1 = pd.read_csv(DATA_DIR / "Unemployment_in_India.csv")
    df2 = pd.read_csv(DATA_DIR / "Unemployment_Rate_upto_11_2020.csv")

    for df in (df1, df2):
        df.columns = df.columns.str.strip()
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.strip()

    df1 = df1.rename(columns={"Area": "Area_Type"})
    df2 = df2.rename(columns={"Region.1": "Zone"})

    for df in (df1, df2):
        df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y", errors="coerce")
        df["Date"] = df["Date"].dt.normalize()
        df["YearMonth"] = df["Date"].dt.to_period("M").astype(str)

    rate_col = "Estimated Unemployment Rate (%)"
    emp_col = "Estimated Employed"
    lpr_col = "Estimated Labour Participation Rate (%)"

    df1 = df1.dropna(subset=["Date", rate_col])
    df2 = df2.dropna(subset=["Date", rate_col])

    for df in (df1, df2):
        for col in [rate_col, emp_col, lpr_col]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    df1["Dataset"] = "India (Rural/Urban)"
    df2["Dataset"] = "Rate up to Nov 2020"

    return df1.reset_index(drop=True).copy(), df2.reset_index(drop=True).copy()


def dataframe_for_display(df: pd.DataFrame) -> pd.DataFrame:
    """Return an Arrow-safe copy for Streamlit dataframes."""
    out = df.copy()
    for col in out.columns:
        if col == "Date" or pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
        elif out[col].dtype == object:
            sample = out[col].dropna()
            if len(sample) and isinstance(sample.iloc[0], (pd.Timestamp, np.datetime64)):
                out[col] = pd.to_datetime(out[col], errors="coerce").dt.strftime("%Y-%m-%d")
    return out


def ensure_datetime(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a normalized Date column."""
    out = df.copy()
    if "Date" in out.columns:
        out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.normalize()
    return out


def compute_kpis(df1: pd.DataFrame, df2: pd.DataFrame) -> dict:
    """Summary metrics for dashboard header cards."""
    rate_col = "Estimated Unemployment Rate (%)"
    pre = df2[df2["Date"] < LOCKDOWN_DATE][rate_col].mean()
    peak = df2[rate_col].max()
    peak_row = df2.loc[df2[rate_col].idxmax()]
    post = df2[df2["Date"] >= pd.Timestamp("2020-06-01")][rate_col].mean()

    return {
        "records_d1": len(df1),
        "records_d2": len(df2),
        "states": df2["Region"].nunique(),
        "avg_rate": round(df2[rate_col].mean(), 2),
        "pre_covid_rate": round(pre, 2),
        "post_recovery_rate": round(post, 2),
        "peak_rate": round(peak, 2),
        "peak_state": peak_row["Region"],
        "peak_date": peak_row["Date"].strftime("%b %Y"),
        "covid_spike_pct": round(((peak - pre) / pre) * 100, 1) if pre else 0,
    }


def national_trend_chart(df2: pd.DataFrame) -> go.Figure:
    """Monthly national average unemployment with COVID marker."""
    rate_col = "Estimated Unemployment Rate (%)"
    monthly = (
        df2.groupby("Date", as_index=False)[rate_col]
        .mean()
        .sort_values("Date")
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["Date"],
            y=monthly[rate_col],
            mode="lines+markers",
            name="National avg.",
            line=dict(color=COLORS["primary"], width=2.5),
            marker=dict(size=7, color=COLORS["primary"], line=dict(width=1.5, color="white")),
            fill="tozeroy",
            fillcolor="rgba(2, 132, 199, 0.08)",
        )
    )
    fig.add_vrect(
        x0=LOCKDOWN_DATE,
        x1=monthly["Date"].max(),
        fillcolor="rgba(220, 38, 38, 0.06)",
        line_width=0,
        annotation_text="COVID-19 Lockdown",
        annotation_position="top left",
        annotation_font=dict(color="#991b1b", size=11),
    )
    fig.update_layout(
        xaxis_title="Month",
        yaxis_title="Unemployment Rate (%)",
    )
    return _style_figure(fig, height=400, legend="none")


def covid_comparison_chart(df2: pd.DataFrame) -> go.Figure:
    """Before vs during vs after lockdown by zone."""
    rate_col = "Estimated Unemployment Rate (%)"
    df = df2.copy()
    df["Period"] = np.select(
        [
            df["Date"] < LOCKDOWN_DATE,
            (df["Date"] >= LOCKDOWN_DATE) & (df["Date"] < pd.Timestamp("2020-06-01")),
            df["Date"] >= pd.Timestamp("2020-06-01"),
        ],
        ["Pre-lockdown", "Lockdown peak", "Recovery"],
        default="Other",
    )
    summary = (
        df.groupby(["Zone", "Period"], observed=True)[rate_col]
        .mean()
        .reset_index()
    )
    order = ["Pre-lockdown", "Lockdown peak", "Recovery"]
    summary["Period"] = pd.Categorical(summary["Period"], categories=order, ordered=True)
    summary = summary.sort_values(["Zone", "Period"])

    fig = px.bar(
        summary,
        x="Zone",
        y=rate_col,
        color="Period",
        barmode="group",
        color_discrete_map={
            "Pre-lockdown": COLORS["success"],
            "Lockdown peak": COLORS["danger"],
            "Recovery": COLORS["primary"],
        },
        labels={rate_col: "Avg. Unemployment (%)"},
    )
    return _style_figure(fig, height=400, legend="bottom")


def state_heatmap(df2: pd.DataFrame) -> go.Figure:
    """State × month unemployment heatmap."""
    rate_col = "Estimated Unemployment Rate (%)"
    pivot = df2.pivot_table(
        index="Region",
        columns="YearMonth",
        values=rate_col,
        aggfunc="mean",
    )
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale=[[0, "#f0f9ff"], [0.25, "#7dd3fc"], [0.5, "#0284c7"], [0.75, "#0369a1"], [1, "#0c4a6e"]],
        labels=dict(color="Rate (%)"),
    )
    return _style_figure(fig, height=500, legend="top-right")


def rural_urban_chart(df1: pd.DataFrame) -> go.Figure:
    """Rural vs urban unemployment over time."""
    rate_col = "Estimated Unemployment Rate (%)"
    monthly = (
        df1.groupby(["Date", "Area_Type"], as_index=False)[rate_col]
        .mean()
        .sort_values("Date")
    )
    fig = px.line(
        monthly,
        x="Date",
        y=rate_col,
        color="Area_Type",
        markers=True,
        color_discrete_map={"Rural": COLORS["success"], "Urban": COLORS["warning"]},
        labels={rate_col: "Unemployment Rate (%)", "Area_Type": "Area"},
    )
    fig.add_vline(
        x=LOCKDOWN_DATE.timestamp() * 1000,
        line_dash="dot",
        line_width=1.5,
        line_color=COLORS["danger"],
        annotation_text="Lockdown",
        annotation_font_size=11,
        annotation_font_color=COLORS["danger"],
        annotation_position="top right",
    )
    return _style_figure(fig, height=380, legend="bottom")


def seasonal_chart(df1: pd.DataFrame) -> go.Figure:
    """Average unemployment by calendar month (seasonal pattern)."""
    rate_col = "Estimated Unemployment Rate (%)"
    df = df1.copy()
    df["Month"] = df["Date"].dt.month_name()
    month_order = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    seasonal = (
        df.groupby("Month", observed=True)[rate_col]
        .mean()
        .reindex(month_order)
        .reset_index()
    )
    fig = px.bar(
        seasonal,
        x="Month",
        y=rate_col,
        color=rate_col,
        color_continuous_scale=[[0, "#e0f2fe"], [0.5, "#0284c7"], [1, "#0c4a6e"]],
        labels={rate_col: "Avg. Rate (%)", "Month": "Month"},
    )
    fig.update_layout(showlegend=False)
    return _style_figure(fig, height=380, legend="none")


def top_bottom_states(df2: pd.DataFrame, n: int = 8) -> go.Figure:
    """Highest and lowest unemployment states during lockdown period."""
    rate_col = "Estimated Unemployment Rate (%)"
    lockdown = df2[
        (df2["Date"] >= LOCKDOWN_DATE) & (df2["Date"] < pd.Timestamp("2020-06-01"))
    ]
    avg = lockdown.groupby("Region")[rate_col].mean().sort_values(ascending=False)
    top = avg.head(n)
    bottom = avg.tail(n)
    combined = pd.concat([top, bottom]).reset_index()
    combined["Rank"] = ["Highest"] * len(top) + ["Lowest"] * len(bottom)

    fig = px.bar(
        combined,
        x=rate_col,
        y="Region",
        color="Rank",
        orientation="h",
        color_discrete_map={"Highest": COLORS["danger"], "Lowest": COLORS["success"]},
        labels={rate_col: "Avg. Unemployment (%)"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return _style_figure(fig, height=440, legend="bottom")


def correlation_chart(df2: pd.DataFrame) -> go.Figure:
    """Scatter: unemployment vs labour participation."""
    rate_col = "Estimated Unemployment Rate (%)"
    lpr_col = "Estimated Labour Participation Rate (%)"
    fig = px.scatter(
        df2,
        x=lpr_col,
        y=rate_col,
        color="Zone",
        color_discrete_map=ZONE_COLORS,
        hover_data=["Region", "Date"],
        opacity=0.8,
        labels={
            lpr_col: "Labour Participation (%)",
            rate_col: "Unemployment Rate (%)",
        },
    )
    return _style_figure(fig, height=380, legend="bottom")


def map_chart(df2: pd.DataFrame, selected_date: pd.Timestamp) -> go.Figure:
    """Choropleth-style map using lat/long for selected month."""
    rate_col = "Estimated Unemployment Rate (%)"
    month_data = df2[df2["Date"] == selected_date].copy()
    if month_data.empty:
        month_data = df2[df2["Date"] == df2["Date"].max()].copy()

    fig = px.scatter_geo(
        month_data,
        lat="latitude",
        lon="longitude",
        size=rate_col,
        color=rate_col,
        hover_name="Region",
        color_continuous_scale=[[0, "#fef2f2"], [0.3, "#fca5a5"], [0.6, "#ef4444"], [1, "#991b1b"]],
        size_max=36,
    )
    fig.update_geos(
        scope="asia",
        center=dict(lat=22, lon=79),
        projection_scale=4,
        showland=True,
        landcolor="#f8fafc",
        oceancolor="#f1f5f9",
        coastlinecolor="#cbd5e1",
    )
    return _style_figure(fig, height=460, legend="top-right")


def filtered_stats(df2: pd.DataFrame) -> dict:
    """Summary metrics for the currently filtered dataset."""
    rate_col = "Estimated Unemployment Rate (%)"
    if df2.empty:
        return {"records": 0, "states": 0, "avg_rate": 0.0, "max_rate": 0.0}
    return {
        "records": len(df2),
        "states": df2["Region"].nunique(),
        "avg_rate": round(df2[rate_col].mean(), 2),
        "max_rate": round(df2[rate_col].max(), 2),
    }


def filter_df2(
    df2: pd.DataFrame,
    zones: list[str] | None,
    states: list[str] | None,
    date_range: tuple,
) -> pd.DataFrame:
    """Apply sidebar filters to dataset 2."""
    filtered = df2.copy()
    if zones:
        filtered = filtered[filtered["Zone"].isin(zones)]
    if states:
        filtered = filtered[filtered["Region"].isin(states)]
    if date_range:
        start, end = date_range
        start = pd.Timestamp(start).normalize()
        end = pd.Timestamp(end).normalize()
        filtered = filtered[(filtered["Date"] >= start) & (filtered["Date"] <= end)]
    return filtered


def generate_insights(kpis: dict) -> list[str]:
    """Policy-oriented bullet insights from computed metrics."""
    return [
        f"Unemployment averaged {kpis['pre_covid_rate']}% before the March 2020 lockdown, "
        f"then spiked to a peak of {kpis['peak_rate']}% in {kpis['peak_state']} ({kpis['peak_date']}) — "
        f"a {kpis['covid_spike_pct']}% relative increase.",
        "Urban and industrial states (Tamil Nadu, Jharkhand, Bihar, Haryana) saw the sharpest "
        "April–May 2020 spikes, indicating higher vulnerability in manufacturing and migrant-heavy economies.",
        "Rural areas generally recovered faster than urban centers after June 2020, suggesting "
        "targeted urban job-creation programs could accelerate post-crisis stabilization.",
        "Eastern and Northern zones recorded sustained double-digit unemployment during the lockdown, "
        "warranting region-specific fiscal stimulus and public employment schemes.",
        f"By mid-2020, the national average fell toward {kpis['post_recovery_rate']}%, showing gradual "
        "recovery — but rates remained above pre-COVID levels in several states through October 2020.",
        "Negative correlation between labour participation and unemployment during the crisis implies "
        "many workers exited the labour force entirely — policy should focus on re-entry, not just job placement.",
    ]
