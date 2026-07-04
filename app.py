"""Streamlit dashboard — Unemployment Analysis (CodeAlpha Task 1)."""

import streamlit as st
import pandas as pd

from analysis import (
    compute_kpis,
    correlation_chart,
    covid_comparison_chart,
    dataframe_for_display,
    ensure_datetime,
    filter_df2,
    filtered_stats,
    generate_insights,
    load_and_clean_data,
    map_chart,
    national_trend_chart,
    rural_urban_chart,
    seasonal_chart,
    state_heatmap,
    top_bottom_states,
)

st.set_page_config(
    page_title="Unemployment Analytics | India",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Design system ────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    :root {
        --bg: #eef2f6;
        --surface: #ffffff;
        --border: #dde3ea;
        --text: #0f172a;
        --muted: #64748b;
        --accent: #2563eb;
        --accent-soft: #dbeafe;
        --navy: #0f172a;
    }

    #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }
    header[data-testid="stHeader"] { background: rgba(238,242,246,0.85); backdrop-filter: blur(8px); }

    .stApp { background: var(--bg); font-family: 'Inter', system-ui, sans-serif; }
    .block-container { padding-top: 1rem; max-width: 1320px; }

    /* Sidebar — dark premium (matches hero) */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #1e293b 45%, #1e3a5f 100%);
        border-right: none;
        box-shadow: 4px 0 24px rgba(15,23,42,0.12);
    }
    [data-testid="stSidebar"] > div:first-child {
        padding-top: 0.5rem;
        padding-bottom: 1.5rem;
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding-top: 0.75rem;
    }

    .sb-hero {
        background: linear-gradient(135deg, rgba(37,99,235,0.25) 0%, rgba(255,255,255,0.05) 100%);
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 16px;
        padding: 20px 18px;
        margin-bottom: 1.25rem;
        position: relative;
        overflow: hidden;
    }
    .sb-hero::before {
        content: '';
        position: absolute;
        top: -30px; right: -30px;
        width: 100px; height: 100px;
        background: radial-gradient(circle, rgba(96,165,250,0.2) 0%, transparent 70%);
        border-radius: 50%;
    }
    .sb-badge {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #93c5fd;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
        padding: 4px 10px;
        border-radius: 20px;
        margin-bottom: 10px;
    }
    .sb-hero h3 {
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        color: #ffffff !important;
        margin: 0 0 4px 0 !important;
        letter-spacing: -0.02em;
    }
    .sb-hero p {
        font-size: 0.78rem;
        color: #94a3b8;
        margin: 0;
    }
    .sb-icon-row {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-bottom: 8px;
    }
    .sb-brand-icon {
        width: 42px; height: 42px;
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        border-radius: 12px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        box-shadow: 0 4px 12px rgba(37,99,235,0.4);
        flex-shrink: 0;
    }

    .sb-section {
        font-size: 0.68rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #64748b;
        margin: 1.1rem 0 0.6rem 0;
        padding-left: 2px;
    }
    .sb-active-chip {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(37,99,235,0.2);
        border: 1px solid rgba(96,165,250,0.35);
        color: #93c5fd;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 6px 12px;
        border-radius: 20px;
        margin-bottom: 10px;
    }
    .sb-active-dot {
        width: 6px; height: 6px;
        background: #60a5fa;
        border-radius: 50%;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.4; }
    }

    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(255,255,255,0.04) !important;
        border-color: rgba(255,255,255,0.1) !important;
        border-radius: 14px !important;
        padding: 8px 12px !important;
        margin-bottom: 12px;
    }

    .sb-stat-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 10px;
        margin: 0.5rem 0 0.75rem 0;
    }
    .sb-stat {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px;
        padding: 12px 14px;
        backdrop-filter: blur(4px);
        position: relative;
        overflow: hidden;
    }
    .sb-stat::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
    }
    .sb-stat:nth-child(1)::before { background: #6366f1; }
    .sb-stat:nth-child(2)::before { background: #2563eb; }
    .sb-stat:nth-child(3)::before { background: #059669; }
    .sb-stat:nth-child(4)::before { background: #dc2626; }
    .sb-stat-label {
        font-size: 0.62rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        font-weight: 500;
    }
    .sb-stat-value {
        font-size: 1.15rem;
        font-weight: 700;
        color: #f1f5f9;
        margin-top: 4px;
    }
    .sb-stat-value.blue { color: #60a5fa; }
    .sb-stat-value.red { color: #f87171; }

    .sb-footer {
        margin-top: 1rem;
        padding: 12px 14px;
        background: rgba(0,0,0,0.2);
        border-radius: 10px;
        border: 1px solid rgba(255,255,255,0.06);
        font-size: 0.72rem;
        color: #64748b;
        line-height: 1.5;
    }

    /* Sidebar widgets */
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown strong {
        color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] .stCaption {
        color: #64748b !important;
        font-size: 0.72rem !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        border-radius: 10px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(255,255,255,0.12);
        background: rgba(255,255,255,0.06);
        color: #e2e8f0;
        transition: all 0.2s ease;
        padding: 0.45rem 0.5rem;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(37,99,235,0.3);
        border-color: #60a5fa;
        color: #ffffff;
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(37,99,235,0.25);
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"],
    [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"] {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%) !important;
        border: none !important;
        color: #ffffff !important;
        box-shadow: 0 4px 14px rgba(37,99,235,0.35);
    }
    [data-testid="stSidebar"] [data-baseweb="select"],
    [data-testid="stSidebar"] [data-baseweb="input"] {
        background: rgba(255,255,255,0.06) !important;
        border-color: rgba(255,255,255,0.12) !important;
        border-radius: 10px !important;
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] [data-baseweb="tag"] {
        background: rgba(37,99,235,0.35) !important;
        color: #e0f2fe !important;
        border: 1px solid rgba(96,165,250,0.3) !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.08);
        margin: 1rem 0;
    }

    /* Hero — dark premium header */
    .hero {
        background: linear-gradient(120deg, #0f172a 0%, #1e3a5f 55%, #1d4ed8 100%);
        border-radius: 20px;
        padding: 36px 40px;
        margin-bottom: 28px;
        box-shadow: 0 20px 40px rgba(15,23,42,0.18);
        position: relative;
        overflow: hidden;
    }
    .hero::after {
        content: '';
        position: absolute;
        top: -40%; right: -10%;
        width: 340px; height: 340px;
        background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255,255,255,0.12);
        color: #93c5fd;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        padding: 5px 12px;
        border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.15);
        margin-bottom: 14px;
    }
    .hero h1 {
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 8px 0;
        letter-spacing: -0.03em;
        position: relative;
    }
    .hero p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
        line-height: 1.6;
        max-width: 680px;
        position: relative;
    }

    /* KPI cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 16px;
        margin-bottom: 32px;
    }
    @media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(3, 1fr); } }
    .kpi {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 20px;
        box-shadow: 0 2px 8px rgba(15,23,42,0.04);
        position: relative;
        overflow: hidden;
    }
    .kpi::before {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: var(--kpi-accent, var(--accent));
    }
    .kpi:nth-child(1) { --kpi-accent: #6366f1; }
    .kpi:nth-child(2) { --kpi-accent: #2563eb; }
    .kpi:nth-child(3) { --kpi-accent: #0891b2; }
    .kpi:nth-child(4) { --kpi-accent: #059669; }
    .kpi:nth-child(5) { --kpi-accent: #dc2626; }
    .kpi:nth-child(6) { --kpi-accent: #7c3aed; }
    .kpi-label {
        display: block;
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--muted);
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 8px;
    }
    .kpi-value {
        display: block;
        font-size: 1.65rem;
        font-weight: 700;
        color: var(--text);
        letter-spacing: -0.02em;
        line-height: 1.2;
    }
    .kpi-sub {
        display: block;
        font-size: 0.78rem;
        color: var(--muted);
        margin-top: 6px;
    }
    .kpi-value.accent { color: var(--accent); }
    .kpi-value.danger { color: #dc2626; }
    .kpi-value.success { color: #059669; }

    /* Tabs — pill style */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 6px;
        margin-bottom: 8px;
        box-shadow: 0 1px 4px rgba(15,23,42,0.04);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border-radius: 10px;
        color: var(--muted);
        font-weight: 500;
        font-size: 0.84rem;
        padding: 10px 18px;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background: var(--navy) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(15,23,42,0.15);
    }

    /* Chart panels */
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 16px !important;
        border-color: var(--border) !important;
        box-shadow: 0 2px 12px rgba(15,23,42,0.05) !important;
        background: var(--surface) !important;
        padding: 4px 8px !important;
        margin-bottom: 8px;
    }
    [data-testid="stPlotlyChart"] {
        border-radius: 8px;
        overflow: hidden;
    }

    /* Section headers — removed duplicate styling */
    .section-title, .section-desc { display: none; }

    /* Alert banner */
    .alert-banner {
        background: #f0f9ff;
        border: 1px solid #bae6fd;
        border-left: 4px solid var(--accent);
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 20px;
        color: #0c4a6e;
        font-size: 0.9rem;
        line-height: 1.5;
    }

    /* Insight cards */
    .insight-card {
        background: var(--surface);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 12px;
        display: flex;
        gap: 14px;
        align-items: flex-start;
        box-shadow: 0 1px 2px rgba(15,23,42,0.03);
    }
    .insight-num {
        flex-shrink: 0;
        width: 28px;
        height: 28px;
        background: var(--accent-soft);
        color: var(--accent);
        border-radius: 8px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.8rem;
        font-weight: 700;
    }
    .insight-text {
        color: #334155;
        font-size: 0.9rem;
        line-height: 1.6;
        margin: 0;
    }

    /* Policy table */
    .policy-table {
        width: 100%;
        border-collapse: collapse;
        font-size: 0.875rem;
        background: var(--surface);
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid var(--border);
    }
    .policy-table th {
        background: #f8fafc;
        color: var(--text);
        font-weight: 600;
        text-align: left;
        padding: 12px 16px;
        border-bottom: 1px solid var(--border);
    }
    .policy-table td {
        padding: 12px 16px;
        border-bottom: 1px solid #f1f5f9;
        color: #475569;
        vertical-align: top;
    }
    .policy-table tr:last-child td { border-bottom: none; }

    h2, h3 { color: var(--text) !important; font-family: 'Inter', sans-serif !important; }

    div[data-testid="stMetric"] { display: none; }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpis(kpis: dict) -> None:
    total = kpis["records_d1"] + kpis["records_d2"]
    st.markdown(
        f"""
        <div class="kpi-grid">
            <div class="kpi">
                <span class="kpi-label">Total Records</span>
                <span class="kpi-value">{total:,}</span>
                <span class="kpi-sub">Combined datasets</span>
            </div>
            <div class="kpi">
                <span class="kpi-label">States Covered</span>
                <span class="kpi-value">{kpis["states"]}</span>
                <span class="kpi-sub">Across all zones</span>
            </div>
            <div class="kpi">
                <span class="kpi-label">Avg. Rate 2020</span>
                <span class="kpi-value accent">{kpis["avg_rate"]}%</span>
                <span class="kpi-sub">National average</span>
            </div>
            <div class="kpi">
                <span class="kpi-label">Pre-COVID</span>
                <span class="kpi-value success">{kpis["pre_covid_rate"]}%</span>
                <span class="kpi-sub">Before Mar 2020</span>
            </div>
            <div class="kpi">
                <span class="kpi-label">Peak Rate</span>
                <span class="kpi-value danger">{kpis["peak_rate"]}%</span>
                <span class="kpi-sub">{kpis["peak_state"]} · {kpis["peak_date"]}</span>
            </div>
            <div class="kpi">
                <span class="kpi-label">Recovery</span>
                <span class="kpi-value">{kpis["post_recovery_rate"]}%</span>
                <span class="kpi-sub">Post Jun 2020 avg.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_panel(title: str, desc: str, fig) -> None:
    """Render a bordered panel with title and chart."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(desc)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


def chart_panel_full(title: str, desc: str, fig) -> None:
    """Full-width chart panel."""
    chart_panel(title, desc, fig)


@st.cache_data
def get_data():
    df1, df2 = load_and_clean_data()
    return ensure_datetime(df1), ensure_datetime(df2)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(dataframe_for_display(df), **kwargs)


df1, df2 = get_data()
df1, df2 = ensure_datetime(df1), ensure_datetime(df2)
kpis = compute_kpis(df1, df2)

min_date = df2["Date"].min().date()
max_date = df2["Date"].max().date()
all_zones = sorted(df2["Zone"].dropna().unique())
all_states = sorted(df2["Region"].unique())


def _clamp_date_range(date_range: tuple) -> tuple:
    """Keep date ranges within dataset bounds for st.date_input."""
    if not isinstance(date_range, tuple) or len(date_range) != 2:
        return (min_date, max_date)
    start, end = date_range
    start = max(start, min_date)
    end = min(end, max_date)
    if start > end:
        return (min_date, max_date)
    return (start, end)


PRESETS = {
    "All Data": (min_date, max_date),
    "Pre-COVID": (min_date, pd.Timestamp("2020-03-23").date()),
    "Lockdown Peak": (pd.Timestamp("2020-03-24").date(), pd.Timestamp("2020-05-31").date()),
    "Recovery": (pd.Timestamp("2020-06-01").date(), max_date),
}
for _name, _dates in PRESETS.items():
    PRESETS[_name] = _clamp_date_range(_dates)

if "sidebar_preset" not in st.session_state:
    st.session_state.sidebar_preset = "All Data"
if "zone_filter" not in st.session_state:
    st.session_state.zone_filter = list(all_zones)
if "state_filter" not in st.session_state:
    st.session_state.state_filter = []
if "date_filter" not in st.session_state:
    st.session_state.date_filter = (min_date, max_date)
else:
    st.session_state.date_filter = _clamp_date_range(st.session_state.date_filter)


def _apply_preset(name: str, dates: tuple) -> None:
    st.session_state.sidebar_preset = name
    st.session_state.date_filter = _clamp_date_range(dates)


def _reset_all_filters() -> None:
    """Reset sidebar filters (runs via on_click before widgets render)."""
    st.session_state.sidebar_preset = "All Data"
    st.session_state.zone_filter = list(all_zones)
    st.session_state.state_filter = []
    st.session_state.date_filter = (min_date, max_date)


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div class="sb-hero">
            <div class="sb-icon-row">
                <div class="sb-brand-icon">📊</div>
                <div>
                    <span class="sb-badge">Control Panel</span>
                    <h3>Unemployment Analytics</h3>
                    <p>India · 2019 – 2020</p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<p class="sb-section">Quick Period</p>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sb-active-chip"><span class="sb-active-dot"></span>{st.session_state.sidebar_preset}</div>',
        unsafe_allow_html=True,
    )
    pcols = st.columns(2)
    for i, (name, dates) in enumerate(PRESETS.items()):
        pcols[i % 2].button(
            name,
            key=f"preset_{name}",
            use_container_width=True,
            on_click=_apply_preset,
            args=(name, dates),
        )

    st.markdown('<p class="sb-section">Filters</p>', unsafe_allow_html=True)

    with st.container(border=True):
        zones = st.multiselect(
            "Zone",
            all_zones,
            key="zone_filter",
        )
        states = st.multiselect(
            "State",
            all_states,
            placeholder="All states",
            key="state_filter",
        )
        date_range = st.date_input(
            "Date range",
            min_value=min_date,
            max_value=max_date,
            key="date_filter",
        )

    st.button(
        "↺  Reset all filters",
        use_container_width=True,
        type="primary",
        on_click=_reset_all_filters,
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        dr = (
            pd.Timestamp(date_range[0]).normalize(),
            pd.Timestamp(date_range[1]).normalize(),
        )
    else:
        dr = (pd.Timestamp(min_date).normalize(), pd.Timestamp(max_date).normalize())

    filtered = filter_df2(
        df2,
        zones if zones else None,
        states if states else None,
        dr,
    )
    stats = filtered_stats(filtered)

    st.markdown('<p class="sb-section">Live Summary</p>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sb-stat-grid">
            <div class="sb-stat">
                <div class="sb-stat-label">Records</div>
                <div class="sb-stat-value">{stats["records"]}</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-label">States</div>
                <div class="sb-stat-value">{stats["states"]}</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-label">Avg Rate</div>
                <div class="sb-stat-value blue">{stats["avg_rate"]}%</div>
            </div>
            <div class="sb-stat">
                <div class="sb-stat-label">Peak</div>
                <div class="sb-stat-value red">{stats["max_rate"]}%</div>
            </div>
        </div>
        <div class="sb-footer">
            📁 2 datasets · 1,007 records<br>
            🗓 Monthly · Rural/Urban/Zone<br>
            CodeAlpha Task 1
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <span class="hero-badge">CodeAlpha · Task 1</span>
        <h1>Indian Unemployment Analytics</h1>
        <p>Exploratory analysis of unemployment trends, COVID-19 impact, regional disparities,
        and seasonal patterns across Indian states — built with Python, Pandas & Plotly.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

render_kpis(kpis)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_overview, tab_covid, tab_regional, tab_seasonal, tab_data, tab_insights = st.tabs([
    "Overview",
    "COVID-19 Impact",
    "Regional",
    "Seasonal",
    "Data Explorer",
    "Insights",
])

with tab_overview:
    chart_panel_full(
        "National Unemployment Trend",
        "Monthly average unemployment rate across filtered states.",
        national_trend_chart(filtered),
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        chart_panel(
            "Rural vs Urban",
            "Area-wise unemployment comparison, May 2019 – Jun 2020.",
            rural_urban_chart(df1),
        )
    with col_b:
        chart_panel(
            "Unemployment vs Participation",
            "Correlation between labour participation and unemployment by zone.",
            correlation_chart(filtered),
        )

with tab_covid:
    st.markdown(
        '<div class="alert-banner">'
        "<strong>March 24, 2020</strong> — Nationwide lockdown began. "
        "Compare unemployment before, during, and after this period."
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        chart_panel(
            "Impact by Zone",
            "Pre-lockdown vs peak vs recovery phase averages.",
            covid_comparison_chart(filtered),
        )
    with col2:
        chart_panel(
            "Most Affected States",
            "Highest and lowest unemployment during Apr–May 2020.",
            top_bottom_states(filtered),
        )

    with st.container(border=True):
        st.markdown("**Geographic Distribution**")
        st.caption("State-level unemployment for a selected month.")
        parsed_dates = sorted(filtered["Date"].dropna().unique())
        if len(parsed_dates) == 0:
            st.info("No data for the current filters. Adjust zone, state, or date range to view the map.")
        else:
            month_labels = [d.strftime("%B %Y") for d in parsed_dates]
            date_by_label = dict(zip(month_labels, parsed_dates))

            slider_key = "map_reporting_month"
            default_label = month_labels[len(month_labels) // 2]
            if (
                slider_key not in st.session_state
                or st.session_state[slider_key] not in month_labels
            ):
                st.session_state[slider_key] = default_label

            selected_label = st.select_slider(
                "Reporting month",
                options=month_labels,
                key=slider_key,
            )
            st.plotly_chart(
                map_chart(filtered, pd.Timestamp(date_by_label[selected_label]).normalize()),
                use_container_width=True,
                config={"displayModeBar": False},
            )

with tab_regional:
    chart_panel_full(
        "State Heatmap",
        "Unemployment intensity by state and month.",
        state_heatmap(filtered),
    )

    with st.container(border=True):
        st.markdown("**State Rankings**")
        st.caption("Mean unemployment rate for the selected filter period.")
        rate_col = "Estimated Unemployment Rate (%)"
        state_avg = (
            filtered.groupby("Region")[rate_col]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
            .rename(columns={rate_col: "Avg. Unemployment (%)"})
        )
        show_df(state_avg, use_container_width=True, hide_index=True)

with tab_seasonal:
    chart_panel_full(
        "Monthly Seasonality",
        "Average unemployment pattern by calendar month.",
        seasonal_chart(df1),
    )

    with st.container(border=True):
        st.markdown("**Monthly Statistics**")
        st.caption("Dataset 1 — Rural/Urban breakdown.")
        monthly_all = (
            df1.assign(Month=df1["Date"].dt.month_name())
            .groupby("Month", observed=True)["Estimated Unemployment Rate (%)"]
            .agg(["mean", "std", "min", "max"])
            .round(2)
            .reset_index()
        )
        show_df(monthly_all, use_container_width=True, hide_index=True)

with tab_data:
    col_d1, col_d2 = st.columns(2, gap="large")
    with col_d1:
        with st.container(border=True):
            st.markdown("**Unemployment in India**")
            st.caption(f"{len(df1)} rows · Rural/Urban · May 2019 – Jun 2020")
            show_df(df1.head(10), use_container_width=True, hide_index=True)
    with col_d2:
        with st.container(border=True):
            st.markdown("**Unemployment Rate (upto Nov 2020)**")
            st.caption(f"{len(df2)} rows · Zone + GPS · Jan – Oct 2020")
            show_df(df2.head(10), use_container_width=True, hide_index=True)

    with st.container(border=True):
        st.markdown("**Preprocessing Pipeline**")
        st.markdown(
            """
            | Step | Action |
            |------|--------|
            | 1 | Strip whitespace from column names and string fields |
            | 2 | Parse dates from `DD-MM-YYYY` format |
            | 3 | Drop rows with missing dates or unemployment values |
            | 4 | Cast numeric columns to float |
            | 5 | Rename duplicate Region column to Zone (Dataset 2) |
            """
        )

    with st.container(border=True):
        st.markdown("**Descriptive Statistics**")
        show_df(df2.describe().round(2), use_container_width=True)

with tab_insights:
    st.markdown("**Key Findings**")
    st.caption("Data-driven observations from the analysis.")
    for i, insight in enumerate(generate_insights(kpis), 1):
        st.markdown(
            f'<div class="insight-card">'
            f'<div class="insight-num">{i}</div>'
            f'<p class="insight-text">{insight}</p>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("**Policy Recommendations**")
    st.markdown(
        """
        <table class="policy-table">
            <thead>
                <tr><th>Focus Area</th><th>Recommendation</th></tr>
            </thead>
            <tbody>
                <tr><td><strong>Urban Employment</strong></td>
                    <td>Urban employment guarantee schemes in manufacturing-heavy metros</td></tr>
                <tr><td><strong>MSME Support</strong></td>
                    <td>Credit guarantees and payroll subsidies for small enterprises</td></tr>
                <tr><td><strong>Migrant Workers</strong></td>
                    <td>Portable social security and interstate job-matching infrastructure</td></tr>
                <tr><td><strong>Labour Re-entry</strong></td>
                    <td>Skills training and incentives for workers who exited the labour force</td></tr>
                <tr><td><strong>Regional Equity</strong></td>
                    <td>Targeted fiscal transfers to East and North zones with persistent high unemployment</td></tr>
            </tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )
