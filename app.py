import datetime
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent import WattTraceAgent
from engine import (
    SCENARIO_PRESETS,
    SIGN_CONVENTION,
    compute_evidence_e01_power_balance,
    compute_evidence_e02_cooling_weather,
    compute_evidence_e04_counterfactual,
    get_custom_window,
    get_dataset_quality_report,
    get_sample_csv_bytes,
    get_scenario_window,
    load_facility_data,
    parse_uploaded_facility_csv,
    scan_top_anomalies,
)

LOGO_PATH = "watttrace_logo.png"
HAS_LOGO = Path(LOGO_PATH).exists()

# ----------------------------------------------------------------------
# PAGE CONFIG & INDUSTRIAL SCADA DESIGN SYSTEM
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="WattTrace | Industrial Energy Forensics",
    page_icon=LOGO_PATH if HAS_LOGO else "⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Subtle dark SCADA grid backdrop */
    .stApp {
        background-color: #060B14;
        background-image:
            radial-gradient(circle at 15% 0%, rgba(14, 165, 233, 0.08) 0%, transparent 42%),
            radial-gradient(circle at 85% 5%, rgba(16, 185, 129, 0.06) 0%, transparent 38%),
            linear-gradient(rgba(30, 41, 59, 0.22) 1px, transparent 1px),
            linear-gradient(90deg, rgba(30, 41, 59, 0.22) 1px, transparent 1px);
        background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    }

    section[data-testid="stSidebar"] {
        background-color: #09101D;
        border-right: 1px solid #1E293B;
    }

    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }

    .gemini-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 4px 10px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 600;
        color: #7DD3FC;
        background: linear-gradient(90deg, rgba(14,165,233,0.14), rgba(16,185,129,0.12));
        border: 1px solid rgba(56, 189, 248, 0.35);
        margin-top: 4px;
        margin-bottom: 6px;
    }

    /* Executive Hero Banner */
    .wt-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 16px;
        background: linear-gradient(135deg, #0B1324 0%, #0E1B33 60%, #091728 100%);
        border: 1px solid #1E293B;
        border-left: 4px solid #0EA5E9;
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 18px;
        box-shadow: 0 10px 28px -12px rgba(2, 6, 23, 0.85);
    }
    .wt-brand {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: 0.05em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.1;
    }
    .wt-sub {
        font-size: 0.88rem;
        color: #94A3B8;
        margin-top: 5px;
    }
    .wt-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        color: #7DD3FC;
        text-align: right;
        line-height: 1.65;
        background: rgba(15, 23, 42, 0.65);
        border: 1px solid #1E293B;
        padding: 10px 14px;
        border-radius: 8px;
    }
    .live-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background-color: #10B981;
        box-shadow: 0 0 8px #10B981;
        margin-right: 6px;
    }

    /* Data Quality Strip */
    .dq-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        align-items: center;
        background: rgba(11, 18, 32, 0.85);
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 8px 14px;
        margin-bottom: 14px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: #CBD5E1;
    }
    .dq-pill {
        background: #0F172A;
        border: 1px solid #334155;
        border-radius: 5px;
        padding: 2px 8px;
        color: #94A3B8;
    }
    .dq-pill strong { color: #F8FAFC; }
    .dq-pill.warn { border-color: #F59E0B; color: #FCD34D; }
    .dq-pill.ok { border-color: #10B981; color: #6EE7B7; }

    /* 5-Stage Pipeline Stepper */
    .pipeline-bar {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 10px;
        margin-bottom: 16px;
    }
    .pipe-step {
        background: linear-gradient(180deg, #0F172A 0%, #0B1220 100%);
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 11px 12px;
        text-align: center;
        transition: all 0.2s ease;
    }
    .pipe-step.active {
        border-color: #0EA5E9;
        background: linear-gradient(180deg, #0D253F 0%, #0A192F 100%);
        box-shadow: 0 0 18px -4px rgba(14, 165, 233, 0.35);
    }
    .pipe-step.done {
        border-color: #10B981;
        background: linear-gradient(180deg, #082920 0%, #061D17 100%);
    }
    .pipe-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.09em;
    }
    .pipe-step.active .pipe-num { color: #38BDF8; }
    .pipe-step.done .pipe-num { color: #34D399; }
    .pipe-title {
        font-size: 0.85rem;
        font-weight: 600;
        color: #E2E8F0;
        margin-top: 3px;
    }

    /* Telemetry KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 14px;
        margin: 14px 0 18px 0;
    }
    .kpi-box {
        background: linear-gradient(180deg, #0F172A 0%, #0B1220 100%);
        border: 1px solid #1E293B;
        border-top: 3px solid #334155;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: 0 6px 18px -10px rgba(0, 0, 0, 0.75);
    }
    .kpi-box.alert { border-top-color: #EF4444; background: linear-gradient(180deg, rgba(239,68,68,0.07) 0%, #0B1220 100%); }
    .kpi-box.ok { border-top-color: #10B981; background: linear-gradient(180deg, rgba(16,185,129,0.07) 0%, #0B1220 100%); }
    .kpi-box.warn { border-top-color: #F59E0B; background: linear-gradient(180deg, rgba(245,158,11,0.07) 0%, #0B1220 100%); }
    .kpi-box.info { border-top-color: #0EA5E9; background: linear-gradient(180deg, rgba(14,165,233,0.07) 0%, #0B1220 100%); }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #94A3B8;
        font-weight: 600;
    }
    .kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.40rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-top: 5px;
    }
    .kpi-note {
        font-size: 0.76rem;
        color: #94A3B8;
        margin-top: 5px;
    }

    /* Certified Forensic Audit Certificate */
    .cert-panel {
        background: linear-gradient(135deg, #0B1324 0%, #0F172A 100%);
        border: 1px solid #1E293B;
        border-left: 5px solid #0EA5E9;
        border-radius: 10px;
        padding: 22px 26px;
        margin-bottom: 16px;
        box-shadow: 0 12px 30px -14px rgba(2, 6, 23, 0.9);
    }
    .cert-panel.fault-sensor { border-left-color: #F59E0B; }
    .cert-panel.fault-pv { border-left-color: #10B981; }
    .cert-panel.fault-excess { border-left-color: #EF4444; }
    .cert-panel.fault-sim { border-left-color: #8B5CF6; }
    .cert-top-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 12px;
    }
    .cert-seal {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        color: #34D399;
        background: rgba(16, 185, 129, 0.1);
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 3px 10px;
        border-radius: 999px;
    }
    .cert-metrics-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 12px 0 14px 0;
    }
    .cert-metric-cell {
        background: rgba(15, 23, 42, 0.75);
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 8px 10px;
    }
    .cert-metric-k {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    .cert-metric-v {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        color: #E2E8F0;
        margin-top: 3px;
    }
    .tag {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 5px;
        margin-right: 8px;
        margin-bottom: 4px;
        letter-spacing: 0.04em;
    }
    .tag-fault { background: #1E293B; color: #38BDF8; border: 1px solid #334155; }
    .tag-model { background: #1E293B; color: #CBD5E1; border: 1px solid #334155; }
    .tag-ev { background: #0F2942; color: #7DD3FC; border: 1px solid #0284C7; }
    .cal-notice {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        color: #94A3B8;
        margin-top: 10px;
        padding-top: 8px;
        border-top: 1px solid #1E293B;
    }

    /* Evidence Ledger Cards */
    .ev-card {
        background-color: #0B1220;
        border: 1px solid #1E293B;
        border-left: 3px solid #38BDF8;
        border-radius: 8px;
        padding: 13px 15px;
        margin-bottom: 10px;
    }
    .ev-head {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 8px;
        letter-spacing: 0.04em;
    }
    .ev-row {
        display: flex;
        justify-content: space-between;
        gap: 10px;
        font-size: 0.81rem;
        padding: 4px 0;
        border-bottom: 1px solid rgba(30, 41, 59, 0.8);
        color: #CBD5E1;
    }
    .ev-row:last-child { border-bottom: none; }
    .ev-k { color: #94A3B8; flex-shrink: 0; }
    .ev-v { font-family: 'JetBrains Mono', monospace; color: #F8FAFC; font-weight: 600; text-align: right; }

    .section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        color: #7DD3FC;
        margin-bottom: 8px;
        margin-top: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _fmt_num(val: Optional[float], suffix: str = "", signed: bool = False, decimals: int = 2) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    fmt = f"{{:{'+' if signed else ''},.{decimals}f}}"
    return f"{fmt.format(float(val))}{suffix}"


def _get_default_api_key() -> str:
    """Supports both Streamlit Cloud st.secrets and local .env."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


@st.cache_data(show_spinner="Loading Honda R&D Europe 1h Telemetry...")
def cached_load_data() -> pd.DataFrame:
    return load_facility_data()


@st.cache_data(show_spinner=False)
def cached_scan_anomalies(df: pd.DataFrame):
    return scan_top_anomalies(df)


def render_data_quality_strip(dq: Dict[str, Any]) -> None:
    if not dq:
        return
    missing = dq.get("missing_intervals_count", 0)
    dups = dq.get("duplicates_removed", 0)
    irreg = dq.get("irregular_interval_count", 0)
    mode = dq.get("load_derivation_mode", "UNKNOWN")
    cool_miss = dq.get("cooling_unmatched_rows", 0)

    mode_cls = "ok" if mode == "TRUE_FACILITY_LOAD_COMPUTED" else "warn"
    gap_cls = "ok" if (missing == 0 and irreg == 0) else "warn"
    mode_label = "TRUE LOAD (Grid - PV - CHP)" if mode == "TRUE_FACILITY_LOAD_COMPUTED" else "NET GRID ONLY (PV/CHP MISSING)"

    st.markdown(
        f"""
        <div class="dq-strip">
            <span style="color:#38BDF8;font-weight:700;">DATA INTEGRITY:</span>
            <span class="dq-pill {mode_cls}">LOAD MODE: <strong>{mode_label}</strong></span>
            <span class="dq-pill {gap_cls}">MISSING INTERVALS: <strong>{missing}</strong> (IRREGULAR GAPS: <strong>{irreg}</strong>)</span>
            <span class="dq-pill">DUPLICATES REMOVED: <strong>{dups}</strong></span>
            <span class="dq-pill">UNMATCHED COOLING ROWS: <strong>{cool_miss}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_bar(has_result: bool, mode: str) -> None:
    s1 = "done"
    s2 = "done" if has_result else "active"
    s3 = "done" if has_result else ""
    s4 = "done" if (has_result and mode == "preset_3") else ("active" if mode == "preset_3" else "")
    s5 = "done" if has_result else ""

    st.markdown(
        f"""
        <div class="pipeline-bar">
            <div class="pipe-step {s1}"><div class="pipe-num">Stage 01</div><div class="pipe-title">Detect Anomaly</div></div>
            <div class="pipe-step {s2}"><div class="pipe-num">Stage 02</div><div class="pipe-title">Investigate [E01-E02]</div></div>
            <div class="pipe-step {s3}"><div class="pipe-num">Stage 03</div><div class="pipe-title">Evaluate Physics [E03]</div></div>
            <div class="pipe-step {s4}"><div class="pipe-num">Stage 04</div><div class="pipe-title">Simulate What-If [E04]</div></div>
            <div class="pipe-step {s5}"><div class="pipe-num">Stage 05</div><div class="pipe-title">Certify &amp; Explain</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_paradox_kpis(df: pd.DataFrame, mode: str, target_ts: str, tariff: float) -> None:
    if mode == "preset_3":
        e4 = compute_evidence_e04_counterfactual(df, reduction_pct=80.0, tariff_usd_per_kwh=tariff)
        cards = [
            (
                "Reference Window [SIMULATED]",
                f"{e4['total_hours_evaluated']} / 168 hrs",
                f"{e4['irregular_gaps_in_window']} irregular gaps | dt={e4['nominal_interval_hours']}h",
                "ok",
            ),
            (
                "Synthetic Excess Injection",
                f"{e4['total_excess_energy_kwh']:,.0f} kWh",
                f"+{e4['injected_excess_rate_kw']:.0f} kW across {e4['excess_active_hours']} daytime hrs",
                "warn",
            ),
            (
                "Avoidable @ 80% Cut",
                f"{e4['avoided_energy_kwh']:,.0f} kWh",
                f"Shaves {e4['peak_demand_shaved_kw']:.1f} kW peak demand",
                "info",
            ),
            (
                "Projected Weekly Savings",
                f"${e4['estimated_usd_saved']:,.2f}",
                f"At industrial tariff ${tariff:.2f}/kWh",
                "ok",
            ),
        ]
    else:
        e1 = compute_evidence_e01_power_balance(df, target_ts)
        e2 = compute_evidence_e02_cooling_weather(df, target_ts)

        cop_val = e2["apparent_cop"]
        cop_str = _fmt_num(cop_val, "", signed=False, decimals=2)
        if cop_val is not None and (cop_val > 15.0 or cop_val < 0.0):
            cop_cls = "alert"
        elif cop_val is not None and (cop_val < 2.5 or cop_val > 6.0):
            cop_cls = "warn"
        else:
            cop_cls = "info"

        grid_delta = e1["grid_1h_delta_kw"]
        grid_cls = "alert" if (grid_delta is not None and abs(grid_delta) > 150) else "info"

        if e1["load_derivation_mode"] == "TRUE_FACILITY_LOAD_COMPUTED":
            load_delta = e1["facility_load_1h_delta_kw"]
            load_label = "True Facility Load Delta"
            load_val = _fmt_num(load_delta, " kW", signed=True)
            load_note = f"Current True Load: {_fmt_num(e1['true_facility_load_kw'], ' kW')}"
            load_cls = "alert" if (load_delta is not None and abs(load_delta) > 100) else "ok"
        else:
            load_label = "True Facility Load"
            load_val = "UNOBSERVABLE"
            load_note = "PV/CHP channels missing — grid only"
            load_cls = "warn"

        temp_str = _fmt_num(e2["ambient_temp_c"], " °C", decimals=1)
        irr_str = _fmt_num(e2["solar_irradiance_wm2"], " W/m²", decimals=0)
        pv_str = _fmt_num(e1["pv_kw"], " kW PV", decimals=1)

        gap_note = (
            f"{_fmt_num(e1['prior_grid_kw'])} -> {_fmt_num(e1['grid_kw'])} kW"
            if not e1["is_irregular_gap"]
            else f"GAP WARNING: dt = {e1['time_gap_hours']}h"
        )

        cards = [
            ("Utility Grid 1h Delta", _fmt_num(grid_delta, " kW", signed=True), gap_note, grid_cls),
            (load_label, load_val, load_note, load_cls),
            (
                "Apparent Chiller COP",
                cop_str,
                f"Thermal {_fmt_num(e2['cool_thermal_kw'], ' kW')} / Elec {_fmt_num(e2['cool_elec_kw'], ' kW')}",
                cop_cls,
            ),
            ("PV & Weather Context", pv_str, f"{temp_str} | {irr_str}", "warn"),
        ]

    html_cards = "".join(
        f'<div class="kpi-box {cls}"><div class="kpi-label">{label}</div><div class="kpi-val">{val}</div><div class="kpi-note">{note}</div></div>'
        for label, val, note, cls in cards
    )
    st.markdown(f'<div class="kpi-grid">{html_cards}</div>', unsafe_allow_html=True)


def build_telemetry_charts(
    window_df: pd.DataFrame, target_ts_str: str, mode: str, load_mode: str
) -> go.Figure:
    target_ts = pd.to_datetime(target_ts_str, utc=True)
    has_true_load = load_mode == "TRUE_FACILITY_LOAD_COMPUTED"

    top_title = (
        "SIMULATED Counterfactual Benchmark — Injected Daytime Load vs. Clean Honda Baseline (kW)"
        if mode == "preset_3"
        else (
            "Electrical Power Balance — Utility Grid vs. True Facility Load & Solar PV (kW)"
            if has_true_load
            else "Electrical Telemetry — Utility Net Grid Import (PV/CHP Channels Missing)"
        )
    )

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(
            top_title,
            "Thermodynamic Cooling Audit — Thermal Output (kW) vs. Compressor Electric (kW) & Apparent COP",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(
        go.Scatter(
            x=window_df["timestamp"],
            y=window_df["grid_kw"],
            name="Utility Grid Import (kW)",
            line=dict(color="#ef4444", width=2.3),
        ),
        row=1,
        col=1,
    )

    if has_true_load:
        load_trace_name = "Simulated Anomalous Load (+120 kW)" if mode == "preset_3" else "True Facility Load (kW)"
        fig.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["load_kw"],
                name=load_trace_name,
                line=dict(color="#38bdf8", width=2.7),
            ),
            row=1,
            col=1,
        )

    if window_df["pv_kw"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["pv_kw"],
                name="Solar PV (kW, negative = gen)",
                line=dict(color="#f59e0b", width=2.0, dash="dot"),
            ),
            row=1,
            col=1,
        )

    if mode == "preset_3" and "baseline_load_kw" in window_df.columns:
        fig.add_trace(
            go.Scatter(
                x=window_df["timestamp"],
                y=window_df["baseline_load_kw"],
                name="Clean Honda Baseline Load (kW)",
                line=dict(color="#10b981", width=2, dash="dash"),
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(
            x=window_df["timestamp"],
            y=window_df["cool_thermal_kw"],
            name="Cooling Thermal Output (kW)",
            line=dict(color="#a78bfa", width=2.3),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=window_df["timestamp"],
            y=window_df["cool_elec_kw"],
            name="Compressor Electric (kW)",
            line=dict(color="#2dd4bf", width=2.0),
        ),
        row=2,
        col=1,
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=window_df["timestamp"],
            y=window_df["apparent_cop"],
            name="Apparent COP",
            line=dict(color="#fb7185", width=2.0, dash="dashdot"),
        ),
        row=2,
        col=1,
        secondary_y=True,
    )

    if mode != "preset_3":
        x_ms = target_ts.timestamp() * 1000
        fig.add_vline(
            x=x_ms,
            line_width=1.8,
            line_dash="dash",
            line_color="#facc15",
            annotation_text="Event Timestamp",
            annotation_position="top right",
            annotation_font=dict(color="#facc15", size=11),
        )

    fig.update_layout(
        height=550,
        template="plotly_dark",
        paper_bgcolor="#0B1324",
        plot_bgcolor="#0F172A",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.06,
            xanchor="left",
            x=0,
            bgcolor="rgba(15, 23, 42, 0.7)",
            bordercolor="#1E293B",
            borderwidth=1,
        ),
        margin=dict(l=45, r=45, t=92, b=30),
    )
    fig.update_yaxes(title_text="Power (kW)", gridcolor="#1E293B", row=1, col=1)
    fig.update_yaxes(title_text="Cooling (kW)", gridcolor="#1E293B", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Apparent COP", showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_xaxes(gridcolor="#1
