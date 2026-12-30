import datetime
import html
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

    /* Structured Forensic Audit Summary Panel */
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
            <div class="pipe-step {s5}"><div class="pipe-num">Stage 05</div><div class="pipe-title">Summarize &amp; Explain</div></div>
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
        thermo_verdict = e2.get("thermodynamic_verdict", "")
        if thermo_verdict == "ZERO_THERMAL_WITH_ACTIVE_ELECTRIC_UNRESOLVED":
            cop_str = "0.00 (Unresolved)"
            cop_note = (
                f"0.00 kW thermal / {_fmt_num(e2['cool_elec_kw'], ' kW')} elec "
                "(observability limit)"
            )
            cop_cls = "warn"
        else:
            cop_str = _fmt_num(cop_val, "", signed=False, decimals=2)
            cop_note = f"Thermal {_fmt_num(e2['cool_thermal_kw'], ' kW')} / Elec {_fmt_num(e2['cool_elec_kw'], ' kW')}"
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
            ("Apparent Chiller COP", cop_str, cop_note, cop_cls),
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
    fig.update_xaxes(gridcolor="#1E293B")
    return fig


def render_certificate_panel(cert: Dict[str, Any], model_used: str) -> None:
    fault = cert.get("fault_type", "AUDIT")
    if fault == "PV_GENERATION_DROP":
        panel_cls = "fault-pv"
    elif fault == "SIMULATED_EXCESS_LOAD_BENCHMARK":
        panel_cls = "fault-sim"
    elif fault in ("THERMODYNAMIC_MEASUREMENT_INCONSISTENCY", "INCONCLUSIVE_SUBMETERING_NEEDED"):
        panel_cls = "fault-sensor"
    else:
        panel_cls = "fault-excess"

    ev_tags = "".join(f'<span class="tag tag-ev">[{eid}]</span>' for eid in cert.get("cited_evidence_ids", []))
    hyp_items = "".join(
        f"<li style='margin-bottom:4px;'>{h}</li>" for h in cert.get("differential_hypotheses", [])
    )
    hyp_block = (
        f"<div style='font-size:0.88rem;line-height:1.55;color:#CBD5E1;margin-bottom:10px;'>"
        f"<strong style='color:#FDE68A;'>Differential Hypotheses &amp; Limits Considered:</strong>"
        f"<ul style='margin:6px 0 0 18px;padding:0;'>{hyp_items}</ul></div>"
        if hyp_items
        else ""
    )

    seal_text = (
        "SIMULATED CONTROLLED BENCHMARK"
        if fault == "SIMULATED_EXCESS_LOAD_BENCHMARK"
        else "EVIDENCE-TRACEABLE SUMMARY (NON-CERTIFIED)"
    )

    st.markdown(
        f"""
        <div class="cert-panel {panel_cls}">
            <div class="cert-top-row">
                <div>
                    <span class="tag tag-fault">{fault}</span>
                    <span class="tag tag-model">ENGINE: {model_used}</span>
                </div>
                <span class="cert-seal">{seal_text}</span>
            </div>
            <div style="font-size: 1.24rem; font-weight: 700; color: #F8FAFC; margin-bottom: 8px;">
                {cert.get("diagnosis_title", "Forensic Audit Finding")}
            </div>
            <div class="cert-metrics-grid">
                <div class="cert-metric-cell">
                    <div class="cert-metric-k">Evidence Strength</div>
                    <div class="cert-metric-v">{cert.get("evidence_strength", "N/A")}</div>
                </div>
                <div class="cert-metric-cell">
                    <div class="cert-metric-k">Data Quality</div>
                    <div class="cert-metric-v">{cert.get("data_quality", "N/A")}</div>
                </div>
                <div class="cert-metric-cell">
                    <div class="cert-metric-k">Observability</div>
                    <div class="cert-metric-v">{cert.get("observability", "N/A")}</div>
                </div>
                <div class="cert-metric-cell">
                    <div class="cert-metric-k">Diagnostic Score (Uncalibrated)</div>
                    <div class="cert-metric-v">{cert.get("diagnostic_score_uncalibrated", 0)} / 100</div>
                </div>
            </div>
            <div style="font-size: 0.92rem; line-height: 1.62; color: #CBD5E1; margin-bottom: 10px;">
                <strong style="color:#F8FAFC;">Physical Reasoning:</strong> {cert.get("physical_reasoning", "")}
            </div>
            {hyp_block}
            <div style="font-size: 0.92rem; line-height: 1.55; color: #7DD3FC; margin-bottom: 12px;">
                <strong style="color:#BAE6FD;">Recommended Engineering Action:</strong> {cert.get("recommended_action", "")}
            </div>
            <div style="font-size: 0.80rem; color: #94A3B8;">
                VERIFIED CITATIONS: &nbsp; {ev_tags}
            </div>
            <div class="cal-notice">
                NOTE: {cert.get("calibration_notice", "Uncalibrated diagnostic score — not a calibrated ground-truth probability.")}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence_ledger(ledger: Dict[str, Dict[str, Any]]) -> None:
    key_subsets = {
        "E01": [
            ("Timestamp (UTC)", "timestamp_utc"),
            ("Match Error (min)", "timestamp_match_error_min"),
            ("Interval Gap (h)", "time_gap_hours"),
            ("Load Derivation Mode", "load_derivation_mode"),
            ("Grid Power (kW)", "grid_kw"),
            ("Grid 1h Delta (kW)", "grid_1h_delta_kw"),
            ("Solar PV (kW)", "pv_kw"),
            ("True Facility Load (kW)", "true_facility_load_kw"),
            ("Load 1h Delta (kW)", "facility_load_1h_delta_kw"),
            ("Physics Verdict", "physics_verdict"),
        ],
        "E02": [
            ("Match Error (min)", "timestamp_match_error_min"),
            ("Interval Gap (h)", "time_gap_hours"),
            ("Cooling Thermal (kW)", "cool_thermal_kw"),
            ("Compressor Electric (kW)", "cool_elec_kw"),
            ("Apparent COP", "apparent_cop"),
            ("Ambient Temp (C)", "ambient_temp_c"),
            ("Solar Irradiance (W/m2)", "solar_irradiance_wm2"),
            ("Thermo Verdict", "thermodynamic_verdict"),
            ("Observability Limitation", "observability_limitation"),
        ],
        "E03": [
            ("Rule ID", "matched_rule_id"),
            ("Rule Title", "rule_title"),
            ("Source Document", "source_document"),
            ("Standard / Version", "standard_version"),
            ("Section / Clause", "section_or_clause"),
            ("Compliance Claim", "compliance_status"),
            ("Retrieval Mode", "retrieval_method"),
            ("Cosine Similarity", "similarity_score"),
            ("Matched Keywords", "matched_keywords"),
        ],
        "E04": [
            ("Scenario Type", "scenario_type"),
            ("Hours Evaluated", "total_hours_evaluated"),
            ("Irregular Gaps", "irregular_gaps_in_window"),
            ("Excess Energy (kWh)", "total_excess_energy_kwh"),
            ("Reduction Target (%)", "reduction_target_pct"),
            ("Avoided Energy (kWh)", "avoided_energy_kwh"),
            ("Peak Shaved (kW)", "peak_demand_shaved_kw"),
            ("Estimated Savings ($)", "estimated_usd_saved"),
        ],
    }

    for eid, payload in ledger.items():
        fields = key_subsets.get(eid, [])
        rows = []
        for label, k in fields:
            if k not in payload:
                continue
            val = payload.get(k)
            if k == "similarity_score" and val is None:
                val_str = "N/A (Keyword Fallback)"
            elif k in ("matched_keywords", "observability_limitation") and val is None:
                continue
            elif val is None:
                val_str = "MISSING / N/A"
            elif isinstance(val, list):
                val_str = ", ".join(str(x) for x in val)
            else:
                val_str = str(val)
            rows.append(f'<div class="ev-row"><span class="ev-k">{label}</span><span class="ev-v">{val_str}</span></div>')

        rows_html = "".join(rows)
        st.markdown(
            f'<div class="ev-card"><div class="ev-head">EVIDENCE [{eid}] — DETERMINISTIC TELEMETRY</div>{rows_html}</div>',
            unsafe_allow_html=True,
        )
        with st.expander(f"Inspect Raw JSON [{eid}]", expanded=False):
            st.json(payload)


# ----------------------------------------------------------------------
# INITIALIZE BASE DATA & STATE
# ----------------------------------------------------------------------
base_df = cached_load_data()
df = base_df
active_dataset_label = "HONDA R&D EUROPE (1H AGGREGATED TELEMETRY)"
active_dataset_key = "honda_default"

if "active_mode" not in st.session_state:
    st.session_state.active_mode = "preset_1"
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "agent_instance" not in st.session_state:
    st.session_state.agent_instance = None
if "active_api_key" not in st.session_state:
    st.session_state.active_api_key = _get_default_api_key()
if "active_dataset_key" not in st.session_state:
    st.session_state.active_dataset_key = "honda_default"
if "investigation_count" not in st.session_state:
    st.session_state.investigation_count = 0
MAX_INVESTIGATIONS_PER_SESSION = 10

# ----------------------------------------------------------------------
# SIDEBAR: BRAND IDENTITY, CONTROL PANEL, CSV UPLOADER & MULTIMODAL VISION
# ----------------------------------------------------------------------
with st.sidebar:
    if HAS_LOGO:
        st.image(LOGO_PATH, use_container_width=True)
    else:
        st.markdown("### WATTTRACE")
    st.markdown('<div class="gemini-pill">✦ Powered by Google Gemini</div>', unsafe_allow_html=True)
    st.divider()

    # API key is server-side only (Streamlit secrets / environment). Never ask visitors for a key.
    effective_api_key = _get_default_api_key()

    tariff_usd = st.number_input("Utility Tariff (USD / kWh)", min_value=0.01, max_value=2.00, value=0.15, step=0.01)

    st.divider()
    st.markdown("**Custom Facility Telemetry (CSV)**")
    st.caption(
        "Sign convention: `grid_kw > 0` (import), `pv_kw < 0` & `chp_kw < 0` (generation). "
        "Missing PV/CHP channels are preserved as missing (never replaced with zero)."
    )
    st.download_button(
        label="Download Sample CSV Template",
        data=get_sample_csv_bytes(),
        file_name="watttrace_sample_telemetry.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.caption(
        "Privacy: your CSV is processed on the app server for this session only and is not stored by WattTrace. "
        "If you run a Gemini investigation, numeric evidence summaries and your prompt are sent to Google Gemini; "
        "your full CSV file is not sent. Do not upload data you are not authorised to share."
    )
    uploaded_csv = st.file_uploader("Upload Your Facility CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            custom_df = parse_uploaded_facility_csv(uploaded_csv)
            df = custom_df
            active_dataset_key = f"csv::{uploaded_csv.name}::{len(custom_df)}"
            active_dataset_label = f"CUSTOM UPLOAD: {html.escape(uploaded_csv.name.upper())}"
            st.success(f"Loaded {len(custom_df)} intervals from {html.escape(uploaded_csv.name)}")
        except Exception as csv_err:
            st.error(f"CSV Format Error: {csv_err}")

    # Re-initialize agent whenever API key or active dataset changes
    dataset_changed = active_dataset_key != st.session_state.active_dataset_key
    key_changed = effective_api_key != st.session_state.active_api_key

    if dataset_changed or key_changed or st.session_state.agent_instance is None:
        st.session_state.active_api_key = effective_api_key
        st.session_state.active_dataset_key = active_dataset_key
        st.session_state.agent_instance = WattTraceAgent(df, api_key=effective_api_key)
        if dataset_changed:
            st.session_state.last_result = None
            st.session_state.chat_history = []
            st.session_state.active_mode = "custom_scan" if active_dataset_key != "honda_default" else "preset_1"

    st.divider()
    st.markdown("**Integrated Gemini APIs (4 / 4)**")
    st.markdown(
        """
1. `Chat + AFC` — Autonomous Tool Routing
2. `Response Schema` — Structured Audit JSON
3. `Embeddings` — Physics Rule Matching `[E03]`
4. `Multimodal Vision` — Artifact Inspector
        """
    )

    st.divider()
    st.markdown("**Multimodal Vision Inspector**")
    st.caption(
        "Privacy: images you submit for vision cross-check are sent in full to Google Gemini Vision. "
        "Redact account numbers and other sensitive details first."
    )
    uploaded_img = st.file_uploader("Upload Chart, Meter Photo, or Utility Bill", type=["png", "jpg", "jpeg"])
    vision_consent = st.checkbox("I consent to sending this image to Google Gemini Vision for analysis.")
    vision_note = st.text_input("Inspection Directive", placeholder="Cross-check meter with active telemetry")
    if uploaded_img is not None and vision_consent and st.button("Run Vision Cross-Check", use_container_width=True):
        with st.spinner("Analyzing visual artifact against telemetry ledger..."):
            ts_ctx = (
                SCENARIO_PRESETS.get(st.session_state.active_mode, {}).get("target_timestamp")
                or str(df["timestamp"].iloc[-1])
            )
            st.session_state.vision_report = st.session_state.agent_instance.analyze_uploaded_image(
                image_bytes=uploaded_img.getvalue(),
                mime_type=uploaded_img.type or "image/png",
                user_note=vision_note,
                target_timestamp=ts_ctx,
            )

    if st.session_state.get("vision_report"):
        st.info(st.session_state.vision_report)

# ----------------------------------------------------------------------
# TOP HEADER, DATA QUALITY STRIP & 5-STAGE ARCHITECTURE BAR
# ----------------------------------------------------------------------
dq_report = get_dataset_quality_report(df)
min_date_str = str(df["timestamp"].min().date())
max_date_str = str(df["timestamp"].max().date())

if HAS_LOGO:
    h_logo, h_meta = st.columns([1.4, 3.6])
    with h_logo:
        st.image(LOGO_PATH, use_container_width=True)
    with h_meta:
        st.markdown(
            f"""
            <div class="wt-meta" style="margin-top:8px;">
                <span class="live-dot"></span>FACILITY: {active_dataset_label}<br/>
                ACTIVE TELEMETRY: {min_date_str} TO {max_date_str} ({len(df):,} / {dq_report.get('expected_intervals', len(df)):,} INTERVALS)
            </div>
            """,
            unsafe_allow_html=True,
        )
else:
    st.markdown(
        f"""
        <div class="wt-header">
            <div>
                <div class="wt-brand">WATTTRACE</div>
                <div class="wt-sub">Autonomous Industrial Energy Forensics &amp; Counterfactual Simulation</div>
            </div>
            <div class="wt-meta">
                <span class="live-dot"></span>FACILITY: {active_dataset_label}<br/>
                ACTIVE TELEMETRY: {min_date_str} TO {max_date_str} ({len(df):,} / {dq_report.get('expected_intervals', len(df)):,} INTERVALS)
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

render_data_quality_strip(dq_report)
render_pipeline_bar(has_result=(st.session_state.last_result is not None), mode=st.session_state.active_mode)

# ----------------------------------------------------------------------
# MODE SELECTOR (3 PRESETS + LIVE ANOMALY SCANNER FOR ANY DATE)
# ----------------------------------------------------------------------
is_custom_csv = active_dataset_key != "honda_default"

if is_custom_csv:
    st.session_state.active_mode = "custom_scan"
    if dq_report.get("load_derivation_mode") != "TRUE_FACILITY_LOAD_COMPUTED":
        st.warning(
            "Uploaded CSV does not include both `pv_kw` and `chp_kw`. WattTrace preserves missing channels "
            "and reports Net Grid Import only — True Facility Load is explicitly marked UNOBSERVABLE."
        )
    else:
        st.info(
            "Custom facility CSV active. Use the Live Anomaly Scanner below to audit auto-detected events "
            "or any custom timestamp. Clear the CSV in the sidebar to return to Honda R&D presets."
        )
else:
    st.markdown('<div class="section-label">SELECT INCIDENT SCENARIO OR LIVE ANOMALY SCANNER</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    mode_buttons = [
        (c1, "preset_1", SCENARIO_PRESETS["preset_1"]["title"]),
        (c2, "preset_2", SCENARIO_PRESETS["preset_2"]["title"]),
        (c3, "preset_3", SCENARIO_PRESETS["preset_3"]["title"]),
        (c4, "custom_scan", "4. Live Scanner (Any Date)"),
    ]
    for col, m_key, label in mode_buttons:
        with col:
            if st.button(label, type="primary" if st.session_state.active_mode == m_key else "secondary", use_container_width=True):
                st.session_state.active_mode = m_key
                st.session_state.last_result = None
                st.session_state.chat_history = []
                st.rerun()

# Explicit Simulated Disclosure for Preset 3
if st.session_state.active_mode == "preset_3":
    st.warning(
        "**SIMULATED BENCHMARK (Controlled Synthetic Injection):** This lab injects a synthetic +120 kW daytime "
        "excess load onto the clean Honda 2023-07 reference week to verify counterfactual recovery math. "
        "It is a controlled demonstration scenario, not an organic fault discovered in Honda records."
    )

# Resolve active timestamp, window, and default prompt
if st.session_state.active_mode == "custom_scan":
    anomalies = cached_scan_anomalies(df)
    scan_col1, scan_col2 = st.columns([2.2, 1.3])
    with scan_col1:
        selected_anom_label = st.selectbox(
            "Auto-Detected Candidate Anomalies",
            options=[a["label"] for a in anomalies],
        )
        selected_anom = next(a for a in anomalies if a["label"] == selected_anom_label)
    with scan_col2:
        use_manual = st.checkbox("Override with custom UTC date/hour", value=False)
        if use_manual:
            min_d = df["timestamp"].min().date()
            max_d = df["timestamp"].max().date()
            default_d = datetime.date(2022, 5, 11) if (min_d <= datetime.date(2022, 5, 11) <= max_d) else max_d
            d_col, h_col = st.columns(2)
            with d_col:
                picked_date = st.date_input("UTC Date", value=default_d, min_value=min_d, max_value=max_d)
            with h_col:
                picked_hour = st.number_input("UTC Hour", min_value=0, max_value=23, value=12, step=1)
            active_ts = f"{picked_date.isoformat()} {picked_hour:02d}:00:00+00:00"
            default_prompt = (
                f"Perform a full forensic power balance, data-quality, and thermodynamic cooling audit at {active_ts}. "
                "Report observability limits and differential hypotheses."
            )
        else:
            active_ts = selected_anom["timestamp"]
            default_prompt = selected_anom["prompt"]

    window_df = get_custom_window(df, active_ts, window_hours=48)
else:
    preset_obj = SCENARIO_PRESETS[st.session_state.active_mode]
    active_ts = preset_obj["target_timestamp"]
    default_prompt = preset_obj["default_prompt"]
    window_df = get_scenario_window(df, st.session_state.active_mode)

# Live 4-KPI Paradox Strip
render_paradox_kpis(df, st.session_state.active_mode, active_ts, float(tariff_usd))

# Synchronized Multi-Channel Telemetry Chart
st.plotly_chart(
    build_telemetry_charts(
        window_df,
        active_ts,
        st.session_state.active_mode,
        dq_report.get("load_derivation_mode", "TRUE_FACILITY_LOAD_COMPUTED"),
    ),
    use_container_width=True,
)

# Interactive Counterfactual Simulator (Preset 3)
if st.session_state.active_mode == "preset_3":
    st.markdown('<div class="section-label">INTERACTIVE COUNTERFACTUAL LAB — SIMULATED BENCHMARK [E04]</div>', unsafe_allow_html=True)
    reduction_slider = st.slider("Target Daytime Excess Load Curtailment (%)", min_value=0, max_value=100, value=80, step=5)
    sim = compute_evidence_e04_counterfactual(df, reduction_pct=float(reduction_slider), tariff_usd_per_kwh=float(tariff_usd))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Simulated Excess Energy", f"{sim['total_excess_energy_kwh']:,.0f} kWh")
    m2.metric("Avoided Energy", f"{sim['avoided_energy_kwh']:,.0f} kWh", f"-{reduction_slider}%")
    m3.metric("Peak Demand Shaved", f"{sim['peak_demand_shaved_kw']:.1f} kW")
    m4.metric("Weekly Cost Saved", f"${sim['estimated_usd_saved']:,.2f}")

st.divider()

# ----------------------------------------------------------------------
# AUTONOMOUS INVESTIGATION TRIGGER
# ----------------------------------------------------------------------
st.markdown('<div class="section-label">AUTONOMOUS GEMINI FORENSIC INVESTIGATION</div>', unsafe_allow_html=True)
prompt_input = st.text_area("Investigation Directive", value=default_prompt, height=68, label_visibility="collapsed")

run_col, _ = st.columns([1.2, 3])
with run_col:
    run_clicked = st.button("Run Forensic Investigation", type="primary", use_container_width=True)

if run_clicked and st.session_state.investigation_count >= MAX_INVESTIGATIONS_PER_SESSION:
    st.warning("Session investigation limit reached. Please start a new session or contact the owner for a full audit.")
elif run_clicked:
    st.session_state.investigation_count += 1
    with st.status("Executing Deterministic Physics Tools & Cross-Evidence Reasoning...", expanded=True) as status:
        res = st.session_state.agent_instance.investigate(
            user_prompt=prompt_input,
            target_timestamp=active_ts,
            tariff_usd_per_kwh=float(tariff_usd),
            reset_session=True,
        )
        for step in res["tool_log"]:
            st.write(f"Step {step['step']} — `{step['tool']}` -> Evidence `[{step['evidence_id']}]`")
        status.update(
            label=f"Audit Complete — {len(res['tool_log'])} Deterministic Evidence Checks Verified",
            state="complete",
            expanded=False,
        )
    st.session_state.last_result = res
    st.session_state.chat_history = [{"role": "assistant", "content": res["narrative"]}]

# ----------------------------------------------------------------------
# FORENSIC SUMMARY, EXPORT BUTTONS, REPORT & LIVE FOLLOW-UP
# ----------------------------------------------------------------------
if st.session_state.last_result is not None:
    res = st.session_state.last_result
    cert = res["certificate"]

    st.markdown('<div class="section-label">STRUCTURED FORENSIC AUDIT SUMMARY (SCHEMA OUTPUT)</div>', unsafe_allow_html=True)
    render_certificate_panel(cert, res["model_used"])

    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        export_bundle = {
            "dataset_quality": dq_report,
            "audit_summary": cert,
            "evidence_ledger": res["evidence_ledger"],
        }
        st.download_button(
            label="Export Audit Summary (.json)",
            data=json.dumps(export_bundle, indent=2),
            file_name=f"watttrace_summary_{active_ts[:10]}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_col2:
        hyps_md = "\n".join(f"  - {h}" for h in cert.get("differential_hypotheses", []))
        md_export = (
            f"# WattTrace Forensic Audit Report\n\n"
            f"- **Target Timestamp:** `{active_ts}`\n"
            f"- **Diagnosis:** {cert.get('diagnosis_title')}\n"
            f"- **Fault Type:** `{cert.get('fault_type')}`\n"
            f"- **Evidence Strength:** `{cert.get('evidence_strength')}`\n"
            f"- **Data Quality:** `{cert.get('data_quality')}`\n"
            f"- **Observability:** `{cert.get('observability')}`\n"
            f"- **Uncalibrated Diagnostic Score:** `{cert.get('diagnostic_score_uncalibrated')}/100` "
            f"({cert.get('calibration_notice')})\n"
            f"- **Citations:** {cert.get('cited_evidence_ids')}\n"
            f"- **Sign Convention:** {SIGN_CONVENTION}\n\n"
            f"### Differential Hypotheses Considered\n{hyps_md}\n\n"
            f"---\n\n{res['narrative']}\n"
        )
        st.download_button(
            label="Export Engineering Report (.md)",
            data=md_export,
            file_name=f"watttrace_report_{active_ts[:10]}.md",
            mime="text/markdown",
            use_container_width=True,
        )

    left_col, right_col = st.columns([1.4, 1.0])
    with left_col:
        st.markdown('<div class="section-label">ENGINEERING INVESTIGATION REPORT</div>', unsafe_allow_html=True)
        st.markdown(res["narrative"])

    with right_col:
        st.markdown('<div class="section-label">VERIFIED EVIDENCE LEDGER</div>', unsafe_allow_html=True)
        render_evidence_ledger(res["evidence_ledger"])

    st.divider()
    st.markdown('<div class="section-label">LIVE MULTI-TURN FOLLOW-UP (JUDGE Q&A)</div>', unsafe_allow_html=True)
    for msg in st.session_state.chat_history[1:]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    follow_up_q = st.chat_input(
        "Ask a follow-up question (e.g., 'What if we cut excess load by 50%?' or 'Can we isolate a specific machine?')"
    )
    if follow_up_q:
        st.session_state.chat_history.append({"role": "user", "content": follow_up_q})
        with st.chat_message("user"):
            st.markdown(follow_up_q)

        with st.chat_message("assistant"):
            with st.spinner("Running follow-up forensic check..."):
                follow_res = st.session_state.agent_instance.investigate(
                    user_prompt=follow_up_q,
                    target_timestamp=active_ts,
                    tariff_usd_per_kwh=float(tariff_usd),
                    reset_session=False,
                )
                st.markdown(follow_res["narrative"])
                st.session_state.chat_history.append({"role": "assistant", "content": follow_res["narrative"]})
