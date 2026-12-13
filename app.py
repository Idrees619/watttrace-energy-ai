import datetime
import json
import os
from typing import Any, Dict
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agent import WattTraceAgent
from engine import (
    SCENARIO_PRESETS,
    compute_evidence_e01_power_balance,
    compute_evidence_e02_cooling_weather,
    compute_evidence_e04_counterfactual,
    get_custom_window,
    get_sample_csv_bytes,
    get_scenario_window,
    load_facility_data,
    parse_uploaded_facility_csv,
    scan_top_anomalies,
)

# ----------------------------------------------------------------------
# PAGE CONFIG & INDUSTRIAL SCADA DESIGN SYSTEM
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="WattTrace | Industrial Energy Forensics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    .block-container {
        padding-top: 3.0rem;
        padding-bottom: 2.5rem;
    }
    .wt-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        background-color: #0b1220;
        border: 1px solid #1e293b;
        border-left: 4px solid #0ea5e9;
        border-radius: 8px;
        padding: 18px 24px;
        margin-bottom: 18px;
    }
    .wt-brand {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        color: #f8fafc;
        margin: 0;
    }
    .wt-sub {
        font-size: 0.90rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .wt-meta {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #7dd3fc;
        text-align: right;
        line-height: 1.5;
    }
    .pipeline-bar {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 8px;
        margin-bottom: 20px;
    }
    .pipe-step {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 10px 12px;
        text-align: center;
    }
    .pipe-step.active { border-color: #0ea5e9; background-color: #0c1f33; }
    .pipe-step.done { border-color: #10b981; background-color: #07221b; }
    .pipe-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }
    .pipe-title { font-size: 0.86rem; font-weight: 600; color: #e2e8f0; margin-top: 2px; }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 12px;
        margin: 14px 0 18px 0;
    }
    .kpi-box {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-top: 3px solid #334155;
        border-radius: 6px;
        padding: 12px 14px;
    }
    .kpi-box.alert { border-top-color: #ef4444; }
    .kpi-box.ok { border-top-color: #10b981; }
    .kpi-box.warn { border-top-color: #f59e0b; }
    .kpi-box.info { border-top-color: #0ea5e9; }
    .kpi-label {
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        font-weight: 600;
    }
    .kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.40rem;
        font-weight: 700;
        color: #f8fafc;
        margin-top: 4px;
    }
    .kpi-note { font-size: 0.76rem; color: #94a3b8; margin-top: 4px; }
    .cert-panel {
        background-color: #0b1220;
        border: 1px solid #1e293b;
        border-left: 4px solid #0ea5e9;
        border-radius: 6px;
        padding: 20px 24px;
        margin-bottom: 14px;
    }
    .cert-panel.fault-sensor { border-left-color: #f59e0b; }
    .cert-panel.fault-pv { border-left-color: #10b981; }
    .cert-panel.fault-excess { border-left-color: #ef4444; }
    .tag {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 4px;
        margin-right: 8px;
        letter-spacing: 0.04em;
    }
    .tag-fault { background: #1e293b; color: #38bdf8; border: 1px solid #334155; }
    .tag-conf { background: #064e3b; color: #6ee7b7; border: 1px solid #047857; }
    .tag-model { background: #1e293b; color: #cbd5e1; border: 1px solid #334155; }
    .tag-ev { background: #0f2942; color: #7dd3fc; border: 1px solid #0284c7; }
    .ev-card {
        background-color: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .ev-head {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.80rem;
        font-weight: 700;
        color: #38bdf8;
        margin-bottom: 6px;
    }
    .ev-row {
        display: flex;
        justify-content: space-between;
        font-size: 0.82rem;
        padding: 3px 0;
        border-bottom: 1px solid #1e293b;
        color: #cbd5e1;
    }
    .ev-row:last-child { border-bottom: none; }
    .ev-k { color: #94a3b8; }
    .ev-v { font-family: 'JetBrains Mono', monospace; color: #f8fafc; font-weight: 500; }
    .section-label {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: #64748b;
        margin-bottom: 6px;
        margin-top: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
            ("Reference Window", f"{e4['total_hours_evaluated']} / 168 hrs", "0 missing telemetry intervals", "ok"),
            ("Anomalous Excess Load", f"{e4['total_excess_energy_kwh']:,.0f} kWh", "+120 kW across 77 daytime hours", "alert"),
            ("Avoidable @ 80% Cut", f"{e4['avoided_energy_kwh']:,.0f} kWh", f"Shaves {e4['peak_demand_shaved_kw']:.1f} kW peak demand", "info"),
            ("Projected Weekly Savings", f"${e4['estimated_usd_saved']:,.2f}", f"At industrial tariff ${tariff:.2f}/kWh", "ok"),
        ]
    else:
        e1 = compute_evidence_e01_power_balance(df, target_ts)
        e2 = compute_evidence_e02_cooling_weather(df, target_ts)
        cop_str = f"{e2['apparent_cop']:.2f}" if e2["apparent_cop"] is not None else "N/A"
        cop_cls = "alert" if (e2["apparent_cop"] is not None and e2["apparent_cop"] > 15.0) else "info"
        grid_cls = "alert" if abs(e1["grid_1h_delta_kw"]) > 150 else "info"
        load_cls = "alert" if abs(e1["facility_load_1h_delta_kw"]) > 100 else "ok"

        temp_str = f"{e2['ambient_temp_c']} °C" if e2["ambient_temp_c"] is not None else "N/A"
        irr_str = f"{e2['solar_irradiance_wm2']} W/m²" if e2["solar_irradiance_wm2"] is not None else "N/A"

        cards = [
            ("Utility Grid 1h Delta", f"{e1['grid_1h_delta_kw']:+.2f} kW", f"{e1['prior_grid_kw']} -> {e1['grid_kw']} kW", grid_cls),
            ("True Facility Load Delta", f"{e1['facility_load_1h_delta_kw']:+.2f} kW", f"Current Load: {e1['true_facility_load_kw']} kW", load_cls),
            ("Apparent Chiller COP", cop_str, f"Thermal {e2['cool_thermal_kw']} kW / Elec {e2['cool_elec_kw']} kW", cop_cls),
            ("PV & Weather Context", f"{e1['pv_kw']:.1f} kW PV", f"{temp_str} | {irr_str}", "warn"),
        ]

    html_cards = "".join(
        f'<div class="kpi-box {cls}"><div class="kpi-label">{label}</div><div class="kpi-val">{val}</div><div class="kpi-note">{note}</div></div>'
        for label, val, note, cls in cards
    )
    st.markdown(f'<div class="kpi-grid">{html_cards}</div>', unsafe_allow_html=True)


def build_telemetry_charts(window_df: pd.DataFrame, target_ts_str: str, mode: str) -> go.Figure:
    target_ts = pd.to_datetime(target_ts_str, utc=True)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.11,
        subplot_titles=(
            "Electrical Power Balance — Utility Grid vs. True Facility Load & Solar PV (kW)",
            "Thermodynamic Cooling Audit — Thermal Output (kW) vs. Compressor Electric (kW) & Apparent COP",
        ),
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )

    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["grid_kw"], name="Utility Grid (kW)", line=dict(color="#ef4444", width=2.2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["load_kw"], name="True Facility Load (kW)", line=dict(color="#38bdf8", width=2.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["pv_kw"], name="Solar PV (kW, negative = gen)", line=dict(color="#f59e0b", width=1.9, dash="dot")), row=1, col=1)

    if mode == "preset_3" and "baseline_load_kw" in window_df.columns:
        fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["baseline_load_kw"], name="Clean Baseline Load (kW)", line=dict(color="#10b981", width=2, dash="dash")), row=1, col=1)

    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["cool_thermal_kw"], name="Cooling Thermal Output (kW)", line=dict(color="#a78bfa", width=2.3)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["cool_elec_kw"], name="Compressor Electric (kW)", line=dict(color="#2dd4bf", width=2.0)), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=window_df["timestamp"], y=window_df["apparent_cop"], name="Apparent COP", line=dict(color="#fb7185", width=1.9, dash="dashdot")), row=2, col=1, secondary_y=True)

    if mode != "preset_3":
        x_ms = target_ts.timestamp() * 1000
        fig.add_vline(x=x_ms, line_width=1.8, line_dash="dash", line_color="#facc15", annotation_text="Event Timestamp", annotation_position="top right")

    fig.update_layout(
        height=520,
        template="plotly_dark",
        paper_bgcolor="#0b1220",
        plot_bgcolor="#0f172a",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0),
        margin=dict(l=40, r=40, t=65, b=28),
    )
    fig.update_yaxes(title_text="Power (kW)", gridcolor="#1e293b", row=1, col=1)
    fig.update_yaxes(title_text="Cooling (kW)", gridcolor="#1e293b", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Apparent COP", showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_xaxes(gridcolor="#1e293b")
    return fig


def render_certificate_panel(cert: Dict[str, Any], model_used: str) -> None:
    fault = cert.get("fault_type", "AUDIT")
    panel_cls = "fault-pv" if fault == "PV_GENERATION_DROP" else (
        "fault-sensor" if fault == "SENSOR_TELEMETRY_FAULT" else "fault-excess"
    )
    ev_tags = "".join(f'<span class="tag tag-ev">[{eid}]</span>' for eid in cert.get("cited_evidence_ids", []))

    st.markdown(
        f"""
        <div class="cert-panel {panel_cls}">
            <div style="margin-bottom: 10px;">
                <span class="tag tag-fault">{fault}</span>
                <span class="tag tag-conf">CONFIDENCE: {cert.get("confidence_pct", 0)}%</span>
                <span class="tag tag-model">ENGINE: {model_used}</span>
            </div>
            <div style="font-size: 1.22rem; font-weight: 700; color: #f8fafc; margin-bottom: 10px;">
                {cert.get("diagnosis_title", "Forensic Audit Finding")}
            </div>
            <div style="font-size: 0.92rem; line-height: 1.6; color: #cbd5e1; margin-bottom: 10px;">
                <strong style="color:#f8fafc;">Physical Reasoning:</strong> {cert.get("physical_reasoning", "")}
            </div>
            <div style="font-size: 0.92rem; line-height: 1.55; color: #7dd3fc; margin-bottom: 12px;">
                <strong style="color:#bae6fd;">Recommended Engineering Action:</strong> {cert.get("recommended_action", "")}
            </div>
            <div style="font-size: 0.80rem; color: #94a3b8;">
                VERIFIED CITATIONS: &nbsp; {ev_tags}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence_ledger(ledger: Dict[str, Dict[str, Any]]) -> None:
    key_subsets = {
        "E01": [
            ("Timestamp", "timestamp_utc"),
            ("Grid Power (kW)", "grid_kw"),
            ("Grid 1h Delta (kW)", "grid_1h_delta_kw"),
            ("Solar PV (kW)", "pv_kw"),
            ("True Facility Load (kW)", "true_facility_load_kw"),
            ("Load 1h Delta (kW)", "facility_load_1h_delta_kw"),
            ("Physics Verdict", "physics_verdict"),
        ],
        "E02": [
            ("Cooling Thermal (kW)", "cool_thermal_kw"),
            ("Compressor Electric (kW)", "cool_elec_kw"),
            ("Apparent COP", "apparent_cop"),
            ("Ambient Temp (C)", "ambient_temp_c"),
            ("Solar Irradiance (W/m2)", "solar_irradiance_wm2"),
            ("Thermo Verdict", "thermodynamic_verdict"),
        ],
        "E03": [
            ("Rule ID", "matched_rule_id"),
            ("Rule Title", "rule_title"),
            ("Similarity Score", "similarity_score"),
            ("Retrieval Mode", "retrieval_method"),
        ],
        "E04": [
            ("Excess Energy (kWh)", "total_excess_energy_kwh"),
            ("Reduction Target (%)", "reduction_target_pct"),
            ("Avoided Energy (kWh)", "avoided_energy_kwh"),
            ("Peak Shaved (kW)", "peak_demand_shaved_kw"),
            ("Estimated Savings ($)", "estimated_usd_saved"),
        ],
    }

    for eid, payload in ledger.items():
        fields = key_subsets.get(eid, [])
        rows_html = "".join(
            f'<div class="ev-row"><span class="ev-k">{label}</span><span class="ev-v">{payload.get(k, "—")}</span></div>'
            for label, k in fields
            if k in payload
        )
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
active_dataset_label = "HONDA R&D EUROPE (1H TELEMETRY)"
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

# ----------------------------------------------------------------------
# SIDEBAR: CONTROL PANEL, CUSTOM CSV UPLOADER & MULTIMODAL VISION
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### WATTTRACE CONSOLE")
    st.caption("Zero-Hallucination Energy Forensics")
    st.divider()

    override_key = st.text_input(
        "Backup Gemini API Key (Override)",
        value="",
        type="password",
        placeholder="Uses .env / Cloud secret by default",
    )
    effective_api_key = override_key.strip() if override_key.strip() else _get_default_api_key()

    tariff_usd = st.number_input("Utility Tariff (USD / kWh)", min_value=0.01, max_value=2.00, value=0.15, step=0.01)

    st.divider()
    st.markdown("**Custom Facility Telemetry (CSV)**")
    st.download_button(
        label="Download Sample CSV Template",
        data=get_sample_csv_bytes(),
        file_name="watttrace_sample_telemetry.csv",
        mime="text/csv",
        use_container_width=True,
    )
    uploaded_csv = st.file_uploader("Upload Your Facility CSV", type=["csv"])
    if uploaded_csv is not None:
        try:
            custom_df = parse_uploaded_facility_csv(uploaded_csv)
            df = custom_df
            active_dataset_key = f"csv::{uploaded_csv.name}::{len(custom_df)}"
            active_dataset_label = f"CUSTOM UPLOAD: {uploaded_csv.name.upper()}"
            st.success(f"Loaded {len(custom_df)} intervals from {uploaded_csv.name}")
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
2. `Response Schema` — Audit Certificate JSON
3. `Embeddings` — ASHRAE Rule Matching `[E03]`
4. `Multimodal Vision` — Artifact Inspector
        """
    )

    st.divider()
    st.markdown("**Multimodal Vision Inspector**")
    uploaded_img = st.file_uploader("Upload Chart, Meter Photo, or Utility Bill", type=["png", "jpg", "jpeg"])
    vision_note = st.text_input("Inspection Directive", placeholder="Cross-check meter with active telemetry")
    if uploaded_img is not None and st.button("Run Vision Cross-Check", use_container_width=True):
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
# TOP HEADER & 5-STAGE ARCHITECTURE BAR
# ----------------------------------------------------------------------
min_date_str = str(df["timestamp"].min().date())
max_date_str = str(df["timestamp"].max().date())

st.markdown(
    f"""
    <div class="wt-header">
        <div>
            <div class="wt-brand">WATTTRACE</div>
            <div class="wt-sub">Autonomous Industrial Energy Forensics &amp; Counterfactual Simulation</div>
        </div>
        <div class="wt-meta">
            FACILITY: {active_dataset_label}<br/>
            ACTIVE TELEMETRY: {min_date_str} TO {max_date_str} ({len(df):,} INTERVALS)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

render_pipeline_bar(has_result=(st.session_state.last_result is not None), mode=st.session_state.active_mode)

# ----------------------------------------------------------------------
# MODE SELECTOR (3 PRESETS + LIVE ANOMALY SCANNER FOR ANY DATE)
# ----------------------------------------------------------------------
is_custom_csv = active_dataset_key != "honda_default"

if is_custom_csv:
    st.session_state.active_mode = "custom_scan"
    st.info("Custom facility CSV active. Use the Live Anomaly Scanner below to audit auto-detected events or any custom timestamp. Clear the CSV in the sidebar to return to Honda R&D presets.")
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

# Resolve active timestamp, window, and default prompt
if st.session_state.active_mode == "custom_scan":
    anomalies = cached_scan_anomalies(df)
    scan_col1, scan_col2 = st.columns([2.2, 1.3])
    with scan_col1:
        selected_anom_label = st.selectbox(
            "Auto-Detected High-Severity Anomalies",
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
                f"Perform a full forensic power balance and thermodynamic cooling audit at {active_ts}. "
                "Identify whether any grid, PV, chiller, or facility load anomaly occurred."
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
st.plotly_chart(build_telemetry_charts(window_df, active_ts, st.session_state.active_mode), use_container_width=True)

# Interactive Counterfactual Simulator (Preset 3)
if st.session_state.active_mode == "preset_3":
    st.markdown('<div class="section-label">INTERACTIVE COUNTERFACTUAL LAB (EVIDENCE [E04])</div>', unsafe_allow_html=True)
    reduction_slider = st.slider("Target Daytime Excess Load Curtailment (%)", min_value=0, max_value=100, value=80, step=5)
    sim = compute_evidence_e04_counterfactual(df, reduction_pct=float(reduction_slider), tariff_usd_per_kwh=float(tariff_usd))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Baseline Excess", f"{sim['total_excess_energy_kwh']:,.0f} kWh")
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

if run_clicked:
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
# FORENSIC CERTIFICATE, EXPORT BUTTONS, REPORT & LIVE FOLLOW-UP
# ----------------------------------------------------------------------
if st.session_state.last_result is not None:
    res = st.session_state.last_result

    st.markdown('<div class="section-label">CERTIFIED FORENSIC AUDIT OUTPUT (STRUCTURED SCHEMA)</div>', unsafe_allow_html=True)
    render_certificate_panel(res["certificate"], res["model_used"])

    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        st.download_button(
            label="Export Audit Certificate (.json)",
            data=json.dumps({"certificate": res["certificate"], "evidence_ledger": res["evidence_ledger"]}, indent=2),
            file_name=f"watttrace_certificate_{active_ts[:10]}.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_col2:
        md_export = (
            f"# WattTrace Forensic Audit Report\n\n"
            f"- **Target Timestamp:** `{active_ts}`\n"
            f"- **Diagnosis:** {res['certificate'].get('diagnosis_title')}\n"
            f"- **Fault Type:** `{res['certificate'].get('fault_type')}` (Confidence: {res['certificate'].get('confidence_pct')}%)\n"
            f"- **Citations:** {res['certificate'].get('cited_evidence_ids')}\n\n"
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
