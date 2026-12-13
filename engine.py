import os
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

# Cloud-ready data directory: checks ./data inside repo first, falls back to local Windows path
_REPO_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_LOCAL_DATA_DIR = r"C:\Users\admin\Downloads\reduced_data\reduced_data\1h"
DATA_DIR = _REPO_DATA_DIR if os.path.exists(os.path.join(_REPO_DATA_DIR, "electricity_P.csv.gz")) else _LOCAL_DATA_DIR

SIGN_CONVENTION = (
    "Grid import > 0 (export < 0); behind-the-meter PV and CHP generation < 0; "
    "True Facility Load = Grid - PV - CHP (only valid when PV and CHP channels are present)."
)

COP_CLASSIFICATION_BANDS = (
    "Expected Reference: 2.5-6.0 | Warning: 1.5-2.5 or 6.0-8.0 | "
    "Physically Suspicious: 0-1.5 or 8.0-15.0 | Severe Inconsistency: >15.0 or <0"
)

SCENARIO_PRESETS: Dict[str, Dict[str, Any]] = {
    "preset_1": {
        "id": "preset_1",
        "title": "1. False Grid Alarm",
        "target_timestamp": "2022-05-15 12:00:00+00:00",
        "window_hours": 48,
        "inject_synthetic_excess": False,
        "default_prompt": (
            "Investigate the sudden +472.5 kW grid import spike at 2022-05-15 12:00 UTC. "
            "Did our facility equipment suddenly consume massive power, or is this a false alarm?"
        ),
    },
    "preset_2": {
        "id": "preset_2",
        "title": "2. COP Inconsistency Audit",
        "target_timestamp": "2023-09-19 19:00:00+00:00",
        "window_hours": 48,
        "inject_synthetic_excess": False,
        "default_prompt": (
            "Investigate the 23x thermal cooling surge (1,548 kW) at 2023-09-19 19:00 UTC. "
            "Evaluate thermodynamic consistency, data quality, and differential root causes."
        ),
    },
    "preset_3": {
        "id": "preset_3",
        "title": "3. What-If Lab [SIMULATED]",
        "target_timestamp": "2023-07-13 12:00:00+00:00",
        "window_start": "2023-07-10 00:00:00+00:00",
        "window_end": "2023-07-16 23:00:00+00:00",
        "inject_synthetic_excess": True,
        "synthetic_excess_kw": 120.0,
        "default_prompt": (
            "SIMULATED BENCHMARK: Evaluate a controlled synthetic +120 kW daytime excess load "
            "injected onto the 2023-07-10 to 2023-07-16 Honda reference week, and simulate how much "
            "energy (kWh), peak demand (kW), and USD would be saved by eliminating 80% of this excess load."
        ),
    },
}


def _safe_round(val: Any, digits: int = 2) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    return round(float(val), digits)


def _attach_derived_and_quality(
    df: pd.DataFrame,
    source_name: str,
    pv_channel_present: bool,
    chp_channel_present: bool,
    cooling_channel_present: bool,
    duplicates_removed: int = 0,
    cooling_unmatched_rows: int = 0,
) -> pd.DataFrame:
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Interval duration tracking (in hours) to avoid blind diff() or kW-as-kWh assumptions
    df["dt_hours"] = df["timestamp"].diff().dt.total_seconds() / 3600.0
    valid_dts = df["dt_hours"].dropna()
    nominal_dt_hours = float(valid_dts.median()) if len(valid_dts) > 0 else 1.0
    irregular_mask = df["dt_hours"].notna() & ((df["dt_hours"] - nominal_dt_hours).abs() > 0.05)

    # True Facility Load only computable when PV and CHP channels actually exist
    if pv_channel_present and chp_channel_present:
        df["load_kw"] = df["grid_kw"] - df["pv_kw"] - df["chp_kw"]
        load_mode = "TRUE_FACILITY_LOAD_COMPUTED"
    else:
        # Preserve net grid import for plotting, but never mislabel as true load in [E01]
        df["load_kw"] = df["grid_kw"]
        load_mode = "NET_GRID_IMPORT_ONLY_PV_CHP_MISSING"

    df["other_load_kw"] = (
        df["load_kw"] - df["cool_elec_kw"]
        if (pv_channel_present and chp_channel_present and cooling_channel_present)
        else np.nan
    )
    df["apparent_cop"] = np.where(
        df["cool_elec_kw"].notna() & df["cool_thermal_kw"].notna() & (df["cool_elec_kw"] > 1.0),
        df["cool_thermal_kw"] / df["cool_elec_kw"],
        np.nan,
    )

    # Only compute 1-step deltas when interval is close to nominal step (no hidden multi-hour jumps)
    step_ok = df["dt_hours"].notna() & ((df["dt_hours"] - nominal_dt_hours).abs() <= 0.05)
    df["grid_delta_kw"] = np.where(step_ok, df["grid_kw"].diff(), np.nan)
    df["load_delta_kw"] = np.where(step_ok, df["load_kw"].diff(), np.nan)
    df["pv_delta_kw"] = np.where(step_ok, df["pv_kw"].diff(), np.nan)
    df["cool_thermal_delta_kw"] = np.where(step_ok, df["cool_thermal_kw"].diff(), np.nan)

    # Compute expected hourly intervals across time span
    if len(df) >= 2 and nominal_dt_hours > 0:
        span_hours = (df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() / 3600.0
        expected_intervals = int(round(span_hours / nominal_dt_hours)) + 1
        missing_intervals = max(0, expected_intervals - len(df))
    else:
        expected_intervals = len(df)
        missing_intervals = 0

    df.attrs["data_quality_summary"] = {
        "source_name": source_name,
        "row_count": int(len(df)),
        "expected_intervals": int(expected_intervals),
        "missing_intervals_count": int(missing_intervals),
        "duplicates_removed": int(duplicates_removed),
        "irregular_interval_count": int(irregular_mask.sum()),
        "nominal_interval_hours": round(nominal_dt_hours, 4),
        "cooling_unmatched_rows": int(cooling_unmatched_rows),
        "pv_channel_present": bool(pv_channel_present),
        "chp_channel_present": bool(chp_channel_present),
        "cooling_channel_present": bool(cooling_channel_present),
        "load_derivation_mode": load_mode,
        "sign_convention": SIGN_CONVENTION,
    }
    return df


def get_dataset_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """Returns structured data-integrity metadata attached to the active DataFrame."""
    return dict(df.attrs.get("data_quality_summary", {}))


def load_facility_data(data_dir: str = DATA_DIR) -> pd.DataFrame:
    elec_path = os.path.join(data_dir, "electricity_P.csv.gz")
    cool_path = os.path.join(data_dir, "cooling_P.csv.gz")
    weather_path = os.path.join(data_dir, "weather.csv.gz")

    df_elec = pd.read_csv(elec_path).rename(
        columns={"datetime_utc": "timestamp", "total": "grid_w", "PV": "pv_w", "CHP": "chp_w"}
    )
    df_cool = pd.read_csv(cool_path).rename(
        columns={"datetime_utc": "timestamp", "total": "cool_thermal_w", "cool_elec": "cool_elec_w"}
    )
    df_weather = pd.read_csv(weather_path).rename(
        columns={
            "datetime_utc": "timestamp",
            "WeatherStation.Weather.Igm": "solar_irradiance",
            "WeatherStation.Weather.Ta": "temp_c",
        }
    )

    duplicates_removed = 0
    for d in (df_elec, df_cool, df_weather):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)

    before_dedup = len(df_elec)
    df_elec = df_elec.drop_duplicates(subset=["timestamp"], keep="first")
    duplicates_removed += before_dedup - len(df_elec)
    df_cool = df_cool.drop_duplicates(subset=["timestamp"], keep="first")
    df_weather = df_weather.drop_duplicates(subset=["timestamp"], keep="first")

    # Left join onto electricity timeline so timestamps are NEVER silently dropped by cooling gaps
    df = pd.merge(
        df_elec[["timestamp", "grid_w", "pv_w", "chp_w"]],
        df_cool[["timestamp", "cool_thermal_w", "cool_elec_w"]],
        on="timestamp",
        how="left",
    )
    df = pd.merge(
        df,
        df_weather[["timestamp", "solar_irradiance", "temp_c"]],
        on="timestamp",
        how="left",
    )

    mask = (df["timestamp"] >= "2020-01-01") & (df["timestamp"] < "2024-01-01")
    df = df.loc[mask].sort_values("timestamp").reset_index(drop=True)

    cooling_unmatched_rows = int(df["cool_thermal_w"].isna().sum())

    df["grid_kw"] = df["grid_w"] / 1000.0
    df["pv_kw"] = df["pv_w"] / 1000.0
    df["chp_kw"] = df["chp_w"] / 1000.0
    df["cool_thermal_kw"] = df["cool_thermal_w"] / 1000.0
    df["cool_elec_kw"] = df["cool_elec_w"] / 1000.0

    return _attach_derived_and_quality(
        df,
        source_name="Honda R&D Europe (1h Aggregated Telemetry)",
        pv_channel_present=True,
        chp_channel_present=True,
        cooling_channel_present=True,
        duplicates_removed=duplicates_removed,
        cooling_unmatched_rows=cooling_unmatched_rows,
    )


def _resolve_nearest_row(df: pd.DataFrame, timestamp_str: str) -> tuple[int, pd.Series, float]:
    ts = pd.to_datetime(timestamp_str, utc=True)
    deltas = (df["timestamp"] - ts).abs()
    idx = int(deltas.idxmin())
    match_error_min = round(float(deltas.loc[idx].total_seconds() / 60.0), 2)
    return idx, df.loc[idx], match_error_min


def get_custom_window(df: pd.DataFrame, target_timestamp: str, window_hours: int = 48) -> pd.DataFrame:
    """Extracts a centered telemetry window around any arbitrary UTC timestamp."""
    center_ts = pd.to_datetime(target_timestamp, utc=True)
    half_win = pd.Timedelta(hours=window_hours // 2)
    sub = df[(df["timestamp"] >= center_ts - half_win) & (df["timestamp"] <= center_ts + half_win)].copy()
    sub["injected_excess_kw"] = 0.0
    sub["baseline_load_kw"] = sub["load_kw"]
    return sub.reset_index(drop=True)


def get_scenario_window(df: pd.DataFrame, preset_key: str) -> pd.DataFrame:
    preset = SCENARIO_PRESETS[preset_key]
    if preset_key == "preset_3":
        start_ts = pd.to_datetime(preset["window_start"], utc=True)
        end_ts = pd.to_datetime(preset["window_end"], utc=True)
        sub = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)].copy()
        excess_kw = float(preset["synthetic_excess_kw"])
        daytime_mask = (sub["timestamp"].dt.hour >= 8) & (sub["timestamp"].dt.hour <= 18)
        sub["injected_excess_kw"] = np.where(daytime_mask, excess_kw, 0.0)
        sub["baseline_load_kw"] = sub["load_kw"]
        sub["load_kw"] = sub["load_kw"] + sub["injected_excess_kw"]
        sub["grid_kw"] = sub["grid_kw"] + sub["injected_excess_kw"]
        sub["other_load_kw"] = sub["other_load_kw"] + sub["injected_excess_kw"]
        return sub.reset_index(drop=True)

    return get_custom_window(df, preset["target_timestamp"], preset["window_hours"])


def scan_top_anomalies(df: pd.DataFrame) -> List[Dict[str, str]]:
    """
    Deterministically scans telemetry to surface candidate high-severity events
    across 3 physical categories so judges can audit incidents live.
    """
    results: List[Dict[str, str]] = []
    dq = get_dataset_quality_report(df)
    has_gen = dq.get("load_derivation_mode") == "TRUE_FACILITY_LOAD_COMPUTED"

    # 1. Top Grid Spikes with low True Load delta (Suspected PV Drops) — only if PV/CHP present
    if has_gen:
        pv_traps = (
            df[(df["grid_delta_kw"] > 220) & (df["load_delta_kw"].abs() < 30)]
            .nlargest(4, "grid_delta_kw")
        )
        for _, r in pv_traps.iterrows():
            ts_str = str(r["timestamp"])
            results.append({
                "label": f"[GRID TRAP] {ts_str[:16]} UTC | Grid {r['grid_delta_kw']:+.1f} kW vs Load {r['load_delta_kw']:+.1f} kW",
                "timestamp": ts_str,
                "prompt": f"Investigate the {r['grid_delta_kw']:+.1f} kW grid import jump at {ts_str}. Is this a real facility load surge or a PV drop?",
            })

    # 2. Top Severe COP Inconsistencies
    cop_faults = df[df["apparent_cop"] > 15.0].nlargest(4, "apparent_cop")
    for _, r in cop_faults.iterrows():
        ts_str = str(r["timestamp"])
        results.append({
            "label": f"[COP INCONSISTENCY] {ts_str[:16]} UTC | Thermal {r['cool_thermal_kw']:.1f} kW | COP = {r['apparent_cop']:.1f}",
            "timestamp": ts_str,
            "prompt": f"Investigate the extreme Apparent COP ({r['apparent_cop']:.1f}) at {ts_str}. Evaluate measurement inconsistency and differential causes.",
        })

    # 3. Top Genuine Facility Load Surges (or Net Grid Surges if PV/CHP missing)
    surge_label = "LOAD SURGE" if has_gen else "NET GRID SURGE"
    load_surges = df[df["load_delta_kw"] > 180].nlargest(4, "load_delta_kw")
    for _, r in load_surges.iterrows():
        ts_str = str(r["timestamp"])
        results.append({
            "label": f"[{surge_label}] {ts_str[:16]} UTC | Delta {r['load_delta_kw']:+.1f} kW (Total {r['load_kw']:.1f} kW)",
            "timestamp": ts_str,
            "prompt": f"Investigate the +{r['load_delta_kw']:.1f} kW shift at {ts_str}. Check data quality, PV/CHP availability, and sub-metering observability limits.",
        })

    if not results and len(df) > 0:
        valid_deltas = df["grid_delta_kw"].dropna()
        peak_idx = int(valid_deltas.abs().idxmax()) if len(valid_deltas) > 0 else 0
        r = df.loc[peak_idx]
        ts_str = str(r["timestamp"])
        gd = _safe_round(r["grid_delta_kw"], 1)
        gd_str = f"{gd:+.1f} kW" if gd is not None else "N/A"
        results.append({
            "label": f"[PEAK EVENT] {ts_str[:16]} UTC | Grid Delta {gd_str} | Grid {r['grid_kw']:.1f} kW",
            "timestamp": ts_str,
            "prompt": f"Perform a full forensic power balance, data-quality, and cooling audit at {ts_str}.",
        })

    return results


def compute_evidence_e01_power_balance(df: pd.DataFrame, timestamp_str: str) -> Dict[str, Any]:
    idx, row, match_error_min = _resolve_nearest_row(df, timestamp_str)
    prev_row = df.loc[idx - 1] if idx > 0 else None
    dq = get_dataset_quality_report(df)

    load_mode = dq.get("load_derivation_mode", "TRUE_FACILITY_LOAD_COMPUTED")
    nominal_dt = float(dq.get("nominal_interval_hours", 1.0))

    time_gap_hours: Optional[float] = None
    if prev_row is not None:
        time_gap_hours = round(float((row["timestamp"] - prev_row["timestamp"]).total_seconds() / 3600.0), 4)
    is_irregular_gap = bool(time_gap_hours is not None and abs(time_gap_hours - nominal_dt) > 0.05)

    grid_kw = _safe_round(row["grid_kw"])
    pv_kw = _safe_round(row["pv_kw"])
    chp_kw = _safe_round(row["chp_kw"])
    prev_grid_kw = _safe_round(prev_row["grid_kw"]) if prev_row is not None else None
    prev_pv_kw = _safe_round(prev_row["pv_kw"]) if prev_row is not None else None

    grid_jump_kw = (
        round(grid_kw - prev_grid_kw, 2)
        if (grid_kw is not None and prev_grid_kw is not None and not is_irregular_gap)
        else None
    )
    pv_jump_kw = (
        round(pv_kw - prev_pv_kw, 2)
        if (pv_kw is not None and prev_pv_kw is not None and not is_irregular_gap)
        else None
    )

    if load_mode == "TRUE_FACILITY_LOAD_COMPUTED":
        true_load_kw = _safe_round(row["load_kw"])
        prev_load_kw = _safe_round(prev_row["load_kw"]) if prev_row is not None else None
        load_jump_kw = (
            round(true_load_kw - prev_load_kw, 2)
            if (true_load_kw is not None and prev_load_kw is not None and not is_irregular_gap)
            else None
        )
        other_load_kw = _safe_round(row["other_load_kw"])
    else:
        true_load_kw = None
        prev_load_kw = None
        load_jump_kw = None
        other_load_kw = None

    if match_error_min > 30.0:
        driver = "TIMESTAMP_ALIGNMENT_EXCEEDED_TOLERANCE"
    elif is_irregular_gap:
        driver = "DATA_GAP_IRREGULAR_SAMPLING_INTERVAL"
    elif load_mode != "TRUE_FACILITY_LOAD_COMPUTED":
        driver = "TRUE_LOAD_UNOBSERVABLE_MISSING_PV_CHP"
    elif grid_jump_kw is None or load_jump_kw is None:
        driver = "INSUFFICIENT_ADJACENT_TELEMETRY"
    elif (
        pv_jump_kw is not None
        and abs(grid_jump_kw) > 100.0
        and abs(load_jump_kw) < 25.0
        and abs(pv_jump_kw) > 100.0
    ):
        driver = "SOLAR_PV_GENERATION_DROP_NOT_LOAD_SPIKE"
    elif abs(load_jump_kw) >= 50.0:
        driver = "TRUE_FACILITY_LOAD_SURGE"
    else:
        driver = "NORMAL_OPERATING_VARIATION"

    return {
        "evidence_id": "E01",
        "requested_timestamp_utc": str(pd.to_datetime(timestamp_str, utc=True)),
        "timestamp_utc": str(row["timestamp"]),
        "prior_timestamp_utc": str(prev_row["timestamp"]) if prev_row is not None else None,
        "timestamp_match_error_min": match_error_min,
        "time_gap_hours": time_gap_hours,
        "is_irregular_gap": is_irregular_gap,
        "load_derivation_mode": load_mode,
        "sign_convention": SIGN_CONVENTION,
        "grid_kw": grid_kw,
        "prior_grid_kw": prev_grid_kw,
        "grid_1h_delta_kw": grid_jump_kw,
        "pv_kw": pv_kw,
        "prior_pv_kw": prev_pv_kw,
        "pv_1h_delta_kw": pv_jump_kw,
        "chp_kw": chp_kw,
        "true_facility_load_kw": true_load_kw,
        "prior_facility_load_kw": prev_load_kw,
        "facility_load_1h_delta_kw": load_jump_kw,
        "non_cooling_load_kw": other_load_kw,
        "physics_verdict": driver,
    }


def compute_evidence_e02_cooling_weather(df: pd.DataFrame, timestamp_str: str) -> Dict[str, Any]:
    idx, row, match_error_min = _resolve_nearest_row(df, timestamp_str)
    prev_row = df.loc[idx - 1] if idx > 0 else None
    dq = get_dataset_quality_report(df)
    nominal_dt = float(dq.get("nominal_interval_hours", 1.0))

    time_gap_hours: Optional[float] = None
    if prev_row is not None:
        time_gap_hours = round(float((row["timestamp"] - prev_row["timestamp"]).total_seconds() / 3600.0), 4)
    is_irregular_gap = bool(time_gap_hours is not None and abs(time_gap_hours - nominal_dt) > 0.05)

    cool_therm = _safe_round(row["cool_thermal_kw"])
    cool_elec = _safe_round(row["cool_elec_kw"])
    prev_cool_therm = _safe_round(prev_row["cool_thermal_kw"]) if prev_row is not None else None
    prev_cool_elec = _safe_round(prev_row["cool_elec_kw"]) if prev_row is not None else None

    cool_therm_delta = (
        round(cool_therm - prev_cool_therm, 2)
        if (cool_therm is not None and prev_cool_therm is not None and not is_irregular_gap)
        else None
    )
    cool_elec_delta = (
        round(cool_elec - prev_cool_elec, 2)
        if (cool_elec is not None and prev_cool_elec is not None and not is_irregular_gap)
        else None
    )

    cop_rounded = _safe_round(row["apparent_cop"])
    temp_c = _safe_round(row["temp_c"])
    solar_wm2 = _safe_round(row["solar_irradiance"])

    # Strictly consistent, non-overlapping COP classification bands
    differential_causes: List[str] = []
    observability_limitation: Optional[str] = None

    if cool_therm is None or cool_elec is None:
        thermo_status = "MISSING_COOLING_TELEMETRY"
        observability_limitation = "Thermal or compressor electrical channel is missing at this interval."
        differential_causes = ["Missing thermal or electrical measurement in dataset."]
    elif cool_elec <= 1.0:
        thermo_status = "CHILLER_IDLE_OR_LOW_ELECTRIC_LOAD"
        observability_limitation = "Compressor electric power <= 1.0 kW; COP ratio is ill-conditioned."
        differential_causes = ["Chiller idle or minimal auxiliary standby load."]
    elif abs(cool_therm) < 1e-6:
        thermo_status = "ZERO_THERMAL_WITH_ACTIVE_ELECTRIC_UNRESOLVED"
        observability_limitation = (
            "Aggregated 1h telemetry cannot distinguish confirmed zero cooling output (with standby/auxiliary "
            "electrical draw) from missing, zero-filled, or low-flow-clipped thermal measurements."
        )
        differential_causes = [
            "Confirmed zero thermal output with active standby/auxiliary draw (pumps, controls, or crankcase heaters).",
            "Missing, zero-filled, or invalid thermal measurement indistinguishable from true zero in 1h data.",
            "Possible thermal flow-meter deadband, low-flow cutoff, or logging dropout.",
            "Insufficient evidence to confirm either a sensor fault or mechanical chiller failure.",
        ]
    elif cop_rounded is None:
        thermo_status = "INSUFFICIENT_EVIDENCE"
        observability_limitation = "Apparent COP could not be computed from available telemetry."
    elif cop_rounded < 0.0 or cop_rounded > 15.0:
        thermo_status = "THERMODYNAMIC_MEASUREMENT_INCONSISTENCY"
        differential_causes = [
            "Thermal BTU/flow-meter or delta-T RTD calibration/scaling fault.",
            "Unit conversion mismatch (e.g., W vs. kW register scaling).",
            "Meter boundary mismatch (thermal loop includes chillers omitted from cool_elec).",
            "Timestamp desynchronization between thermal and electrical loggers.",
        ]
    elif 2.5 <= cop_rounded <= 6.0:
        thermo_status = "WITHIN_EXPECTED_REFERENCE_RANGE"
    elif (1.5 <= cop_rounded < 2.5) or (6.0 < cop_rounded <= 8.0):
        thermo_status = "WARNING_OUTSIDE_REFERENCE_RANGE"
        differential_causes = [
            "Part-load operation, low ambient condenser lift, or free-cooling assist.",
            "Early fouling, refrigerant charge drift, or minor meter calibration offset.",
        ]
    else:
        # 0.0 < COP < 1.5 OR 8.0 < COP <= 15.0
        thermo_status = "PHYSICALLY_SUSPICIOUS_ANOMALY"
        differential_causes = [
            "Possible sensor drift, scaling offset, or auxiliary load exclusion.",
            "Severe chiller inefficiency or abnormal operating mode (if COP < 1.5).",
        ]

    return {
        "evidence_id": "E02",
        "requested_timestamp_utc": str(pd.to_datetime(timestamp_str, utc=True)),
        "timestamp_utc": str(row["timestamp"]),
        "timestamp_match_error_min": match_error_min,
        "time_gap_hours": time_gap_hours,
        "is_irregular_gap": is_irregular_gap,
        "cool_thermal_kw": cool_therm,
        "prior_cool_thermal_kw": prev_cool_therm,
        "cool_thermal_1h_delta_kw": cool_therm_delta,
        "cool_elec_kw": cool_elec,
        "prior_cool_elec_kw": prev_cool_elec,
        "cool_elec_1h_delta_kw": cool_elec_delta,
        "apparent_cop": cop_rounded,
        "cop_classification_bands": COP_CLASSIFICATION_BANDS,
        "ambient_temp_c": temp_c,
        "solar_irradiance_wm2": solar_wm2,
        "is_nighttime": bool(solar_wm2 is not None and solar_wm2 <= 1.0),
        "thermodynamic_verdict": thermo_status,
        "observability_limitation": observability_limitation,
        "differential_causes": differential_causes,
    }


def compute_evidence_e04_counterfactual(
    df: pd.DataFrame,
    reduction_pct: float = 80.0,
    tariff_usd_per_kwh: float = 0.15,
    window_start: str = "2023-07-10 00:00:00+00:00",
    window_end: str = "2023-07-16 23:00:00+00:00",
    excess_kw_per_active_hour: float = 120.0,
) -> Dict[str, Any]:
    reduction_pct = float(np.clip(reduction_pct, 0.0, 100.0))
    fraction = reduction_pct / 100.0

    start_ts = pd.to_datetime(window_start, utc=True)
    end_ts = pd.to_datetime(window_end, utc=True)
    sub = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)].copy()

    # Integrate power * actual interval duration (hours), never blindly treating kW as kWh
    dq = get_dataset_quality_report(df)
    nominal_dt = float(dq.get("nominal_interval_hours", 1.0))
    dt_series = sub["timestamp"].diff().dt.total_seconds() / 3600.0
    irregular_gaps_in_window = int((dt_series.dropna() - nominal_dt).abs().gt(0.05).sum())
    interval_hours = dt_series.fillna(nominal_dt).clip(upper=nominal_dt)

    daytime_mask = (sub["timestamp"].dt.hour >= 8) & (sub["timestamp"].dt.hour <= 18)
    active_intervals = int(daytime_mask.sum())
    active_duration_hours = round(float(interval_hours[daytime_mask].sum()), 2)

    total_excess_kwh = round(active_duration_hours * excess_kw_per_active_hour, 2)
    avoided_kwh = round(total_excess_kwh * fraction, 2)
    peak_kw_shaved = round(excess_kw_per_active_hour * fraction, 2)
    usd_saved = round(avoided_kwh * float(tariff_usd_per_kwh), 2)

    baseline_total_kwh = round(float((sub["load_kw"].fillna(0.0) * interval_hours).sum()), 2)
    anomalous_total_kwh = round(baseline_total_kwh + total_excess_kwh, 2)
    post_intervention_total_kwh = round(anomalous_total_kwh - avoided_kwh, 2)

    return {
        "evidence_id": "E04",
        "scenario_type": "SIMULATED_CONTROLLED_INJECTION",
        "simulation_disclosure": (
            "Controlled synthetic +120.0 kW daytime fault injection layered onto the clean Honda "
            "2023-07 reference week for counterfactual verification (not an organic facility fault)."
        ),
        "window_start_utc": str(start_ts),
        "window_end_utc": str(end_ts),
        "total_hours_evaluated": int(len(sub)),
        "irregular_gaps_in_window": irregular_gaps_in_window,
        "nominal_interval_hours": nominal_dt,
        "excess_active_hours": active_intervals,
        "excess_active_duration_hours": active_duration_hours,
        "injected_excess_rate_kw": excess_kw_per_active_hour,
        "total_excess_energy_kwh": total_excess_kwh,
        "reduction_target_pct": reduction_pct,
        "tariff_usd_per_kwh": float(tariff_usd_per_kwh),
        "avoided_energy_kwh": avoided_kwh,
        "peak_demand_shaved_kw": peak_kw_shaved,
        "estimated_usd_saved": usd_saved,
        "baseline_weekly_kwh": baseline_total_kwh,
        "anomalous_weekly_kwh": anomalous_total_kwh,
        "post_intervention_weekly_kwh": post_intervention_total_kwh,
    }


def parse_uploaded_facility_csv(file_obj) -> pd.DataFrame:
    """
    Parses a user-uploaded facility telemetry CSV into the standard WattTrace physics schema.
    Required columns: timestamp, grid_kw.
    Optional columns: pv_kw, chp_kw, cool_thermal_kw, cool_elec_kw, temp_c, solar_irradiance.
    Missing optional channels are kept as NaN (NEVER silently substituted with 0.0).
    Sign convention: grid_kw > 0 for import; pv_kw and chp_kw < 0 when generating.
    """
    raw = pd.read_csv(file_obj)
    raw.columns = [c.strip().lower() for c in raw.columns]

    if "timestamp" not in raw.columns or "grid_kw" not in raw.columns:
        raise ValueError("Uploaded CSV must include at least 'timestamp' and 'grid_kw' columns.")

    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    before_dedup = len(df)
    df = df.drop_duplicates(subset=["timestamp"], keep="first")
    duplicates_removed = before_dedup - len(df)

    pv_present = "pv_kw" in df.columns
    chp_present = "chp_kw" in df.columns
    cooling_present = ("cool_thermal_kw" in df.columns) and ("cool_elec_kw" in df.columns)

    df["grid_kw"] = pd.to_numeric(df["grid_kw"], errors="coerce")

    for col in ("pv_kw", "chp_kw", "cool_thermal_kw", "cool_elec_kw", "temp_c", "solar_irradiance"):
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return _attach_derived_and_quality(
        df,
        source_name="Uploaded Custom Facility CSV",
        pv_channel_present=pv_present,
        chp_channel_present=chp_present,
        cooling_channel_present=cooling_present,
        duplicates_removed=duplicates_removed,
        cooling_unmatched_rows=int(df["cool_thermal_kw"].isna().sum()),
    )


def get_sample_csv_bytes() -> bytes:
    """
    Returns a 24-hour industrial sample CSV template with explicit sign convention
    (pv_kw < 0 when generating) and built-in PV drop (12:00) & COP inconsistency (21:00).
    """
    hours = pd.date_range("2025-06-15 00:00:00+00:00", periods=24, freq="h")
    rows = []
    for i, ts in enumerate(hours):
        pv = -180.0 if 8 <= i <= 16 else 0.0
        if i == 12:
            pv = -5.0  # Sudden solar inverter drop
        true_load = 240.0 + (20.0 if 8 <= i <= 17 else 0.0)
        grid = true_load + pv  # Because PV generation is negative
        cool_elec = 35.0
        cool_therm = 1200.0 if i == 21 else 140.0  # Nighttime severe COP inconsistency at 21:00
        rows.append(
            {
                "timestamp": ts.isoformat(),
                "grid_kw": round(grid, 2),
                "pv_kw": round(pv, 2),
                "chp_kw": 0.0,
                "cool_thermal_kw": round(cool_therm, 2),
                "cool_elec_kw": round(cool_elec, 2),
                "temp_c": round(24.0 if 10 <= i <= 16 else 18.5, 1),
                "solar_irradiance": 680.0 if 9 <= i <= 15 else 0.0,
            }
        )
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
