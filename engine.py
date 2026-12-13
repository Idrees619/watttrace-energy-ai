import os
from typing import Any, Dict, List
import numpy as np
import pandas as pd

# Cloud-ready data directory: checks ./data inside repo first, falls back to local Windows path
_REPO_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_LOCAL_DATA_DIR = r"C:\Users\admin\Downloads\reduced_data\reduced_data\1h"
DATA_DIR = _REPO_DATA_DIR if os.path.exists(os.path.join(_REPO_DATA_DIR, "electricity_P.csv.gz")) else _LOCAL_DATA_DIR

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
        "title": "2. Sensor vs. Physical Fault",
        "target_timestamp": "2023-09-19 19:00:00+00:00",
        "window_hours": 48,
        "inject_synthetic_excess": False,
        "default_prompt": (
            "Investigate the 23x thermal cooling surge (1,548 kW) at 2023-09-19 19:00 UTC. "
            "Is the industrial chiller failing mechanically, or is this a telemetry sensor fault?"
        ),
    },
    "preset_3": {
        "id": "preset_3",
        "title": "3. What-If Counterfactual Lab",
        "target_timestamp": "2023-07-13 12:00:00+00:00",
        "window_start": "2023-07-10 00:00:00+00:00",
        "window_end": "2023-07-16 23:00:00+00:00",
        "inject_synthetic_excess": True,
        "synthetic_excess_kw": 120.0,
        "default_prompt": (
            "We detected an anomalous +120 kW daytime excess load across the week of 2023-07-10 to 2023-07-17. "
            "Audit the baseline and simulate how much energy and USD we save if we eliminate 80% of this excess load."
        ),
    },
}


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

    for d in (df_elec, df_cool, df_weather):
        d["timestamp"] = pd.to_datetime(d["timestamp"], utc=True)

    df = pd.merge(
        df_elec[["timestamp", "grid_w", "pv_w", "chp_w"]],
        df_cool[["timestamp", "cool_thermal_w", "cool_elec_w"]],
        on="timestamp",
        how="inner",
    )
    df = pd.merge(
        df,
        df_weather[["timestamp", "solar_irradiance", "temp_c"]],
        on="timestamp",
        how="left",
    )

    mask = (df["timestamp"] >= "2020-01-01") & (df["timestamp"] < "2024-01-01")
    df = df.loc[mask].sort_values("timestamp").reset_index(drop=True)

    df["grid_kw"] = df["grid_w"] / 1000.0
    df["pv_kw"] = df["pv_w"] / 1000.0
    df["chp_kw"] = df["chp_w"] / 1000.0
    df["cool_thermal_kw"] = df["cool_thermal_w"] / 1000.0
    df["cool_elec_kw"] = df["cool_elec_w"] / 1000.0

    df["load_kw"] = df["grid_kw"] - df["pv_kw"] - df["chp_kw"]
    df["other_load_kw"] = df["load_kw"] - df["cool_elec_kw"]
    df["apparent_cop"] = np.where(df["cool_elec_kw"] > 1.0, df["cool_thermal_kw"] / df["cool_elec_kw"], np.nan)

    df["grid_delta_kw"] = df["grid_kw"].diff()
    df["load_delta_kw"] = df["load_kw"].diff()
    df["pv_delta_kw"] = df["pv_kw"].diff()
    df["cool_thermal_delta_kw"] = df["cool_thermal_kw"].diff()

    return df


def _resolve_nearest_row(df: pd.DataFrame, timestamp_str: str) -> tuple[int, pd.Series]:
    ts = pd.to_datetime(timestamp_str, utc=True)
    idx = int((df["timestamp"] - ts).abs().idxmin())
    return idx, df.loc[idx]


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
    Deterministically scans all 35,000+ hours to surface real high-severity events
    across 3 physical categories so judges can audit any incident live.
    """
    results: List[Dict[str, str]] = []

    # 1. Top Grid Spikes with low True Load delta (Suspected PV Drops)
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

    # 2. Top Impossible COP Sensor Faults
    cop_faults = df[df["apparent_cop"] > 15.0].nlargest(4, "apparent_cop")
    for _, r in cop_faults.iterrows():
        ts_str = str(r["timestamp"])
        results.append({
            "label": f"[COP FAULT] {ts_str[:16]} UTC | Thermal {r['cool_thermal_kw']:.1f} kW | COP = {r['apparent_cop']:.1f}",
            "timestamp": ts_str,
            "prompt": f"Investigate the extreme Apparent COP ({r['apparent_cop']:.1f}) at {ts_str}. Is the chiller failing or is this a thermal sensor fault?",
        })

    # 3. Top Genuine Facility Load Surges
    load_surges = df[df["load_delta_kw"] > 180].nlargest(4, "load_delta_kw")
    for _, r in load_surges.iterrows():
        ts_str = str(r["timestamp"])
        results.append({
            "label": f"[LOAD SURGE] {ts_str[:16]} UTC | True Load {r['load_delta_kw']:+.1f} kW (Total {r['load_kw']:.1f} kW)",
            "timestamp": ts_str,
            "prompt": f"Investigate the +{r['load_delta_kw']:.1f} kW true facility load surge at {ts_str}. Determine if HVAC or non-cooling systems drove it and note any sub-metering limits.",
        })
if not results and len(df) > 0:
        peak_idx = int(df["grid_delta_kw"].abs().idxmax())
        r = df.loc[peak_idx]
        ts_str = str(r["timestamp"])
        results.append({
            "label": f"[PEAK EVENT] {ts_str[:16]} UTC | Grid {r['grid_delta_kw']:+.1f} kW | Load {r['load_kw']:.1f} kW",
            "timestamp": ts_str,
            "prompt": f"Perform a full forensic power balance and cooling audit at {ts_str}.",
        })
    return results


def compute_evidence_e01_power_balance(df: pd.DataFrame, timestamp_str: str) -> Dict[str, Any]:
    idx, row = _resolve_nearest_row(df, timestamp_str)
    prev_row = df.loc[idx - 1] if idx > 0 else row

    grid_kw = round(float(row["grid_kw"]), 2)
    pv_kw = round(float(row["pv_kw"]), 2)
    chp_kw = round(float(row["chp_kw"]), 2)
    load_kw = round(float(row["load_kw"]), 2)
    other_load_kw = round(float(row["other_load_kw"]), 2)

    prev_grid_kw = round(float(prev_row["grid_kw"]), 2)
    prev_pv_kw = round(float(prev_row["pv_kw"]), 2)
    prev_load_kw = round(float(prev_row["load_kw"]), 2)

    grid_jump_kw = round(grid_kw - prev_grid_kw, 2)
    pv_jump_kw = round(pv_kw - prev_pv_kw, 2)
    load_jump_kw = round(load_kw - prev_load_kw, 2)

    if abs(grid_jump_kw) > 100.0 and abs(load_jump_kw) < 25.0 and abs(pv_jump_kw) > 100.0:
        driver = "SOLAR_PV_GENERATION_DROP_NOT_LOAD_SPIKE"
    elif abs(load_jump_kw) >= 50.0:
        driver = "TRUE_FACILITY_LOAD_SURGE"
    else:
        driver = "NORMAL_OPERATING_VARIATION"

    return {
        "evidence_id": "E01",
        "timestamp_utc": str(row["timestamp"]),
        "prior_timestamp_utc": str(prev_row["timestamp"]),
        "grid_kw": grid_kw,
        "prior_grid_kw": prev_grid_kw,
        "grid_1h_delta_kw": grid_jump_kw,
        "pv_kw": pv_kw,
        "prior_pv_kw": prev_pv_kw,
        "pv_1h_delta_kw": pv_jump_kw,
        "chp_kw": chp_kw,
        "true_facility_load_kw": load_kw,
        "prior_facility_load_kw": prev_load_kw,
        "facility_load_1h_delta_kw": load_jump_kw,
        "non_cooling_load_kw": other_load_kw,
        "physics_verdict": driver,
    }


def compute_evidence_e02_cooling_weather(df: pd.DataFrame, timestamp_str: str) -> Dict[str, Any]:
    idx, row = _resolve_nearest_row(df, timestamp_str)
    prev_row = df.loc[idx - 1] if idx > 0 else row

    cool_therm = round(float(row["cool_thermal_kw"]), 2)
    cool_elec = round(float(row["cool_elec_kw"]), 2)
    prev_cool_therm = round(float(prev_row["cool_thermal_kw"]), 2)
    prev_cool_elec = round(float(prev_row["cool_elec_kw"]), 2)

    cop_val = float(row["apparent_cop"]) if pd.notna(row["apparent_cop"]) else None
    cop_rounded = round(cop_val, 2) if cop_val is not None else None

    temp_c = round(float(row["temp_c"]), 2) if pd.notna(row["temp_c"]) else None
    solar_wm2 = round(float(row["solar_irradiance"]), 2) if pd.notna(row["solar_irradiance"]) else None

    if cop_rounded is not None and cop_rounded > 15.0:
        thermo_status = "THERMODYNAMICALLY_IMPOSSIBLE_COP_SENSOR_FAULT"
    elif cop_rounded is not None and (cop_rounded < 1.5 or cop_rounded > 8.0):
        thermo_status = "OUT_OF_NOMINAL_CHILLER_COP_RANGE"
    else:
        thermo_status = "WITHIN_NORMAL_THERMODYNAMIC_BOUNDS"

    return {
        "evidence_id": "E02",
        "timestamp_utc": str(row["timestamp"]),
        "cool_thermal_kw": cool_therm,
        "prior_cool_thermal_kw": prev_cool_therm,
        "cool_thermal_1h_delta_kw": round(cool_therm - prev_cool_therm, 2),
        "cool_elec_kw": cool_elec,
        "prior_cool_elec_kw": prev_cool_elec,
        "cool_elec_1h_delta_kw": round(cool_elec - prev_cool_elec, 2),
        "apparent_cop": cop_rounded,
        "normal_cop_bounds": "2.5 - 6.0 (Critical Fault > 15.0)",
        "ambient_temp_c": temp_c,
        "solar_irradiance_wm2": solar_wm2,
        "is_nighttime": bool(solar_wm2 is not None and solar_wm2 <= 1.0),
        "thermodynamic_verdict": thermo_status,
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

    daytime_mask = (sub["timestamp"].dt.hour >= 8) & (sub["timestamp"].dt.hour <= 18)
    active_hours = int(daytime_mask.sum())

    total_excess_kwh = round(active_hours * excess_kw_per_active_hour, 2)
    avoided_kwh = round(total_excess_kwh * fraction, 2)
    peak_kw_shaved = round(excess_kw_per_active_hour * fraction, 2)
    usd_saved = round(avoided_kwh * float(tariff_usd_per_kwh), 2)

    baseline_total_kwh = round(float(sub["load_kw"].sum()), 2)
    anomalous_total_kwh = round(baseline_total_kwh + total_excess_kwh, 2)
    post_intervention_total_kwh = round(anomalous_total_kwh - avoided_kwh, 2)

    return {
        "evidence_id": "E04",
        "window_start_utc": str(start_ts),
        "window_end_utc": str(end_ts),
        "total_hours_evaluated": int(len(sub)),
        "excess_active_hours": active_hours,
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
    Required columns: timestamp, grid_kw. Optional: pv_kw, chp_kw, cool_thermal_kw, cool_elec_kw, temp_c, solar_irradiance.
    """
    raw = pd.read_csv(file_obj)
    raw.columns = [c.strip().lower() for c in raw.columns]

    if "timestamp" not in raw.columns or "grid_kw" not in raw.columns:
        raise ValueError("Uploaded CSV must include at least 'timestamp' and 'grid_kw' columns.")

    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)

    for col in ("pv_kw", "chp_kw", "cool_thermal_kw", "cool_elec_kw"):
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    for col in ("temp_c", "solar_irradiance"):
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["grid_kw"] = pd.to_numeric(df["grid_kw"], errors="coerce").fillna(0.0)
    df["load_kw"] = df["grid_kw"] - df["pv_kw"] - df["chp_kw"]
    df["other_load_kw"] = df["load_kw"] - df["cool_elec_kw"]
    df["apparent_cop"] = np.where(df["cool_elec_kw"] > 1.0, df["cool_thermal_kw"] / df["cool_elec_kw"], np.nan)

    df["grid_delta_kw"] = df["grid_kw"].diff().fillna(0.0)
    df["load_delta_kw"] = df["load_kw"].diff().fillna(0.0)
    df["pv_delta_kw"] = df["pv_kw"].diff().fillna(0.0)
    df["cool_thermal_delta_kw"] = df["cool_thermal_kw"].diff().fillna(0.0)

    return df


def get_sample_csv_bytes() -> bytes:
    """Returns a clean 24-hour industrial sample CSV template with a built-in PV drop & COP anomaly for testing."""
    hours = pd.date_range("2025-06-15 00:00:00+00:00", periods=24, freq="h")
    rows = []
    for i, ts in enumerate(hours):
        pv = -180.0 if 8 <= i <= 16 else 0.0
        if i == 12:
            pv = -5.0  # Sudden solar inverter drop
        true_load = 240.0 + (20.0 if 8 <= i <= 17 else 0.0)
        grid = true_load + pv  # Because PV is negative
        cool_elec = 35.0
        cool_therm = 1200.0 if i == 21 else 140.0  # Nighttime impossible COP sensor fault at 21:00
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
    
