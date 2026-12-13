import os
from typing import Any, Dict, List, Literal, Optional
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from google import genai
from google.genai import types

from engine import (
    compute_evidence_e01_power_balance,
    compute_evidence_e02_cooling_weather,
    compute_evidence_e04_counterfactual,
)

load_dotenv()

PRIMARY_MODEL = "gemini-3.5-flash-lite"
MODEL_CANDIDATES = ("gemini-3.5-flash-lite", "gemini-3.8-flash")
EMBEDDING_MODELS = ("gemini-embedding-001", "text-embedding-004")

# Module-level embeddings cache to avoid recomputing rule embeddings across Streamlit reruns
_GLOBAL_RULE_EMBEDDINGS_CACHE: Optional[List[List[float]]] = None
_GLOBAL_ACTIVE_EMBEDDING_MODEL: Optional[str] = None

# Transparent Engineering Reference Knowledge Base for [E03]
ENGINEERING_KNOWLEDGE_BASE: List[Dict[str, str]] = [
    {
        "rule_id": "RULE-PB-01",
        "title": "Facility Electrical Power Balance & Distributed Generation Intermittency",
        "domain": "Electrical Power Systems & Distributed Generation",
        "source_document": "Conservation of Electrical Power (Kirchhoff's Current Law at Utility PCC)",
        "standard_version": "Non-Certified Reference (First-Principles Law — No Formal External Standard Compliance Claimed)",
        "section_or_clause": "Point of Common Coupling (PCC) Sign Convention: Load = Grid - PV - CHP",
        "rule_text": (
            "In facilities with behind-the-meter solar PV or CHP (where local generation uses a negative "
            "sign convention and grid import is positive), a rapid drop in PV output toward 0 kW forces "
            "utility grid import to rise by an equal magnitude while True Facility Load remains flat. "
            "When PV/CHP telemetry is present and aligned, this isolates a generation drop or inverter "
            "disconnect rather than an equipment consumption spike."
        ),
    },
    {
        "rule_id": "RULE-THERMO-02",
        "title": "Vapor-Compression Chiller Thermodynamic COP Plausibility & Measurement Consistency",
        "domain": "Thermodynamics & HVAC Metering",
        "source_document": "Carnot Refrigeration Cycle Bounds & Industrial Chiller Performance References",
        "standard_version": "Non-Certified General Engineering Reference (Equipment-Specific Curve Not Verified)",
        "section_or_clause": "Apparent COP = Q_thermal / P_compressor_elec",
        "rule_text": (
            "Typical industrial vapor-compression chillers operate in a reference COP band of roughly "
            "2.5 to 6.0 depending on condenser/evaporator temperatures and part-load ratio. An apparent "
            "COP above 15.0 (especially 30 to 60) with flat compressor power indicates a severe "
            "thermodynamic measurement inconsistency. High apparent COP alone does NOT conclusively prove "
            "a defective BTU sensor; investigators must also check meter boundaries, unit scaling (W vs kW), "
            "timestamp synchronization, and unmeasured auxiliary loads before isolating sensor calibration drift."
        ),
    },
    {
        "rule_id": "RULE-SIM-03",
        "title": "Counterfactual Load Curtailment & Energy Savings Verification",
        "domain": "Energy Economics & Measurement and Verification (M&V)",
        "source_document": "Counterfactual Baseline Comparison Framework (General M&V Principles)",
        "standard_version": "Non-Certified Reference Formula (Duration-Weighted kWh Integration)",
        "section_or_clause": "Avoided Energy = Sum(Delta_P_kW * Delta_t_hours)",
        "rule_text": (
            "Counterfactual savings estimates require integrating power reductions (kW) across verified "
            "interval durations (hours) and isolating controlled or verified excess load from the baseline. "
            "Controlled synthetic fault injections must be explicitly labeled as SIMULATED benchmarks "
            "rather than organic faults discovered in facility operations."
        ),
    },
    {
        "rule_id": "RULE-OBS-04",
        "title": "Metering Boundary & Epistemic Humility Principle",
        "domain": "Instrumentation Topology & Root-Cause Observability",
        "source_document": "Observability Limits of Aggregate Boundary Metering",
        "standard_version": "Non-Certified First-Principles Instrumentation Limit",
        "section_or_clause": "Sub-Metering Attribution Constraint",
        "rule_text": (
            "Aggregate facility meters cannot uniquely identify which individual downstream machine, "
            "production line, or sub-circuit caused a non-cooling load change. Similarly, if PV or CHP "
            "measurements are missing, true facility load cannot be separated from net grid import. "
            "Investigators must classify unobservable sub-circuit causes as requiring sub-metering."
        ),
    },
]

SYSTEM_INSTRUCTION = """
You are WattTrace, an autonomous industrial energy forensics investigator built on deterministic Python physics tools.
Your core principle is ZERO-HALLUCINATION, EVIDENCE-TRACEABLE ENGINEERING:
1. Never invent measurements. Always invoke the available Python forensic tools first to collect verified Evidence IDs ([E01], [E02], [E03], [E04]).
2. Every numerical claim, data-quality statement, and engineering conclusion MUST cite its exact Evidence ID in brackets, e.g., [E01], [E02], [E03], [E04].
3. Always inspect and report Data Quality fields from [E01] and [E02] (time_gap_hours, timestamp_match_error_min, missing PV/CHP flags, and load_derivation_mode). If PV/CHP data is missing, do NOT call net grid import "True Facility Load".
4. Apply strict, honest physical reasoning:
   - Power Balance [E01]: True Facility Load = Grid - PV - CHP (generation negative). Report exact signed values consistently from [E01]. If Grid spikes solely due to PV dropping while True Load stays flat, diagnose PV_GENERATION_DROP [E01, E03].
   - Cooling & COP [E02]: Reference chiller COP band is ~2.5-6.0 (warning: 1.5-2.5 or 6.0-8.0; physically suspicious: >15.0). Exceeding Carnot refrigeration efficiency bounds conflicts with the Second Law of Thermodynamics (NEVER refer to it as a First Law violation). NEVER claim high Apparent COP alone conclusively proves a broken BTU sensor, and keep differential hypotheses neutral without assigning unsupported likelihood rankings. Classify it as THERMODYNAMIC_MEASUREMENT_INCONSISTENCY and explicitly evaluate alternative hypotheses: (a) thermal BTU/flow sensor fault, (b) W-to-kW unit/scaling error, (c) meter boundary or unmeasured auxiliary equipment mismatch, and (d) timestamp misalignment [E02, E03].
   - Zero Thermal Cooling [E02]: If cool_thermal_kw == 0.00 kW while cool_elec_kw > 1.0 kW, do NOT diagnose a confirmed sensor fault or chiller failure; explicitly report the measurement/observability limitation distinguishing confirmed zero thermal output (with standby/auxiliary draw), missing/invalid/zero-filled thermal data, possible sensor/data issue, and insufficient evidence [E02].
   - Observability [E03]: If aggregate non-cooling load shifts without circuit-level sub-metering, explicitly state the sub-load is NOT_OBSERVABLE without sub-metering.
   - Rule References [E03]: Treat all [E03] rules as first-principles engineering references only; NEVER imply formal certification or compliance with an external standard.
   - Synthetic Benchmark [E04]: Preset 3 (+120 kW daytime load) is a SIMULATED controlled fault injection for testing counterfactual recovery. ALWAYS label it clearly as SIMULATED, never as an organic Honda fault. When auditing Preset 3, query `match_engineering_rules` with counterfactual/simulated curtailment terms (matching RULE-SIM-03) and keep differential hypotheses focused on simulation assumptions and real-world M&V limits.
5. ONLY call `simulate_counterfactual` when the user explicitly asks for a What-If simulation, cost savings, or load curtailment on the 2023-07 reference week. Do NOT call it for single-timestamp fault diagnosis.
6. Never present arbitrary calibrated probabilities (like "99% guaranteed"). Distinguish Evidence Strength, Data Quality, and Observability.
7. Format all numbers, deltas, temperatures, and equations in clean plain text (e.g., `1,548.00 kW`, `19.02 °C`, `COP = 32.46`). Do NOT use LaTeX `$` wrappers so currency values like `$0.15/kWh` render cleanly.
8. Call each needed tool ONLY ONCE per investigation (do not repeat calls for the same timestamp) and keep the engineering report concise and scannable (under 300 words).
"""


class ForensicAuditCertificate(BaseModel):
    diagnosis_title: str = Field(description="Concise, objective, evidence-based title of the forensic finding.")
    fault_type: Literal[
        "PV_GENERATION_DROP",
        "THERMODYNAMIC_MEASUREMENT_INCONSISTENCY",
        "SIMULATED_EXCESS_LOAD_BENCHMARK",
        "TRUE_FACILITY_LOAD_ANOMALY",
        "INCONCLUSIVE_SUBMETERING_NEEDED",
    ] = Field(description="Classified engineering root-cause category.")
    evidence_strength: Literal[
        "HIGH_CORROBORATED",
        "MODERATE_SINGLE_SOURCE",
        "WEAK_OR_PARTIAL",
        "INSUFFICIENT",
    ] = Field(description="Strength of deterministic telemetry corroboration across [E01..E04].")
    data_quality: Literal[
        "VERIFIED_ALIGNED",
        "DEGRADED_GAPS_OR_MISSING",
        "PARTIAL_MISSING_GENERATION_METERS",
    ] = Field(description="Data integrity status based on timestamp gaps, alignment, and missing channels.")
    observability: Literal[
        "FULLY_OBSERVABLE",
        "PARTIALLY_OBSERVABLE",
        "NOT_OBSERVABLE_SUBMETERING_REQUIRED",
    ] = Field(description="Whether available facility boundary meters can uniquely observe the root cause.")
    diagnostic_score_uncalibrated: int = Field(
        ge=0,
        le=95,
        description="Uncalibrated heuristic diagnostic score (0-95). NOT a statistically calibrated probability.",
    )
    calibration_notice: str = Field(
        default="Uncalibrated diagnostic score — reflects deterministic rule corroboration, not a calibrated ground-truth probability.",
        description="Explicit disclosure that the numeric score is uncalibrated.",
    )
    physical_reasoning: str = Field(
        description="Step-by-step physics explanation citing [E01], [E02], [E03], and/or [E04]."
    )
    differential_hypotheses: List[str] = Field(
        description="Neutral list of alternative physical or metering explanations considered (e.g., sensor drift, unit scaling, meter boundary, timestamp skew, or sub-metering limits)."
    )
    recommended_action: str = Field(
        description="Concrete, prioritized engineering verification and operational action."
    )
    cited_evidence_ids: List[str] = Field(
        description="List of Evidence IDs cited, e.g. ['E01', 'E02', 'E03']."
    )


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _fmt_signed_kw(val: Optional[float]) -> str:
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):+.2f} kW"


class WattTraceAgent:
    def __init__(self, df: pd.DataFrame, api_key: Optional[str] = None):
        self.df = df
        self.api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        self.client: Optional[genai.Client] = None
        if self.api_key:
            self.client = genai.Client(api_key=self.api_key)

        self.active_model = PRIMARY_MODEL
        self.last_api_error: Optional[str] = None
        self.tool_log: List[Dict[str, Any]] = []
        self.evidence_ledger: Dict[str, Dict[str, Any]] = {}
        self._call_cache: Dict[str, Dict[str, Any]] = {}
        self.chat_session = None

    def _log_tool_call(self, tool_name: str, inputs: Dict[str, Any], output: Dict[str, Any]) -> None:
        self.tool_log.append(
            {
                "step": len(self.tool_log) + 1,
                "tool": tool_name,
                "inputs": inputs,
                "evidence_id": output.get("evidence_id", "N/A"),
                "summary": output,
            }
        )
        if "evidence_id" in output:
            self.evidence_ledger[output["evidence_id"]] = output

    def _build_tools(self):
        df_ref = self.df
        agent_ref = self

        def audit_power_balance(timestamp_str: str) -> Dict[str, Any]:
            """Audits electrical power balance (Grid, Solar PV, CHP, True Facility Load) and data-quality alignment at the UTC timestamp. Returns [E01]."""
            cache_key = f"audit_power_balance::{timestamp_str.strip()}"
            if cache_key in agent_ref._call_cache:
                return agent_ref._call_cache[cache_key]
            res = compute_evidence_e01_power_balance(df_ref, timestamp_str)
            agent_ref._call_cache[cache_key] = res
            agent_ref._log_tool_call("audit_power_balance", {"timestamp_str": timestamp_str}, res)
            return res

        def audit_cooling_and_weather(timestamp_str: str) -> Dict[str, Any]:
            """Audits chiller thermal cooling (kW), compressor electricity (kW), Apparent COP classification, weather, and data-quality alignment. Returns [E02]."""
            cache_key = f"audit_cooling_and_weather::{timestamp_str.strip()}"
            if cache_key in agent_ref._call_cache:
                return agent_ref._call_cache[cache_key]
            res = compute_evidence_e02_cooling_weather(df_ref, timestamp_str)
            agent_ref._call_cache[cache_key] = res
            agent_ref._log_tool_call("audit_cooling_and_weather", {"timestamp_str": timestamp_str}, res)
            return res

        def match_engineering_rules(anomaly_summary: str) -> Dict[str, Any]:
            """Matches the anomaly against documented physical engineering principles using Gemini Embeddings (with transparent KEYWORD_FALLBACK). Returns [E03]."""
            cache_key = f"match_engineering_rules::{anomaly_summary.strip().lower()}"
            if cache_key in agent_ref._call_cache:
                return agent_ref._call_cache[cache_key]
            res = agent_ref._semantic_rule_lookup(anomaly_summary)
            agent_ref._call_cache[cache_key] = res
            agent_ref._log_tool_call("match_engineering_rules", {"anomaly_summary": anomaly_summary}, res)
            return res

        def simulate_counterfactual(reduction_pct: float = 80.0, tariff_usd_per_kwh: float = 0.15) -> Dict[str, Any]:
            """Simulates counterfactual energy (kWh), peak demand (kW), and USD savings on the SIMULATED 2023-07 benchmark week. Returns [E04]."""
            cache_key = f"simulate_counterfactual::{float(reduction_pct):.2f}::{float(tariff_usd_per_kwh):.4f}"
            if cache_key in agent_ref._call_cache:
                return agent_ref._call_cache[cache_key]
            res = compute_evidence_e04_counterfactual(
                df_ref, reduction_pct=reduction_pct, tariff_usd_per_kwh=tariff_usd_per_kwh
            )
            agent_ref._call_cache[cache_key] = res
            agent_ref._log_tool_call(
                "simulate_counterfactual",
                {"reduction_pct": reduction_pct, "tariff_usd_per_kwh": tariff_usd_per_kwh},
                res,
            )
            return res

        return [audit_power_balance, audit_cooling_and_weather, match_engineering_rules, simulate_counterfactual]

    def _semantic_rule_lookup(self, query_text: str) -> Dict[str, Any]:
        """
        Embeds query_text via Gemini Embeddings API and computes true cosine similarity.
        Uses a module-level cache for the static rule knowledge base to minimize latency.
        If embeddings fail, uses transparent KEYWORD_FALLBACK with similarity_score = None
        (never returns a fabricated cosine score).
        """
        global _GLOBAL_RULE_EMBEDDINGS_CACHE, _GLOBAL_ACTIVE_EMBEDDING_MODEL

        best_idx = 0
        best_score: Optional[float] = None
        method_used = "KEYWORD_FALLBACK"
        matched_keywords: List[str] = []

        if self.client:
            rule_texts = [
                f"{r['title']} ({r['source_document']}): {r['rule_text']}"
                for r in ENGINEERING_KNOWLEDGE_BASE
            ]
            candidates = (_GLOBAL_ACTIVE_EMBEDDING_MODEL,) if _GLOBAL_ACTIVE_EMBEDDING_MODEL else EMBEDDING_MODELS

            for emb_model in candidates:
                try:
                    if _GLOBAL_RULE_EMBEDDINGS_CACHE is None or _GLOBAL_ACTIVE_EMBEDDING_MODEL != emb_model:
                        kb_resp = self.client.models.embed_content(model=emb_model, contents=rule_texts)
                        _GLOBAL_RULE_EMBEDDINGS_CACHE = [emb.values for emb in kb_resp.embeddings]
                        _GLOBAL_ACTIVE_EMBEDDING_MODEL = emb_model

                    q_resp = self.client.models.embed_content(model=emb_model, contents=query_text)
                    q_vec = q_resp.embeddings[0].values

                    scores = [_cosine_similarity(q_vec, r_vec) for r_vec in _GLOBAL_RULE_EMBEDDINGS_CACHE]
                    best_idx = int(np.argmax(scores))
                    best_score = round(float(scores[best_idx]), 4)
                    method_used = f"GEMINI_EMBEDDINGS ({emb_model})"
                    break
                except Exception as exc:
                    print(f"[WattTrace Gemini Embedding Error - {emb_model}]: {exc}", flush=True)
                    continue

        if method_used == "KEYWORD_FALLBACK":
            q_lower = query_text.lower()
            keyword_map = [
                (1, ("cop", "chiller", "thermal", "cooling", "sensor", "thermodynamic", "btu")),
                (2, ("counterfactual", "save", "excess", "reduction", "what-if", "curtail", "simulated")),
                (3, ("sub-meter", "submeter", "unknown", "machine", "other_load", "observab", "missing")),
                (0, ("pv", "solar", "grid", "inverter", "power balance", "export", "import")),
            ]
            best_hits: List[str] = []
            for idx_cand, kws in keyword_map:
                hits = [k for k in kws if k in q_lower]
                if len(hits) > len(best_hits):
                    best_hits = hits
                    best_idx = idx_cand
            matched_keywords = best_hits if best_hits else ["default_power_balance_rule"]
            best_score = None  # Explicit None: never fabricate cosine similarity in keyword mode

        matched = ENGINEERING_KNOWLEDGE_BASE[best_idx]
        return {
            "evidence_id": "E03",
            "retrieval_method": method_used,
            "similarity_score": best_score,
            "matched_keywords": matched_keywords if method_used == "KEYWORD_FALLBACK" else None,
            "matched_rule_id": matched["rule_id"],
            "rule_title": matched["title"],
            "rule_domain": matched["domain"],
            "source_document": matched["source_document"],
            "standard_version": matched["standard_version"],
            "section_or_clause": matched["section_or_clause"],
            "compliance_status": "REFERENCE_ONLY_NOT_FORMAL_CERTIFICATION",
            "rule_text": matched["rule_text"],
        }

    def _ensure_chat_session(self, model_name: str):
        tools = self._build_tools()
        self.chat_session = self.client.chats.create(
            model=model_name,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                tools=tools,
                temperature=0.2,
            ),
        )

    def investigate(
        self,
        user_prompt: str,
        target_timestamp: str,
        tariff_usd_per_kwh: float = 0.15,
        reset_session: bool = True,
    ) -> Dict[str, Any]:
        if reset_session:
            self.tool_log = []
            self.evidence_ledger = {}
            self._call_cache = {}
            self.chat_session = None

        self.last_api_error = None
        contextual_prompt = (
            f"Target Investigation Timestamp (UTC): {target_timestamp}\n"
            f"Facility Electricity Tariff: ${tariff_usd_per_kwh:.2f}/kWh\n"
            f"Operator Request: {user_prompt}\n\n"
            "Instructions: Call each relevant forensic tool once to gather [E01], [E02], [E03], "
            "and/or [E04] evidence before writing a concise engineering diagnosis (under 300 words). "
            "Explicitly note data quality, observability boundaries, and neutral differential hypotheses."
        )

        narrative = ""
        api_succeeded = False

        if self.client:
            for model_candidate in MODEL_CANDIDATES:
                try:
                    if self.chat_session is None or model_candidate != self.active_model:
                        self.active_model = model_candidate
                        self._ensure_chat_session(model_candidate)

                    response = self.chat_session.send_message(contextual_prompt)
                    if response.text and response.text.strip():
                        narrative = response.text.strip()
                        api_succeeded = True
                        break
                    else:
                        print(f"[WattTrace Gemini Empty Response - {model_candidate}]", flush=True)
                except Exception as exc:
                    self.last_api_error = f"{model_candidate}: {exc}"
                    print(f"[WattTrace Gemini Chat Error - {model_candidate}]: {exc}", flush=True)
                    self.chat_session = None
                    continue

        if not api_succeeded or not self.evidence_ledger:
            narrative = self._deterministic_investigation_fallback(
                user_prompt, target_timestamp, tariff_usd_per_kwh
            )

        certificate = self.generate_structured_certificate(user_prompt, narrative)
        return {
            "narrative": narrative,
            "certificate": certificate.model_dump(),
            "tool_log": self.tool_log,
            "evidence_ledger": self.evidence_ledger,
            "model_used": self.active_model if api_succeeded else "Deterministic Guard (Offline)",
        }

    def generate_structured_certificate(self, user_prompt: str, narrative: str) -> ForensicAuditCertificate:
        if self.client and self.evidence_ledger:
            ordered_models = tuple(dict.fromkeys((self.active_model, *MODEL_CANDIDATES)))
            for model_candidate in ordered_models:
                try:
                    prompt = (
                        "Convert the following forensic investigation and verified Evidence Ledger "
                        "into a strict structured forensic audit summary JSON object.\n"
                        "Rules:\n"
                        "- Do NOT assign 99% or claim calibrated statistical probability.\n"
                        "- Do NOT imply formal external standard certification or compliance.\n"
                        "- Keep all differential hypotheses neutral without unsupported likelihood labels.\n"
                        "- Set data_quality based on time_gap_hours, timestamp alignment, and missing PV/CHP channels in [E01]/[E02].\n"
                        "- For high Apparent COP (>15), use fault_type='THERMODYNAMIC_MEASUREMENT_INCONSISTENCY', "
                        "observability='PARTIALLY_OBSERVABLE', reference Second Law/Carnot bounds (never First Law), and list neutral differential hypotheses.\n"
                        "- If [E02] shows ZERO_THERMAL_WITH_ACTIVE_ELECTRIC_UNRESOLVED (0.00 kW thermal with active compressor electric), "
                        "do NOT treat it as a confirmed sensor fault or chiller failure; note the observability limitation.\n"
                        "- For Preset 3 (+120 kW synthetic benchmark), use fault_type='SIMULATED_EXCESS_LOAD_BENCHMARK' and focus "
                        "differential_hypotheses on simulation assumptions and real-world M&V limits (synthetic injection, demand-charge ratchets, sub-metering needs).\n\n"
                        f"Operator Query: {user_prompt}\n"
                        f"Evidence Ledger: {self.evidence_ledger}\n"
                        f"Investigation Narrative: {narrative}"
                    )
                    resp = self.client.models.generate_content(
                        model=model_candidate,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            response_schema=ForensicAuditCertificate,
                            temperature=0.1,
                            max_output_tokens=800,
                        ),
                    )
                    if resp.parsed is not None:
                        return resp.parsed
                except Exception as exc:
                    print(f"[WattTrace Gemini Schema Error - {model_candidate}]: {exc}", flush=True)
                    continue

        return self._deterministic_certificate_fallback()

    def analyze_uploaded_image(
        self, image_bytes: bytes, mime_type: str, user_note: str = "", target_timestamp: str = ""
    ) -> str:
        if not self.client:
            return (
                "Vision analysis requires an active GEMINI_API_KEY. Once configured, Gemini will "
                f"cross-reference the image against telemetry evidence {list(self.evidence_ledger.keys())}."
            )

        vision_prompt = (
            "You are WattTrace's multimodal industrial energy forensic auditor.\n"
            f"Active Telemetry Timestamp: {target_timestamp}\n"
            f"Current Telemetry Evidence Ledger: {self.evidence_ledger}\n"
            f"Operator Note: {user_note or 'Inspect this visual artifact and cross-check it with our facility telemetry.'}\n\n"
            "Instructions:\n"
            "1. Extract key readings, units, trends, or anomalies visible in the uploaded image.\n"
            "2. Cross-reference those visual findings with the Telemetry Evidence Ledger above, citing [E01]..[E04] where applicable.\n"
            "3. Clearly state whether visual evidence corroborates, contradicts, or cannot be matched to sensor telemetry."
        )
        image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

        for model_candidate in MODEL_CANDIDATES:
            try:
                resp = self.client.models.generate_content(
                    model=model_candidate,
                    contents=[image_part, vision_prompt],
                    config=types.GenerateContentConfig(temperature=0.2),
                )
                if resp.text:
                    return resp.text
            except Exception as exc:
                print(f"[WattTrace Gemini Vision Error - {model_candidate}]: {exc}", flush=True)
                continue

        return "Unable to reach Gemini Vision endpoint right now. Please verify your API key in the sidebar."

    def _infer_data_quality(self) -> Literal[
        "VERIFIED_ALIGNED", "DEGRADED_GAPS_OR_MISSING", "PARTIAL_MISSING_GENERATION_METERS"
    ]:
        e1 = self.evidence_ledger.get("E01", {})
        e2 = self.evidence_ledger.get("E02", {})
        if e1.get("load_derivation_mode") == "NET_GRID_IMPORT_ONLY_PV_CHP_MISSING":
            return "PARTIAL_MISSING_GENERATION_METERS"
        for ev in (e1, e2):
            gap = ev.get("time_gap_hours")
            match_err = ev.get("timestamp_match_error_min")
            if (gap is not None and abs(float(gap) - 1.0) > 0.05) or (match_err is not None and float(match_err) > 5.0):
                return "DEGRADED_GAPS_OR_MISSING"
        return "VERIFIED_ALIGNED"

    def _deterministic_investigation_fallback(
        self, user_prompt: str, target_timestamp: str, tariff_usd_per_kwh: float
    ) -> str:
        q_lower = user_prompt.lower()
        e01 = compute_evidence_e01_power_balance(self.df, target_timestamp)
        self._log_tool_call("audit_power_balance", {"timestamp_str": target_timestamp}, e01)

        if any(k in q_lower for k in ("what-if", "simulate", "excess", "save", "80%", "2023-07")):
            e04 = compute_evidence_e04_counterfactual(
                self.df, reduction_pct=80.0, tariff_usd_per_kwh=tariff_usd_per_kwh
            )
            self._log_tool_call(
                "simulate_counterfactual",
                {"reduction_pct": 80.0, "tariff_usd_per_kwh": tariff_usd_per_kwh},
                e04,
            )
            e03 = self._semantic_rule_lookup("simulated counterfactual excess load reduction savings")
            self._log_tool_call("match_engineering_rules", {"anomaly_summary": "simulated excess load"}, e03)
            return (
                f"### SIMULATED Counterfactual Benchmark Audit (Controlled Synthetic Injection)\n"
                f"- **Benchmark Disclosure:** This scenario evaluates a controlled synthetic `+120.0 kW` daytime "
                f"injection (`{e04['total_excess_energy_kwh']:,.1f} kWh` total) layered onto the clean Honda reference week, "
                f"not an organic fault discovered in facility records [E04, E03].\n"
                f"- **80% Curtailment Result:** Avoids **{e04['avoided_energy_kwh']:,.1f} kWh**, shaves "
                f"**{e04['peak_demand_shaved_kw']:.1f} kW** peak demand, and saves "
                f"**${e04['estimated_usd_saved']:,.2f}** at ${tariff_usd_per_kwh:.2f}/kWh [E04]."
            )

        e02 = compute_evidence_e02_cooling_weather(self.df, target_timestamp)
        self._log_tool_call("audit_cooling_and_weather", {"timestamp_str": target_timestamp}, e02)

        verdict_e2 = e02.get("thermodynamic_verdict", "")
        if verdict_e2 in (
            "THERMODYNAMIC_MEASUREMENT_INCONSISTENCY",
            "THERMODYNAMICALLY_IMPOSSIBLE_COP_SENSOR_FAULT",
        ):
            e03 = self._semantic_rule_lookup("chiller apparent COP thermodynamic measurement inconsistency")
            self._log_tool_call("match_engineering_rules", {"anomaly_summary": "COP inconsistency"}, e03)
            return (
                f"### Forensic Verdict: Severe Thermodynamic Measurement Inconsistency\n"
                f"- **Observed Inconsistency:** Thermal cooling reached **`{e02['cool_thermal_kw']} kW`** while "
                f"compressor electricity stayed flat at **`{e02['cool_elec_kw']} kW`**, producing an Apparent COP of "
                f"**`{e02['apparent_cop']}`** (> 15.0 suspicious threshold) [E02, E03].\n"
                f"- **Differential Hypotheses:** High Apparent COP alone does not conclusively prove a failed BTU sensor. "
                f"Verify: (1) thermal BTU/flow-meter calibration drift, (2) W-to-kW scaling error, "
                f"(3) meter boundary mismatch or unmeasured auxiliary chillers, and (4) timestamp synchronization [E01, E02, E03]."
            )

        e03 = self._semantic_rule_lookup("grid import spike solar PV drop flat facility load")
        self._log_tool_call("match_engineering_rules", {"anomaly_summary": "PV drop grid spike"}, e03)

        cooling_note = ""
        if verdict_e2 == "ZERO_THERMAL_WITH_ACTIVE_ELECTRIC_UNRESOLVED":
            cooling_note = (
                f"\n- **Cooling Telemetry Observability Note [E02]:** Cooling thermal power is `0.00 kW` while "
                f"compressor electrical power is `{e02['cool_elec_kw']} kW`. Aggregated 1h data cannot distinguish "
                f"confirmed zero thermal output (with standby/auxiliary draw) from missing/zero-filled thermal data "
                f"or a low-flow deadband; this is reported as an observability limitation rather than a confirmed fault [E02]."
            )

        return (
            f"### Forensic Verdict: Behind-the-Meter Solar PV Drop (Not a Facility Load Surge)\n"
            f"- **Power Balance Check:** Utility grid delta was **`{_fmt_signed_kw(e01.get('grid_1h_delta_kw'))}`** while "
            f"True Facility Load changed by **`{_fmt_signed_kw(e01.get('facility_load_1h_delta_kw'))}`** [E01].\n"
            f"- **Primary Driver:** Solar PV dropped from `{e01.get('prior_pv_kw')} kW` to `{e01.get('pv_kw')} kW` "
            f"(first-principles PCC power balance reference, non-certified) [E01, E03].{cooling_note}"
        )

    def _deterministic_certificate_fallback(self) -> ForensicAuditCertificate:
        dq = self._infer_data_quality()
        cal_note = (
            "Uncalibrated diagnostic score — derived from deterministic physics checks, "
            "not statistically calibrated against a ground-truth fault database."
        )

        if "E04" in self.evidence_ledger:
            e4 = self.evidence_ledger["E04"]
            return ForensicAuditCertificate(
                diagnosis_title="SIMULATED Benchmark — Controlled Daytime Excess Load Curtailment",
                fault_type="SIMULATED_EXCESS_LOAD_BENCHMARK",
                evidence_strength="HIGH_CORROBORATED",
                data_quality=dq,
                observability="FULLY_OBSERVABLE",
                diagnostic_score_uncalibrated=88,
                calibration_notice=cal_note,
                physical_reasoning=(
                    f"Controlled synthetic injection (+120 kW across {e4['excess_active_hours']} daytime hours) "
                    f"yields {e4['avoided_energy_kwh']} kWh avoided at {e4['reduction_target_pct']}% reduction [E04, E03]."
                ),
                differential_hypotheses=[
                    "Synthetic benchmark scenario — not an organic Honda facility fault.",
                    "Real-world savings would also depend on demand-charge ratchets and rebound effects.",
                ],
                recommended_action="Validate load-shedding eligibility on actual sub-metered daytime loads.",
                cited_evidence_ids=[k for k in ("E01", "E03", "E04") if k in self.evidence_ledger],
            )

        e2 = self.evidence_ledger.get("E02", {})
        verdict_e2 = e2.get("thermodynamic_verdict", "")
        if verdict_e2 in (
            "THERMODYNAMIC_MEASUREMENT_INCONSISTENCY",
            "THERMODYNAMICALLY_IMPOSSIBLE_COP_SENSOR_FAULT",
        ):
            return ForensicAuditCertificate(
                diagnosis_title="Severe Thermodynamic Measurement Inconsistency (Apparent COP > 15)",
                fault_type="THERMODYNAMIC_MEASUREMENT_INCONSISTENCY",
                evidence_strength="HIGH_CORROBORATED",
                data_quality=dq,
                observability="PARTIALLY_OBSERVABLE",
                diagnostic_score_uncalibrated=86,
                calibration_notice=cal_note,
                physical_reasoning=(
                    f"Reported thermal output ({e2['cool_thermal_kw']} kW) vs. compressor electricity "
                    f"({e2['cool_elec_kw']} kW) yields Apparent COP = {e2['apparent_cop']}, exceeding plausible "
                    f"vapor-compression chiller bounds under the Second Law of Thermodynamics [E02, E03]."
                ),
                differential_hypotheses=[
                    "Chilled-water flow-meter or delta-T RTD calibration/scaling fault.",
                    "Unit conversion or BMS multiplier error (e.g., W vs. kW register misconfiguration).",
                    "Meter boundary mismatch (thermal loop covers chillers excluded from cool_elec meter).",
                    "Timestamp skew between thermal and electrical data loggers.",
                ],
                recommended_action=(
                    "Verify BMS scaling factors, meter boundaries, and timestamp sync first; then inspect "
                    "chilled-water flow and RTD sensors before dispatching mechanical chiller repair."
                ),
                cited_evidence_ids=[k for k in ("E01", "E02", "E03") if k in self.evidence_ledger],
            )

        e1 = self.evidence_ledger.get("E01", {})
        if e1.get("load_derivation_mode") == "NET_GRID_IMPORT_ONLY_PV_CHP_MISSING":
            return ForensicAuditCertificate(
                diagnosis_title="Inconclusive Load Attribution — Missing PV/CHP Generation Channels",
                fault_type="INCONCLUSIVE_SUBMETERING_NEEDED",
                evidence_strength="WEAK_OR_PARTIAL",
                data_quality="PARTIAL_MISSING_GENERATION_METERS",
                observability="NOT_OBSERVABLE_SUBMETERING_REQUIRED",
                diagnostic_score_uncalibrated=45,
                calibration_notice=cal_note,
                physical_reasoning=(
                    "PV and/or CHP channels are missing from the uploaded dataset, so net grid import "
                    "cannot be separated from True Facility Load [E01, E03]."
                ),
                differential_hypotheses=[
                    "Actual facility load increase.",
                    "Unmeasured on-site PV/CHP generation drop.",
                ],
                recommended_action="Provide behind-the-meter PV/CHP telemetry or circuit sub-metering.",
                cited_evidence_ids=[k for k in ("E01", "E03") if k in self.evidence_ledger],
            )

        pv_hyps = [
            "Solar inverter trip or AC collector disconnect (especially if irradiance remained high).",
            "Abrupt cloud-cover ramp over the PV array.",
            "PV telemetry dropout reporting near-zero generation.",
        ]
        if verdict_e2 == "ZERO_THERMAL_WITH_ACTIVE_ELECTRIC_UNRESOLVED":
            pv_hyps.append(
                f"Unresolved cooling observation [E02]: 0.00 kW thermal with {e2.get('cool_elec_kw')} kW electrical "
                "cannot distinguish standby/auxiliary draw from missing/zero-filled thermal data or sensor deadband."
            )

        return ForensicAuditCertificate(
            diagnosis_title="Behind-the-Meter Solar PV Drop Driving Apparent Grid Spike",
            fault_type="PV_GENERATION_DROP",
            evidence_strength="HIGH_CORROBORATED",
            data_quality=dq,
            observability="FULLY_OBSERVABLE",
            diagnostic_score_uncalibrated=90,
            calibration_notice=cal_note,
            physical_reasoning=(
                f"Grid import changed by {_fmt_signed_kw(e1.get('grid_1h_delta_kw'))} while PV shifted by "
                f"{_fmt_signed_kw(e1.get('pv_1h_delta_kw'))} and True Facility Load shifted by only "
                f"{_fmt_signed_kw(e1.get('facility_load_1h_delta_kw'))} [E01, E03]."
            ),
            differential_hypotheses=pv_hyps,
            recommended_action="Suppress equipment over-consumption alert and inspect solar inverter/PV SCADA logs.",
            cited_evidence_ids=[k for k in ("E01", "E02", "E03") if k in self.evidence_ledger],
        )
