# WattTrace — Autonomous Industrial Energy Forensics

WattTrace is an industrial energy-audit tool that separates real equipment
load changes from false utility alarms (for example, behind-the-meter solar PV
drops that look like grid import spikes) and flags physically implausible
meter readings, such as cooling COP values beyond thermodynamic bounds.

Every numeric claim is grounded in a deterministic Python physics engine with
evidence IDs (`[E01]`–`[E04]`); Google Gemini orchestrates the investigation
and explains the evidence, but never invents telemetry figures.

**Award:** 1st place, MLH × ISA Hack Day.
**Live demo:** https://watttrace-energy-ai-er6tctvqpj7vbjvmpd3sgz.streamlit.app/

## What it does

- **False grid-alarm isolation [E01]** — applies Kirchhoff's Current Law at
  the utility point of common coupling
  (`True Facility Load = Grid − PV − CHP`) to separate real surges from
  PV/CHP generation loss.
- **Thermodynamic COP & measurement auditing [E02]** — flags implausible
  readings and evaluates neutral differential hypotheses (sensor drift,
  unit scaling, meter-boundary mismatch, timestamp skew).
- **Physics-rule matching [E03]** — retrieves first-principles engineering
  references via embeddings, with non-certified disclosure.
- **What-if counterfactual lab [E04]** — clearly labelled synthetic
  benchmarks for curtailment targets (avoided kWh, peak kW shaved, USD saved).
- **Custom facility CSV upload**, meter-photo / utility-bill vision
  cross-check, and one-click audit export (JSON / Markdown).

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The Gemini API key is read server-side only, from Streamlit secrets
(`GEMINI_API_KEY` in `.streamlit/secrets.toml`) or the `GEMINI_API_KEY`
environment variable. The app never asks visitors for an API key. Without a
key, the deterministic physics engine still runs.

## Data source & citation

The bundled reference telemetry in `data/` is the hourly (1h) reduction of a
publicly released dataset from a Honda R&D Europe facility:

> "A Real-World Energy Management Dataset from a Smart Company Building",
> *Scientific Data* (2025). Paper DOI: `10.1038/s41597-025-05186-3`.
> Dataset (Dryad) DOI: `10.5061/dryad.73n5tb363`.

The dataset is distributed via Dryad under CC0 1.0. WattTrace is demonstrated
on this public dataset; this does not imply any partnership with, or
endorsement by, Honda. The journal article itself is licensed CC BY-NC-ND 4.0
and its text/figures are not reproduced here.

## Privacy

See [PRIVACY.md](PRIVACY.md). In short: uploaded CSVs are processed on the
app server for the session only and are not stored; Gemini investigations
receive numeric evidence summaries and your prompt, not your full CSV;
images submitted to the vision inspector are sent in full to Google Gemini
Vision, only after explicit consent in the UI.

## Licence

Proprietary — all rights reserved. See [LICENSE](LICENSE). This repository is
public for demonstration and evaluation only; no licence is granted to copy,
modify, redistribute, or commercially use the code without written permission
from the owner.
