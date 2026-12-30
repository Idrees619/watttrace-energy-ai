# WattTrace Privacy Notice

_Last updated: 2026-12-30_

## What WattTrace processes

- **Facility CSV uploads** are processed on the application server (Streamlit
  Cloud) for your session only. WattTrace does not store uploaded CSV files
  after the session ends, and does not sell or share them.
- **Gemini investigations:** when you run a forensic investigation, numeric
  evidence summaries (evidence IDs E01–E04), your investigation prompt, and
  the tariff you entered are sent to Google Gemini to produce the narrative
  report. Your full CSV file is **not** sent to Google.
- **Vision inspector:** images (meter photos, charts, utility bills) that you
  submit are sent **in full** to Google Gemini Vision, and only after you tick
  the explicit consent box in the interface. Redact account numbers and other
  sensitive details before uploading.

## What WattTrace does not do

- It never asks you for an API key, password, or credentials.
- It does not set advertising trackers.
- It does not retain uploaded files beyond the session. The hosting platform
  (Streamlit Cloud) and Google may process data under their own privacy
  policies and retention rules.

## Your responsibility

Only upload data you are authorised to share. For a confidential facility
audit, contact the owner to arrange a private engagement instead of using the
public demo.

## Contact

Edris Shamsulhaq — via the repository owner profile on GitHub
(https://github.com/Idrees619).
