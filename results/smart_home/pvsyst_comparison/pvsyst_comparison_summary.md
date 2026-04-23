# Smart Home PVsyst Benchmark Comparison

## Purpose
This comparison uses PVsyst as an **external realism benchmark** for PV generation assumptions in the simplified Python Smart Home model. It is not a one-to-one validation because the datasets and time horizons are different.

## PVsyst Reference System
- Location: Whitehall, United Kingdom
- Installed power: 10.24 kWp
- Orientation: fixed plane, tilt 20 deg, azimuth 0 deg
- Annual produced energy: 10,177 kWh/year
- Specific yield: 994 kWh/kWp/year
- Performance ratio (PR): 0.878

## Data Basis and Fair-Comparison Caveat
- Python Smart Home PV profile: synthetic summer 30-minute timeseries (July only).
- PVsyst profile: annual London system reference with hourly E_Grid totals.
- Therefore, this workflow is used for **profile-shape and magnitude benchmarking**, not exact numerical matching.

## Profile Comparison (Qualitative)
- Python average daily PV generation (dataset period): 27.08 kWh/day.
- PVsyst average daily E_Grid from annual totals: 27.88 kWh/day.
- PVsyst reported average daily E_Grid from plot: 10.28 kWh/day.
- Python peak hour-of-day: 13:00; PVsyst peak hour-of-day: 11:00.
- Normalized profile RMSE: 0.215.
- Normalized profile correlation: 0.877.

## Interpretation
PVsyst includes realistic irradiance/weather basis and system losses (optical, thermal, electrical), while the Smart Home Python dataset is intentionally simplified for dispatch learning.
The comparison supports model transparency by checking whether hourly profile shapes and daily magnitudes remain plausible against an industry tool reference.

## Engineering Takeaways
- The simplified Python PV profile has a realistic daytime bell-shape and zero nighttime generation.
- Shape-level agreement with PVsyst is acceptable for coursework dispatch benchmarking.
- Magnitude differences are expected due to synthetic summer-only data versus annual London conditions.
- PVsyst benchmark evidence improves confidence in PV realism assumptions without overclaiming validation.
