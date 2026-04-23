# pv-battery-modelling-with-pvsyst-validation

A clean Python project for smart home energy management with PV + battery dispatch, plus extension workflows for EV charging, heating demand, forecasting, battery degradation, and a PVsyst realism benchmark.

## Tech stack
- Python 3.10+
- pandas
- numpy
- matplotlib
- scipy

## Project layout
```text
src/
  smart_home/
    load_data.py
    policies.py
    simulate.py
    optimize.py
    metrics.py
    plots.py
    ev.py
    heating.py
    forecasting.py
    degradation.py
    pvsyst_compare.py
    run_smart_home.py

data/
  smart_home_30min_summer.csv
  smart_home_30min_winter_optional.csv
  ev_events.csv

results/
  smart_home/
    ... scenario outputs ...

PVsyst Outputs/
  hourly sums per month.pdf
  Plot E_Grid.pdf
  PVsyst Report.pdf
```

## What this model does
- Simulates 30-minute power/energy flows across PV, battery, load, and grid.
- Compares three battery dispatch methods:
  - Policy 1: self-consumption
  - Policy 2: tariff-aware heuristic
  - Policy 3: optimization-based cost dispatch
- Enforces final SOC equals initial SOC.
- Produces verification checks (SOC/power bounds, energy balance, no simultaneous charge-discharge).

## Extensions
- `ev`: EV charging integration with delivery-by-departure checks
- `heating`: winter heat-pump electrical load integration
- `forecasting`: forecast-aware dispatch with forecast error metrics
- `degradation`: throughput-based degradation cost analysis
- `pvsyst`: PVsyst benchmark comparison (shape + magnitude context, not one-to-one validation)

## Quick start
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all scenarios:
```bash
python src/smart_home/run_smart_home.py --extensions all
```

Run a subset:
```bash
python src/smart_home/run_smart_home.py --extensions base,ev,pvsyst
```

## Outputs
Main outputs are written under:
- `results/smart_home/base/`
- `results/smart_home/ev/`
- `results/smart_home/heating/`
- `results/smart_home/forecasting/`
- `results/smart_home/degradation/`
- `results/smart_home/pvsyst_comparison/`

Each scenario writes CSV summaries, verification tables, and report-quality matplotlib figures.
