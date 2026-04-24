# Hazard Intelligence PoC

This repository contains the full proof-of-concept used for the hazard-intelligence project:

- raw source exports from the data collection device
- notebook-based research and experimentation
- reproducible model benchmarking scripts
- a Streamlit website for showcasing the data, findings, models, and map replay

The goal is not only to open the final website, but also to let another person understand how the PoC was built and rerun the key steps from inside this repository.

## Repository Layout

- `app.py`
  Streamlit showcase site for the final project outcome.
- `data/`
  Raw exports plus derived datasets used by notebooks, scripts, and the app.
- `notebooks/`
  Research and PoC notebooks, including the main pipeline notebooks and supporting experiments.
- `reports/figures/`
  Generated charts used in the website and analysis.
- `reports/tables/`
  Generated summary tables used in the website and analysis.
- `scripts/benchmark_hazard_models.py`
  Reproducible model comparison for 30-second and 60-second hazard windows.
- `scripts/build_exhibition_assets.py`
  Builds website-ready summary tables and figures from the benchmark outputs.
- `scripts/data_import.py`
  Helper for loading the raw `flic`, `g`, and `md30` source exports.

## Data Included

The repository now contains both the base source files and the main derived artifacts used by the app.

### Raw source exports

- `data/flic_button_data_export_20251110.csv`
- `data/flic_button_data_export_20251127.csv`
- `data/flic_button_data_export_20260109.csv`
- `data/g_data_export_20251110.csv`
- `data/g_data_export_20251127.csv`
- `data/g_data_export_20260109.csv`
- `data/md30_export_20251110.csv`
- `data/md30_export_20251127.csv`
- `data/md30_export_20260109.csv`

### Core derived datasets

- `data/master_timeline_aligned.csv`
- `data/route_trace_points.csv`
- `data/event_reason_inference.csv`
- `data/poc_model_predictions.csv`

### Model benchmark outputs

- `data/multiwindow_model_benchmark.csv`
- `data/multiwindow_threshold_diagnostics.csv`
- `data/multiwindow_robust_strategy_benchmark.csv`
- `data/multiwindow_event_level_benchmark.csv`
- `data/multiwindow_best_model_predictions.csv`
- `data/multiwindow_feature_manifest.json`

## Environment Setup

Create and activate a virtual environment, then install the project requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Reproducing the PoC

There are two levels of reproduction in this repo:

1. rerun the notebooks and research flow
2. rerun the benchmark and website asset generation

### Notebook and research flow

The main notebook sequence is:

1. `notebooks/01_poc_dataset_merge.ipynb`
2. `notebooks/02_data_analysis.ipynb`
3. `notebooks/03_anomaly_detection.ipynb`
4. `notebooks/04_hazard_prediction.ipynb`
5. `notebooks/05_reason_inference.ipynb`

Supporting notebooks in `notebooks/` capture additional research, model comparisons, clustering work, and map exploration that were used during the PoC.

### Rebuild the benchmark outputs

From the repository root:

```bash
python scripts/benchmark_hazard_models.py
python scripts/build_exhibition_assets.py
```

These scripts regenerate:

- the 30-second vs 60-second model benchmark tables
- threshold and event-level evaluation outputs
- website-ready comparison figures
- recommended operating-point summary tables

## Run the Streamlit Website

From the repository root:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## What the Website Shows

The Streamlit app is a presentation layer over the PoC outputs and is meant for project demo use.

It includes:

- a more visual, less text-heavy dashboard for non-technical viewers
- a live prediction sandbox where visitors can change a few road-condition features
- route and hazard overview charts with simple summaries
- model-backed risk scoring for the next 60 seconds
- map-based route context and example hazard moments

## Important Notes

- The 60-second prediction window is currently the strongest practical setup in this PoC.
- This is a research and demonstration system, not a production safety system.
- Some outputs in `data/` and `reports/` are generated artifacts. If you change notebooks or benchmarking logic, regenerate them before presenting the app.

## Quick Start

If you only want to run the final app:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
