# WindCast-SCADA
### One-Hour-Ahead Wind Turbine Power Forecasting

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20%7C%20GRU-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ridge-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Baseline-9ACD32)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243?logo=numpy&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Testing-0A9EDC?logo=pytest&logoColor=white)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY-lightgrey)](https://data.mendeley.com/datasets/tm988rs48k)

WindCast-SCADA forecasts active power generation **1 hour ahead (+6 timesteps)** for an **850 kW Vestas V52 wind turbine**, using a 36-step (6-hour) history of 10-minute SCADA telemetry.

The project implements a leakage-free chronological pipeline and compares PyTorch **LSTM** and **GRU** models against Persistence, Ridge, and LightGBM baselines across the same **84,731** test windows.

---

## Results at a Glance

**Final Selected Model:** **GRU** (`hidden_size=64`, 2 unidirectional layers), chosen strictly by lowest validation RMSE (`93.84 kW` 2-seed mean vs. `94.36 kW` for LSTM; best checkpoint `seed=100` saved to `checkpoints/final_model.pt` with `93.53 kW` val RMSE and `92.67 kW` test RMSE).

| Model | Val RMSE (kW) | Test MAE (kW) | Test RMSE (kW) | Skill vs. Persistence | Ramp RMSE (kW) |
|---|---:|---:|---:|---:|---:|
| Persistence | — | 64.27 | 104.05 | 0.0% | 256.22 |
| Ridge | — | 64.42 | 96.86 | 6.9% | 227.19 |
| LightGBM | — | 62.53 | 95.10 | 8.6% | 218.95 |
| LSTM (2 seeds) | 94.36 | **60.53** | 93.43 | 10.2% | 213.17 |
| **GRU (2 seeds, Final)** | **93.84** | 62.06 | **93.03** | **10.6%** | **209.29** |

Values are reported in real kW after inverse scaling and clipping to `[0, 850] kW`.

**Key observations**

- **GRU is selected as the final model:** It achieves the lowest validation RMSE (`93.84 kW` mean; `93.53 kW` for `seed=100`) and best test RMSE (`93.03 kW` mean; `92.67 kW` for `final_model.pt`), improving over Persistence by **11.02 kW** (`10.6%`).
- **Both RNNs beat all tabular baselines on +1h RMSE:** `GRU` (`93.03 kW`) and `LSTM` (`93.43 kW`) outperform LightGBM (`95.10 kW`), Ridge (`96.86 kW`), and Persistence (`104.05 kW`).
- **Steep wind-ramp advantage:** During steep ramps (`>= 150 kW` change over 1 hour), GRU cuts RMSE from `256.22 kW` (Persistence) down to `209.29 kW` (`-46.92 kW`).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Technology Stack](#3-technology-stack)
4. [Project Architecture](#4-project-architecture)
5. [Data Preparation](#5-data-preparation)
6. [Forecasting Pipeline](#6-forecasting-pipeline)
7. [Model Architecture](#7-model-architecture)
8. [Training Methodology](#8-training-methodology)
9. [Evaluation Results](#9-evaluation-results)
10. [Visual Analysis](#10-visual-analysis)
11. [Installation and Execution](#11-installation-and-execution)
12. [Project Structure](#12-project-structure)
13. [Findings and Limitations](#13-findings-and-limitations)
14. [License and Attribution](#14-license-and-attribution)

---

## 1. Project Overview

Wind turbine output is inherently variable. Changes in wind speed, turbulence, gusts, and turbine operating states can produce substantial changes in generated power.

Short-term forecasting provides useful information for turbine operation, energy scheduling, and battery management.

WindCast-SCADA investigates how recurrent neural networks perform against conventional forecasting approaches on 1-hour-ahead active power forecasting.

### Engineering Objectives

- Build a leakage-resistant time-series forecasting pipeline.
- Identify and handle documented SCADA sensor faults and turbine operating artifacts.
- Compare unidirectional LSTM and GRU architectures under identical training conditions and select one final model using validation performance.
- Establish Persistence, Ridge, and LightGBM as reference baselines.
- Evaluate 1-hour-ahead performance overall and during steep wind-ramp conditions.
- Keep the PyTorch pipeline minimal, readable, and fully reproducible from CLI and `pytest`.

## 2. Dataset

**Vestas V52 Wind Turbine, 10-Minute SCADA Data (2006–2020)**

- Institution: Dundalk Institute of Technology (DkIT), Ireland.
- Authors: Byrne & MacArtain (2022).
- Turbine rated capacity: 850 kW.
- Sampling frequency: 10 minutes.
- Original observations: 653,103 rows.
- Original variables: 22 columns.
- Original period: January 2006 – March 2020.

**Source:** [Mendeley Data](https://data.mendeley.com/datasets/tm988rs48k)

DOI: `10.17632/tm988rs48k.2`

The modeling dataset is truncated at September 2018 to exclude the documented gearbox replacement period.

Only historical SCADA observations are used as model inputs. External Numerical Weather Prediction (NWP) forecasts are not included.

## 3. Technology Stack

| Component | Technologies |
|---|---|
| Language | Python 3.14 |
| Data processing | pandas, NumPy, openpyxl |
| Deep learning | PyTorch |
| Recurrent architectures | LSTM, GRU |
| Statistical baseline | Ridge Regression |
| Gradient boosting | LightGBM |
| Preprocessing | scikit-learn |
| Visualization | Matplotlib |
| Experiment tracking | CSV-based results |
| Testing | pytest |
| Development | JupyterLab |

## 4. Project Architecture

The forecasting workflow follows a chronological data-processing and evaluation sequence.

```mermaid
flowchart TD
    A["Raw SCADA Telemetry"] --> B["Physical Data Cleaning"]
    B --> C["10-Minute Time Grid"]
    C --> D["Feature Engineering"]
    D --> E["Chronological Splitting"]
    E --> F["Train-Only Scaling"]
    F --> G["Contiguous Sliding Windows"]
    G --> H["Model Training"]
    H --> I["+1h Prediction"]
    I --> J["Inverse Scaling and Clipping"]
    J --> K["Evaluation and Analysis"]
```

Each stage is implemented separately to keep preprocessing, dataset construction, model training, and evaluation independently testable.

## 5. Data Preparation

**Notebook:** `data_cleaning.ipynb`

Raw SCADA telemetry contains inactive sensors, corrupted readings, equipment-related artifacts, and irregular time intervals. These conditions require explicit handling before model training.

### 5.1 Physical Cleaning

| Operation | Processing |
|---|---|
| Inactive sensor | Removed constant `GenTemp` column |
| Duplicate timestamps | Removed 20 duplicates |
| Gearbox replacement | Truncated after September 2018 |
| Corrupted frames | Masked 90 corrupted frames |
| Temperature spikes | Invalid bearing and phase readings masked |
| Standby power | Negative readings clipped to 0 kW |
| Power limits | Readings above 850 kW clipped |
| Feathered blades | 20,024 rows with `Pitch >= 80°` masked |

Feathered-blade states are treated as unavailable observations rather than normal low-wind generation.

### 5.2 Time-Grid Reconstruction

The cleaned observations are reindexed onto a continuous 10-minute grid.

- Reindexed observations: 666,165.
- Gaps of up to 20 minutes: linearly interpolated.
- Longer gaps and fault-related observations: retained as `NaN`.
- Invalid windows containing missing observations: excluded during dataset construction.

This prevents long outages and invalid operating states from being interpreted as ordinary continuous generation.

![Power Curve Audit](figures/01_power_curve_audit.png)

### 5.3 Feature Engineering

**26 model inputs**

- 18 numeric SCADA variables.
- 8 cyclical temporal and directional features.

Cyclical encoding is applied to:

- Absolute wind direction.
- Relative wind direction.
- Hour of day.
- Day of year.

Each variable is represented using sine and cosine transformations to preserve its periodic structure.

### 5.4 Chronological Data Splitting

| Split | Start | End |
|---|---|---|
| Training | 2006-01-30 | 2015-12-31 23:50 |
| Validation | 2016-01-01 06:00 | 2016-12-31 23:50 |
| Testing | 2017-01-01 06:00 | 2018-09-30 23:50 |

A six-hour purge buffer separates the splits.

`StandardScaler` is fitted exclusively on training observations and then applied to validation and test data.

Scaler artifacts are stored in `Data/processed/`.

## 6. Forecasting Pipeline

WindCast-SCADA uses a multivariate sliding-window forecasting approach.

### Input Configuration

| Parameter | Value |
|---|---|
| Sampling interval | 10 minutes |
| Input features | 26 |
| Lookback | 36 steps (6 hours) |
| Forecast horizon | 6 steps (+1 hour ahead) |
| Model output | 1 active power prediction (kW) |
| Valid test windows | 84,731 |

For each prediction origin `t`, the model receives the preceding 36 observations (`t - 35 .. t`) and predicts active power 1 hour ahead (`t + 6`).

```text
Historical SCADA
       |
       v
36-step input window (t - 35 .. t)
       |
       v
Forecasting model
       |
       +----> +1 hour (t + 6)
```

Windows crossing split boundaries or containing missing values are discarded.

## 7. Model Architecture

**Implementation:** `src/models.py` (`WindForecaster`)

LSTM and GRU share an identical wrapper and training setup to keep the comparison fair. Both models are kept **unidirectional** (`bidirectional=False`):

- Both use historical SCADA observations (`t - 35 .. t`) to predict future power (`t + 6`).
- A bidirectional layer could scan the 6-hour historical window in both directions without leaking future targets, but it adds parameters and complexity that are unnecessary when the goal is a straightforward LSTM versus GRU comparison.

### Shared Architecture

- Two stacked unidirectional recurrent layers (`hidden_size=64`).
- Dropout: `0.2`.
- Last recurrent timestep (`rnn_out[:, -1, :]`) as the sequence representation.
- Layer normalization (`LayerNorm`).
- Linear projection to a single `+1h` power output (`Linear(64, 1)`).

### Models Compared

| Model | Hidden Size | Role |
|---|---:|---|
| GRU | 64 | **Final selected model** (lowest validation RMSE) |
| LSTM | 64 | Primary recurrent comparison |

## 8. Training Methodology

**Implementation:** `src/train.py` (`config/config.yaml`)

Both recurrent models use identical hyperparameters:

| Configuration | Value |
|---|---|
| Loss | SmoothL1Loss (Huber) |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Gradient clipping | 1.0 |
| Scheduler | ReduceLROnPlateau |
| Scheduler factor / patience | 0.5 / 2 |
| Early stopping patience | 4 |
| Random seeds | 42, 100 |
| Model selection criterion | Lowest validation RMSE (`final_model.pt`) |

The best validation checkpoint is restored for evaluation, and the validation-winning model (`GRU`, `seed=100`) is saved to `checkpoints/final_model.pt` and `results/final_model.json`.

### Baseline Models

Three conventional approaches provide reference performance:

1. **Persistence:** predicts that power 1 hour ahead equals the latest observed power `y(t)`.
2. **Ridge Regression:** regularized linear baseline on the origin SCADA features.
3. **LightGBM:** gradient-boosted decision tree baseline on the origin SCADA features.

All baselines use the exact same forecast origins and `+1h` target as LSTM and GRU.

## 9. Evaluation Results

All metrics are calculated in real kW after inverse scaling and clipping predictions to `[0, 850]` kW.

### 9.1 Overall Test Results (+1 Hour Ahead)

| Model | Val RMSE (kW) | Test MAE (kW) | Test RMSE (kW) | Skill Score | Ramp RMSE (kW) |
|---|---:|---:|---:|---:|---:|
| Persistence | — | 64.27 | 104.05 | 0.000 | 256.22 |
| Ridge | — | 64.42 | 96.86 | 0.069 | 227.19 |
| LightGBM | — | 62.53 | 95.10 | 0.086 | 218.95 |
| LSTM (2 seeds) | 94.36 | **60.53** | 93.43 | 0.102 | 213.17 |
| **GRU (2 seeds, Final)** | **93.84** | 62.06 | **93.03** | **0.106** | **209.29** |

*Skill Score = `1 - (RMSE_model / RMSE_persistence)`. Final checkpoint `checkpoints/final_model.pt` (`GRU`, `seed=100`) achieves `Test MAE = 61.60 kW` and `Test RMSE = 92.67 kW`.*

### 9.2 Calm Conditions vs. Steep Ramps

A steep ramp is defined as `|y(t+6) - y(t)| >= 150 kW` (`74,349` calm windows and `10,382` steep-ramp windows in the test split).

**RMSE in kW**

| Model | Calm (<150 kW) | Steep Ramp (>=150 kW) |
|---|---:|---:|
| Persistence | **56.32** | 256.22 |
| Ridge | 59.02 | 227.19 |
| LightGBM | 60.10 | 218.95 |
| LSTM | 60.03 | 213.17 |
| **GRU (Final)** | 61.21 | **209.29** |

Persistence performs best during calm periods. During steep ramps, GRU reduces prediction error by `46.92 kW` (`18.3%`) compared with Persistence.

## 10. Visual Analysis

### Power Curve and Data Quality
![Power Curve Audit](figures/01_power_curve_audit.png)

### Model Comparison (+1h RMSE and Skill Score)
![1-Hour Model Comparison](figures/02_model_comparison_1h.png)

### Storm-Ramp Prediction
![48-Hour Storm Ramp Overlay](figures/03_storm_ramp_overlay.png)

### Calm vs. Steep Wind-Ramp Analysis
![Calm vs Ramp RMSE](figures/04_ramp_analysis.png)

## 11. Installation and Execution

### Requirements

- Python 3.14 environment.
- Git.
- Raw SCADA dataset downloaded from Mendeley Data.

### 1. Clone the Repository

```bash
git clone <repository-url>
cd WindCast-SCADA
```

### 2. Create a Virtual Environment

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the original SCADA file (see [`Data/raw/README.md`](Data/raw/README.md)) and place it inside `Data/raw/`, then run `data_cleaning.ipynb` to generate `Data/processed/clean_scada.csv`.

### 5. Execute the Pipeline

```bash
python src/baselines.py                      # Persistence, Ridge, and LightGBM baselines
python src/train.py                          # 2-seed LSTM vs. GRU training + final_model.pt selection
python src/evaluate.py                       # Calm vs. steep wind-ramp & regime analysis
python src/evaluate.py --verify-checkpoints  # Verify final_model.pt & scalers on test split
python src/plots.py                          # Generate 4 PNG figures in figures/
```

### 6. Run Tests

```bash
pytest -v
```

The tests cover YAML config loading, chronological purge gaps, train-only scaling, `(36, 26)` and `(1,)` tensor shapes, metrics, validation-based model selection, and saved checkpoint/scaler loading.

## 12. Project Structure

```text
WindCast-SCADA/
├── config/
│   └── config.yaml
├── Data/
│   ├── raw/
│   │   └── README.md
│   └── processed/
├── checkpoints/
├── figures/
│   ├── 01_power_curve_audit.png
│   ├── 02_model_comparison_1h.png
│   ├── 03_storm_ramp_overlay.png
│   └── 04_ramp_analysis.png
├── results/
│   ├── final_model.json
│   ├── baselines_test.csv
│   ├── experiment_runs.csv
│   ├── model_comparison_summary.csv
│   └── ramp_event_analysis.csv
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── models.py
│   ├── baselines.py
│   ├── train.py
│   ├── evaluate.py
│   └── plots.py
├── tests/
│   └── test_pipeline.py
├── data_cleaning.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

### Module & Function Guide

| File | Responsibility |
|---|---|
| `config/config.yaml` | Central paths, 36-step lookback, `+1h` (6-step) horizon, split dates, and shared 2-seed LSTM/GRU settings. |
| `Data/raw/README.md` | Dataset source, download link, 22-column descriptions with units, and documented physical anomalies. |
| `data_cleaning.ipynb` | Audits raw Vestas V52 Excel telemetry, drops `GenTemp`, masks `Pitch >= 80°` faults, clips `[0, 850]` kW, reindexes to a 10-min grid, and writes `Data/processed/clean_scada.csv`. |
| `src/dataset.py` | Loads `config.yaml` and `clean_scada.csv`, adds cyclical features, splits chronologically with 6h purge gaps, fits train-only scalers, finds valid windows, and provides `ScadaDataset`. |
| `src/models.py` | Defines unidirectional `WindForecaster` (LSTM/GRU + `LayerNorm` + `Linear(64, 1)` head) and `load_trained_model`. |
| `src/baselines.py` | Evaluates 1-hour-ahead Persistence, Ridge, and LightGBM on identical window origins (`results/baselines_test.csv`). |
| `src/train.py` | Trains LSTM and GRU across 2 seeds (`42, 100`), selects the final model by validation RMSE, saves `checkpoints/final_model.pt` and `results/final_model.json`. |
| `src/evaluate.py` | Provides `evaluate()`, `run_ramp_analysis()` (`results/ramp_event_analysis.csv`), and final-model checks via `verify_saved_checkpoints()`. |
| `src/plots.py` | Generates the 4 PNG charts in `figures/`. |
| `tests/test_pipeline.py` | Automated `pytest` checks for YAML config, leakage boundaries, `(36, 26)` -> `(1,)` shapes, metrics, and saved artifacts. |

Raw datasets, processed CSVs, scalers, model checkpoints, and `.npy` arrays are excluded from Git via `.gitignore`, while `Data/raw/README.md` is tracked.

## 13. Findings and Limitations

### Key Findings

**1. GRU is selected as the final model.**

GRU achieves lower validation RMSE (`93.84 kW` 2-seed mean vs. `94.36 kW` for LSTM) and lower test RMSE (`93.03 kW` vs. `93.43 kW`), with `seed=100` reaching `92.67 kW` test RMSE.

**2. Learned models outperform Persistence during steep ramps.**

During steep 1-hour power ramps (`>= 150 kW`), GRU reduces RMSE from `256.22 kW` to `209.29 kW` (an `18.3%` reduction).

**3. Persistence remains useful during stable generation.**

Under calm conditions (`< 150 kW` change), Persistence achieves `56.32 kW` RMSE, beating learned models during steady wind.

### Limitations

- **No NWP integration:** Local SCADA telemetry cannot observe approaching weather fronts upstream.
- **Single turbine:** Evaluated on one 850 kW Vestas V52 turbine at DkIT Ireland.
- **Ramp sensitivity:** Substantial forecast error remains during sudden power transitions.

These results should be interpreted as an evaluation of forecasting approaches on one historical SCADA dataset, not as a guarantee of performance in a deployed wind farm.

## 14. License and Attribution

### Code

Released under the [MIT License](LICENSE).

### Dataset

The Vestas V52 SCADA dataset by Byrne & MacArtain (2022), Dundalk Institute of Technology, is distributed under the Creative Commons Attribution (CC BY) license.

[Dataset and source attribution](https://data.mendeley.com/datasets/tm988rs48k)

Please retain the original dataset attribution when redistributing derived data or results.
