# WindCast-SCADA

**One-Hour-Ahead Wind Turbine Power Forecasting with PyTorch (`LSTM` vs. `GRU`)**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20%7C%20GRU-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Ridge-F7931E?logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-Baseline-9ACD32)
![pandas](https://img.shields.io/badge/pandas-Data-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Arrays-013243?logo=numpy&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-Testing-0A9EDC?logo=pytest&logoColor=white)
[![Code License](https://img.shields.io/badge/Code-MIT-green)](LICENSE)
[![Data License](https://img.shields.io/badge/Data-CC%20BY-lightgrey)](https://data.mendeley.com/datasets/tm988rs48k)

---

## Overview

Wind turbine power output fluctuates rapidly with wind gusts, turbulence, and control states. Short-term forecasting helps operators schedule generation and manage grid or battery dispatch.

**WindCast-SCADA** predicts active power generation **1 hour ahead (`+6` timesteps)** for an **850 kW Vestas V52 wind turbine** using the preceding **6 hours (`36` timesteps)** of 10-minute SCADA telemetry—without external weather forecasts.

The project is built around three core engineering principles:

- **Physical data hygiene:** Cleaning documented blade-pitch faults, frozen sensors, and timestamp gaps instead of feeding raw telemetry into models.
- **Zero data leakage:** Strict chronological train/validation/test splits separated by 6-hour purge buffers, with feature/target scalers fitted exclusively on training data.
- **Fair, validation-driven benchmarking:** Comparing unidirectional PyTorch **LSTM** and **GRU** models across two random seeds against **Persistence**, **Ridge**, and **LightGBM** on the exact same **84,731** test windows—and selecting the final model using validation performance alone.

---

## Key Results

**Selected Final Model:** **2-layer GRU** (`hidden_size=64`), chosen strictly by lowest validation RMSE (`93.84 kW` 2-seed mean vs. `94.36 kW` for LSTM). The best validation checkpoint (`seed=100`, saved to `checkpoints/final_model.pt`) reaches **`93.53 kW` validation RMSE** and **`92.67 kW` test RMSE** (`61.60 kW` test MAE, `0.1094` Skill Score).

| Model | Val RMSE (kW) | Test MAE (kW) | Test RMSE (kW) | Skill Score | Steep Ramp RMSE (kW) |
|---|---:|---:|---:|---:|---:|
| **Persistence** *(baseline)* | — | 64.27 | 104.05 | 0.000 | 256.22 |
| **Ridge Regression** | — | 64.42 | 96.86 | 0.069 | 227.19 |
| **LightGBM** | — | 62.53 | 95.10 | 0.086 | 218.95 |
| **LSTM** *(2 seeds mean)* | 94.36 | **60.53** | 93.43 | 0.102 | 213.17 |
| **GRU** *(2 seeds mean, Final)* | **93.84** | 62.06 | **93.03** | **0.106** | **209.29** |

> All errors are evaluated in real kW after inverse scaling and clipping predictions to physical turbine bounds `[0, 850] kW`.  
> **Skill Score** = `1 - (RMSE_model / RMSE_persistence)` — positive values indicate improvement over assuming power stays constant (`y_hat(t+6) = y(t)`).

- **Beats every baseline on RMSE:** Both recurrent networks outperform Persistence (`104.05 kW`), Ridge (`96.86 kW`), and LightGBM (`95.10 kW`), with GRU improving over Persistence by **11.02 kW (`10.6%`)**.
- **Strongest during sudden wind ramps:** When power shifts by `>= 150 kW` over an hour, GRU lowers RMSE from `256.22 kW` to `209.29 kW` (**`-46.92 kW`**, an **`18.3%`** reduction).

---

## Dataset & SCADA Cleaning

The raw telemetry comes from an operational **850 kW Vestas V52** turbine at Dundalk Institute of Technology (DkIT), Ireland ([Byrne & MacArtain, 2022 — Mendeley Data](https://data.mendeley.com/datasets/tm988rs48k), DOI `10.17632/tm988rs48k.2`).

- **Raw span:** `653,103` rows × `22` columns (`Jan 2006 – Mar 2020`, 10-minute intervals). See [`Data/raw/README.md`](Data/raw/README.md) for every variable and unit.
- **Modeled span:** Truncated at `30 Sep 2018` (prior to a documented gearbox replacement outage) and reindexed onto a uniform 10-minute grid (`666,165` rows) in [`data_cleaning.ipynb`](data_cleaning.ipynb).

Because raw SCADA logs mix normal operation with turbine shutdowns and sensor glitches, the cleaning pipeline applies domain-specific filtering before any modeling:

| Raw Anomaly | Cleaning Action | Why It Matters |
|---|---|---|
| Inactive `GenTemp` sensor | Dropped column | Constant sentinel readings (`999`) carry no signal |
| Duplicate timestamps | Removed 20 duplicates | Ensures strictly monotonic 10-minute steps |
| Corrupted frames & spikes | Masked 90 invalid frames & outliers | Prevents 16-bit telemetry spikes from distorting gradients |
| Feathered blades (`Pitch >= 80°`) | Masked `20,024` fault rows to `NaN` | Stops fault curtailment (`0 kW` in high wind) from mimicking low wind |
| Out-of-range power | Clipped `< 0 kW` standby draw to `0` and `> 850 kW` to `850` | Enforces physical turbine limits |
| Logger dropouts | Linearly interpolated gaps `<= 20 min`; left longer gaps as `NaN` | Prevents multi-hour outages from producing fabricated trajectories |

![Power Curve Audit](figures/01_power_curve_audit.png)  
*Power curve audit separating normal turbine operation (blue) from masked `Pitch >= 80°` blade-pitch faults (orange).*

---

## Forecasting Workflow & Leakage Prevention

```mermaid
flowchart LR
    A["Raw SCADA (.xlsx)"] --> B["Clean & 10m Grid"]
    B --> C["26 Features"]
    C --> D["Chronological Split (6h Purge)"]
    D --> E["Train-Only Scaler"]
    E --> F["Valid Windows (36 -> +1h)"]
    F --> G["LSTM vs. GRU & Baselines"]
    G --> H["Val RMSE Selection"]
    H --> I["Test Evaluation (kW)"]
```

1. **Feature Engineering (`26` inputs):** Retains `18` cleaned numeric SCADA channels and replaces raw timestamps and wind angles with `8` cyclical `sin`/`cos` features (`WindDirAbs`, `WindDirRel`, hour of day, day of year) so wrap-around transitions (`359° -> 0°`, `23:50 -> 00:00`) remain continuous.
2. **Sliding-Window Framing (`(36, 26) -> (1,)`):** At each forecast origin `t`, the model reads the preceding 6 hours (`t - 35 .. t`) and predicts active power `6` steps (`+1h`) ahead (`t + 6`). Any window overlapping a `NaN` gap is excluded (`84,731` valid test windows).
3. **Chronological Splitting & Train-Only Scaling:** Splits are separated by 6-hour purge gaps so lookback windows never bridge split boundaries, and `StandardScaler` (`x_scaler`, `y_scaler`) is fitted strictly on training observations.

| Split | Start | End | Purge Gap to Next Split |
|---|---|---|---|
| **Training** | `2006-01-30` | `2015-12-31 23:50` | 6 hours |
| **Validation** | `2016-01-01 06:00` | `2016-12-31 23:50` | 6 hours |
| **Testing** | `2017-01-01 06:00` | `2018-09-30 23:50` | — |

---

## Models & Training Setup

Both recurrent models share the same [`WindForecaster`](src/models.py) wrapper and settings in [`config/config.yaml`](config/config.yaml):

- **Architecture:** 2 stacked **unidirectional** `LSTM` or `GRU` layers (`hidden_size=64`, `dropout=0.2`). The last recurrent timestep (`rnn_out[:, -1, :]`) passes through `LayerNorm(64)` and `Linear(64, 1)` to produce one scalar `+1h` power forecast. *(Kept unidirectional rather than bidirectional to keep the LSTM vs. GRU comparison clean and parameter-efficient.)*
- **Optimization:** `SmoothL1Loss` (Huber loss, less sensitive to gust spikes than MSE), `AdamW` (`lr=0.001`), gradient norm clipping (`1.0`), `ReduceLROnPlateau` (`factor=0.5`, `patience=2`), and early stopping (`patience=4`), run across seeds `42` and `100`.
- **Leakage-free model selection:** Validation RMSE selects the winning model (`GRU`, `seed=100`) and saves `checkpoints/final_model.pt` **before** test-set predictions are generated.
- **Baselines (`src/baselines.py`):** **Persistence**, **Ridge Regression**, and **LightGBM** are evaluated on the exact same test window origins and `+1h` targets.

---

## Performance Analysis

To test real operational value beyond average error, test windows (`N = 84,731`) are sliced into **Calm** (`< 150 kW` 1-hour power change, `N = 74,349`) and **Steep Ramp** (`>= 150 kW` change, `N = 10,382`) conditions:

| Model | Calm RMSE (kW) | Steep Ramp RMSE (kW) |
|---|---:|---:|
| **Persistence** | **56.32** | 256.22 |
| **Ridge Regression** | 59.02 | 227.19 |
| **LightGBM** | 60.10 | 218.95 |
| **LSTM** | 60.03 | 213.17 |
| **GRU (Final)** | 61.21 | **209.29** |

- **When Persistence wins:** During steady winds, recent power is already close to power an hour later (`56.32 kW` RMSE).
- **When GRU wins:** During rapid weather transitions, Persistence lags badly (`256.22 kW`), while GRU captures multivariate SCADA dynamics (`WindSpeed`, `Pitch`, `GenRPM`, temperatures) and cuts ramp error by **18.3%**.

![1-Hour Model Comparison](figures/02_model_comparison_1h.png)  
*2-seed mean ± std test RMSE (left) and Persistence Skill Score (right) across all five models.*

![48-Hour Storm Ramp Overlay](figures/03_storm_ramp_overlay.png)  
*Actual vs. predicted +1h active power during the most volatile 48-hour test window.*

![Calm vs Ramp RMSE](figures/04_ramp_analysis.png)  
*Forecast RMSE split between calm generation periods (`< 150 kW` change) and steep wind ramps (`>= 150 kW` change).*

### Known Limitations

- **No upstream weather data:** Local SCADA telemetry cannot detect approaching weather fronts before they reach the nacelle.
- **Single-turbine scope:** Results reflect one 850 kW Vestas V52 turbine; cross-site generalization would require multi-turbine telemetry.

---

## Quickstart

Tested on **Python 3.14** (`PyTorch`, `scikit-learn`, `LightGBM`, `pandas`, `NumPy`, `Matplotlib`, `pytest`).

### 1. Clone and install dependencies

```powershell
git clone https://github.com/dheerajrai-dev/windcast-scada-forecasting.git
cd windcast-scada-forecasting
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Prepare the dataset

Download `VestasV52_10_min_raw_SCADA_DkIT 30_Jan2006-12_Mar2020.xlsx` from [Mendeley Data](https://data.mendeley.com/datasets/tm988rs48k) (instructions in [`Data/raw/README.md`](Data/raw/README.md)), place it in `Data/raw/`, and run [`data_cleaning.ipynb`](data_cleaning.ipynb) to generate `Data/processed/clean_scada.csv`.

### 3. Train, evaluate, plot, and test

Run `src/baselines.py` first so baseline scores are included in `results/model_comparison_summary.csv` before generating plots:

```powershell
python src/baselines.py                      # Persistence, Ridge, and LightGBM baselines
python src/train.py                          # 2-seed LSTM vs. GRU training + final_model.pt selection
python src/evaluate.py                       # Calm vs. steep wind-ramp & regime analysis
python src/evaluate.py --verify-checkpoints  # Reload final_model.pt & scalers to verify test MAE/RMSE
python src/plots.py                          # Generate all 4 figures in figures/
pytest -v                                    # Run data leakage, tensor shape, and artifact tests
```

All paths, split dates, window lengths, and training settings can be adjusted centrally in [`config/config.yaml`](config/config.yaml).

---

## Repository Structure

```text
WindCast-SCADA/
├── config/
│   └── config.yaml                  # Paths, +1h setup, chronological splits, and model hyperparameters
├── Data/
│   ├── raw/
│   │   └── README.md                # Dataset source link, columns, units, and anomaly notes
│   └── processed/                   # Generated clean_scada.csv and saved scalers (gitignored)
├── checkpoints/                     # Saved .pt model weights including final_model.pt (gitignored)
├── figures/                         # Generated evaluation plots
├── results/                         # Experiment CSV summaries and final_model.json
├── src/                             # Preprocessing, models, baselines, training, evaluation, plotting
├── tests/
│   └── test_pipeline.py             # Pytest suite verifying leakage bounds, shapes, and saved artifacts
├── data_cleaning.ipynb              # Exploratory audit, physical cleaning, and 10-min grid reconstruction
├── requirements.txt                 # Python dependencies
├── LICENSE                          # MIT License
└── README.md
```

Large telemetry files, fitted `.joblib` scalers, `.pt` checkpoints, and `.npy` prediction arrays are excluded via `.gitignore` and regenerated locally when running the quickstart steps above.

---

## License & Attribution

- **Code:** Released under the [MIT License](LICENSE).
- **Dataset:** Vestas V52 SCADA telemetry by Byrne & MacArtain (2022), Dundalk Institute of Technology, licensed under [Creative Commons Attribution (CC BY)](https://data.mendeley.com/datasets/tm988rs48k).
