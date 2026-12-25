# WindCast-SCADA: Multi-Horizon Wind Turbine Power Forecasting

Multi-horizon active electrical power forecasting (`+10m`, `+30m`, `+1h`, `+3h`, `+6h`) for an **850 kW Vestas V52** wind turbine using 14 years of real 10-minute SCADA telemetry. This project pairs a strictly chronological, leakage-free PyTorch pipeline with a controlled **LSTM vs. GRU** benchmark evaluated against **Persistence**, **Ridge**, and **LightGBM** baselines.

---

## 1. Project Overview & Objective

Wind generation changes rapidly with gusts, turbulence, and cut-in transitions. Forecasting active power from 10 minutes to 6 hours ahead helps turbine operators, energy traders, and battery schedulers anticipate steep wind-ramp events instead of reacting after power drops.

**Core Engineering Objectives:**
- Prevent silent time-series leakage through chronological year-based splitting, 6-hour purge gaps, train-only scaling, and contiguous sliding windows.
- Handle real SCADA hardware artifacts documented in the dataset before modeling.
- Compare **LSTM** and **GRU** fairly on the exact same training harness under both **equal-width** (`hidden_size=64`) and **parameter-matched** (`hidden_size=75`, within ±1.1% weights) budgets across **3 fixed seeds** (`42, 100, 2026`).
- Measure performance honestly in **real kW** (`[0, 850]` clipped) across overall accuracy, **Persistence Skill Score**, **steep wind-ramp events** (`|y_{t+h} - y_t| >= 150 kW`), and **wind-speed operating regimes**.

---

## 2. Dataset & Source Attribution

- **Dataset:** Vestas V52 Wind Turbine, 10-Minute SCADA Data (2006–2020), Dundalk Institute of Technology (DkIT), Ireland — Byrne & MacArtain (2022).
- **Source Repository:** [Mendeley Data (DOI: 10.17632/tm988rs48k.2)](https://data.mendeley.com/datasets/tm988rs48k)
- **Raw Volume:** `653,103` 10-minute rows, `22` columns (`2006-01-30 20:30:00` to `2020-03-12 12:20:00`).

---

## 3. Technologies & Libraries Used

- **Core Python & Data:** Python 3.14, `pandas`, `numpy`, `openpyxl`
- **Deep Learning:** PyTorch (`torch.nn.LSTM`, `torch.nn.GRU`, `AdamW`, `SmoothL1Loss`, `ReduceLROnPlateau`)
- **Classical & Tabular Baselines:** `scikit-learn` (`Ridge`, `StandardScaler`), `lightgbm` (`LGBMRegressor`)
- **Visualization & Testing:** `matplotlib`, `pytest`, `joblib`, `jupyterlab`

---

## 4. Project Folder Structure

```text
├── Data/
│   ├── raw/                     # Original SCADA Excel & docs (raw files gitignored)
│   └── processed/               # Cleaned CSV (gitignored) & train-only .joblib scalers
├── checkpoints/                 # Best validation .pt model weights (gitignored)
├── figures/                     # Generated 150-dpi PNG evaluation charts
├── results/                     # Saved metric & ablation CSVs (.npy arrays gitignored)
├── src/
│   ├── dataset.py               # Cyclical features, chronological split, scalers, ScadaDataset
│   ├── metrics.py               # Clipped [0, 850] kW MAE, RMSE, Skill Score, ramp slicer
│   ├── baseline.py              # Persistence, Ridge, and LightGBM baseline runner
│   ├── model.py                 # Shared Forcaster (LSTM/GRU), param counter, matcher
│   ├── train.py                 # 3-seed training, early stopping, checkpointing, latency timing
│   ├── evaluate.py              # Calm vs steep-ramp and wind-speed regime evaluation
│   └── plots.py                 # Generates all 4 evaluation charts in figures/
├── test/
│   └── test_datapipline.py      # Automated pytest checks for leakage, shapes, metrics, params
├── data_cleaning.ipynb          # Day 1 EDA, physical outlier audit, and CSV cleaning notebook
├── requirement.txt              # Project Python dependencies
└── README.md
```

---

## 5. Data Preprocessing & Leakage-Free Pipeline

### Physical Cleaning Audit ([`data_cleaning.ipynb`](data_cleaning.ipynb))
1. **Inactive sensor (`GenTemp`):** Stored as constant `999` (documented `-999`) — dropped (`22 -> 21` columns); `20` duplicate timestamps removed.
2. **Gearbox outage cutoff:** Truncated at `2018-09-30 23:50:00` (`581,287` rows kept) to exclude the October 2018 – July 2019 gearbox replacement period.
3. **Glitches & physical bounds:** Masked `90` corrupted telemetry frames and bearing/phase temperature spikes to `NaN`; clipped minor standby draw (`< 0 kW`) to `0 kW` and minor gusts (`> 850 kW`) to `850 kW`.
4. **Blade-pitch fault states (`Pitch >= 80 deg`):** Masked `20,024` feathered-blade shutdown rows to `NaN` so models do not confuse curtailment/fault states with low wind power.
5. **Strict 10-minute grid & gap rule:** Reindexed onto `666,165` evenly spaced rows; linearly interpolated only short gaps (`<= 20 min` / 2 steps) and preserved `104,982` longer-gap/fault rows as `NaN`.

![Power Curve Audit](figures/01_power_curve_audit.png)

### Leakage-Free Modeling Pipeline ([`src/dataset.py`](src/dataset.py))
- **Causal features (`26` inputs):** `18` numeric SCADA columns + `8` cyclical `sin`/`cos` encodings (`WindDirAbs`, `WindDirRel`, hour of day, day of year).
- **Chronological split with 6-hour (`36`-step) purge buffers:**
  - **Train:** `2006-01-30` to `2015-12-31 23:50`
  - **Validation:** `2016-01-01 06:00` to `2016-12-31 23:50`
  - **Test:** `2017-01-01 06:00` to `2018-09-30 23:50` (`83,381` valid `L=36` windows)
- **Train-only scaling:** `StandardScaler` fit exclusively on Train features and target (`Data/processed/x_scaler.joblib`, `y_scaler.joblib`).
- **Contiguous windowing:** Lookback `L = 36` steps (6 hours) predicts horizons `H = [1, 3, 6, 18, 36]` (`+10m, +30m, +1h, +3h, +6h`). Any window touching a `NaN` gap or split boundary is excluded.

---

## 6. Model Architecture & Training Methodology

### LSTM vs. GRU Design ([`src/model.py`](src/model.py))
Both recurrent architectures share the exact same `Forcaster` wrapper (`2` stacked layers, `dropout=0.2`, last timestep `out[:, -1, :]` -> `LayerNorm` -> `Linear(hidden_size, 5)` direct multi-horizon projection):
- **LSTM (`hidden_size=64`, `57,285` params):** Uses 4 gating transformations per cell plus a dedicated long-term cell state.
- **GRU-64 (`hidden_size=64`, `43,077` params):** Merges gates into 3 transformations with **24.8% fewer parameters** than LSTM-64 (equal-width comparison).
- **GRU-75 (`hidden_size=75`, `57,905` params):** Parameter-matched within **+1.08%** of LSTM-64 so capacity is controlled fairly.

### Training & Evaluation Protocol ([`src/train.py`](src/train.py), [`src/metrics.py`](src/metrics.py))
- **Training:** Huber loss (`SmoothL1Loss(beta=1.0)`), `AdamW(lr=1e-3)`, gradient clipping (`max_norm=1.0`), `ReduceLROnPlateau(factor=0.5, patience=2)`, early stopping (`patience=4`), and best validation checkpoint restoration across **3 seeds** (`42, 100, 2026`).
- **Baselines ([`src/baseline.py`](src/baseline.py)):** **Persistence** (`y_hat = y_t`), **Ridge**, and **LightGBM** (`MultiOutputRegressor(LGBMRegressor)`) evaluated on the exact same `83,381` test origins.
- **Metrics (in real kW, clipped `[0, 850]`):** MAE, RMSE, **Persistence Skill Score** (`1 - RMSE_model / RMSE_persistence`), and **Steep Ramp RMSE** (`|y_{t+h} - y_t| >= 150 kW`).

---

## 7. Actual Evaluation Results (`n_test = 83,381`)

### Multi-Horizon Test RMSE & Skill Score ([`results/model_comparison_summary.csv`](results/model_comparison_summary.csv))

| Model | Params | +10m RMSE (Skill) | +30m RMSE (Skill) | +1h RMSE (Skill) | +3h RMSE (Skill) | +6h RMSE (Skill) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | — | 56.27 (0.000) | 84.23 (0.000) | 103.44 (0.000) | 146.41 (0.000) | 187.94 (0.000) |
| **Ridge** | — | 53.92 (0.042) | 79.48 (0.056) | 96.30 (0.069) | 130.75 (0.107) | 157.84 (0.160) |
| **LightGBM** | — | **52.67 (0.064)** | 77.91 (0.075) | 94.45 (0.087) | 128.07 (0.125) | 155.09 (0.175) |
| **LSTM-64** | 57,285 | 53.10 ± 0.17 (0.056) | 77.19 ± 0.11 (0.084) | 93.44 ± 0.29 (0.097) | 127.58 ± 1.27 (0.129) | 154.62 ± 0.96 (0.177) |
| **GRU-64** | 43,077 | 53.11 ± 0.83 (0.056) | **76.76 ± 0.25 (0.089)** | **92.59 ± 0.25 (0.105)** | **126.17 ± 0.54 (0.138)** | 153.73 ± 0.59 (0.182) |
| **GRU-75 (Matched)** | 57,905 | 53.32 ± 0.26 (0.053) | 77.12 ± 0.39 (0.084) | 93.05 ± 0.12 (0.101) | 126.22 ± 0.23 (0.138) | **153.33 ± 0.36 (0.184)** |

### Multi-Horizon Test MAE (kW) & Efficiency ([`results/experiment_runs.csv`](results/experiment_runs.csv))

| Model | +10m MAE | +30m MAE | +1h MAE | +3h MAE | +6h MAE | Mean Overall RMSE | Sec / Epoch | Batch Latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Persistence** | 32.36 | 50.58 | 63.93 | 93.67 | 124.21 | 115.66 kW | — | — |
| **Ridge** | 32.56 | 51.02 | 64.12 | 92.05 | 115.74 | 103.66 kW | — | — |
| **LightGBM** | **31.30** | 49.43 | 62.24 | 88.41 | 110.55 | 101.64 kW | — | — |
| **LSTM-64** | 32.33 | 49.15 | 61.13 | 85.97 | 106.35 | 101.19 kW | 21.9 s | 7.5 ms |
| **GRU-64** | 32.31 | **48.76** | **60.19** | **84.82** | **104.53** | **100.47 kW** | 22.1 s | 7.7 ms |
| **GRU-75 (Matched)** | 32.98 | 49.99 | 60.74 | 85.58 | 105.68 | 100.61 kW | **21.4 s** | **7.0 ms** |

### Calm vs. Steep Wind-Ramp Analysis ([`results/ramp_event_analysis.csv`](results/ramp_event_analysis.csv))
At `+1h` (`73,258` calm + `10,123` steep-ramp = `83,381`) and `+6h` (`58,933` calm + `24,448` steep-ramp = `83,381`):

| Model | +1h Calm RMSE | +1h Ramp RMSE | +6h Calm RMSE | +6h Ramp RMSE |
| --- | ---: | ---: | ---: | ---: |
| **Persistence** | **56.25** | 255.43 | **66.22** | 331.51 |
| **Ridge** | 58.98 | 226.31 | 93.43 | 252.85 |
| **LightGBM** | 60.14 | 217.50 | 91.85 | 248.39 |
| **LSTM-64** | 59.34 | 215.49 | 87.55 | 250.99 |
| **GRU-64** | 59.01 | **213.09** | 88.57 | **248.37** |
| **GRU-75 (Matched)** | 59.82 | 213.12 | **87.44** | 248.47 |

---

## 8. Visualizations

![Multi-Horizon RMSE and Skill Score](figures/02_horizon_skill_rmse.png)

![48-Hour Volatile Storm-Ramp Overlay](figures/03_storm_ramp_overlay.png)

![Calm vs Ramp RMSE and Efficiency Trade-off](figures/04_ramp_and_efficiency.png)

---

## 9. Installation & How to Run

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirement.txt
   ```
2. **Prepare the cleaned dataset:**
   Download the raw SCADA file into `Data/raw/` and execute [`data_cleaning.ipynb`](data_cleaning.ipynb) to generate `Data/processed/clean_scada.csv`.
3. **Run the complete forecasting, evaluation, and plotting pipeline:**
   ```powershell
   python src/baseline.py
   python src/train.py
   python src/evaluate.py
   python src/plots.py
   ```
4. **Run automated unit and leakage tests:**
   ```powershell
   pytest -v
   ```

---

## 10. Key Findings & Honest Limitations

### Key Findings
- **GRU matches or slightly beats LSTM with fewer parameters:** `GRU-64` (`43,077` params) achieved `100.47 kW` mean test RMSE vs. `LSTM-64` (`57,285` params) at `101.19 kW`, and parameter-matched `GRU-75` achieved `100.61 kW` with lower inference latency (`7.0 ms/batch` vs `7.5 ms/batch`).
- **Ramp events expose naive persistence:** While Persistence is competitive on calm periods (`56.25 kW` at `+1h`), it reaches `255.43 kW` (`+1h`) and `331.51 kW` (`+6h`) during steep ramps, where ML/RNN models cut ramp error by `~38–42 kW` (`+1h`) and `~81–83 kW` (`+6h`).
- **Short memory saturation ([`results/lookback_ablation.csv`](results/lookback_ablation.csv)):** Testing `L=18` (3h), `L=36` (6h), and `L=72` (12h) on `seed=42` showed no gain from longer lookbacks (`LSTM-64`: `100.94 -> 101.64 -> 101.64 kW`; `GRU-75`: `100.72 -> 100.87 -> 101.09 kW`).

### Honest Limitations
1. **No external weather (NWP) forecasts:** Local SCADA sensors cannot observe approaching weather fronts hours upstream, creating a physical ceiling around `~153–155 kW` RMSE at `+6h`.
2. **Short-horizon strength of LightGBM:** At `+10m`, **LightGBM** (`52.67 kW` RMSE) outperforms all tested RNNs (`53.10–53.32 kW`).
3. **Single-site data:** Trained and evaluated on a single 850 kW turbine (DkIT Vestas V52); spatial wake interactions across wind farms are not modeled.

---

## 11. License

- **Dataset:** Vestas V52 SCADA dataset by Byrne & MacArtain (2022), DkIT, available under the **Creative Commons Attribution (CC BY)** license via [Mendeley Data](https://data.mendeley.com/datasets/tm988rs48k).
- **Codebase:** Provided for educational and portfolio demonstration purposes.
