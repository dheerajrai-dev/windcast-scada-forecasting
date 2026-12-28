"""YAML config loader, SCADA preprocessing, train-only scaling, and PyTorch Dataset."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"

# Raw degree and timestamp columns are replaced by cyclical sin/cos features before modeling.
FEATURE_DROP_COLS = ["Timestamps", "WindDirAbs", "WindDirRel"]


# Load project paths and settings from config/config.yaml.
def load_config(config_path=CONFIG_PATH):
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found at '{path}'.")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# Resolve a path from config.yaml relative to the repository root so scripts work from any folder.
def project_path(rel_path):
    p = Path(rel_path)
    return p if p.is_absolute() else PROJECT_ROOT / p


# Load the cleaned 10-minute SCADA CSV sorted strictly in chronological order.
def load_scada(cfg=None):
    cfg = cfg or load_config()
    path = project_path(cfg["paths"]["clean_data"])
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned SCADA file not found at '{path}'. Run data_cleaning.ipynb first."
        )
    df = pd.read_csv(path, parse_dates=["Timestamps"])
    return df.sort_values("Timestamps").reset_index(drop=True)


# Convert circular angles and clock time into sin/cos pairs so wrap-around boundaries (359->0 deg, 23:50->00:00) stay smooth.
def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    required = {"Timestamps", "WindDirAbs", "WindDirRel"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    timestamps = pd.to_datetime(df["Timestamps"], errors="raise")
    out = df.copy()

    for col, prefix, min_deg, max_deg in (
        ("WindDirAbs", "wind_dir_abs", 0.0, 360.0),
        ("WindDirRel", "wind_dir_rel", -180.0, 180.0),
    ):
        deg = pd.to_numeric(df[col], errors="raise")
        if (deg.notna() & ~deg.between(min_deg, max_deg)).any():
            raise ValueError(f"{col} contains values outside [{min_deg}, {max_deg}] degrees.")
        rad = np.deg2rad(deg.to_numpy(dtype=float))
        out[f"{prefix}_sin"] = np.sin(rad)
        out[f"{prefix}_cos"] = np.cos(rad)

    hour = timestamps.dt.hour + timestamps.dt.minute / 60.0 + timestamps.dt.second / 3600.0
    hour_rad = 2.0 * np.pi * hour / 24.0
    out["hour_sin"], out["hour_cos"] = np.sin(hour_rad), np.cos(hour_rad)

    year_days = np.where(timestamps.dt.is_leap_year, 366.0, 365.0)
    doy_rad = 2.0 * np.pi * (timestamps.dt.day_of_year - 1 + hour / 24.0) / year_days
    out["doy_sin"], out["doy_cos"] = np.sin(doy_rad), np.cos(doy_rad)
    return out


# Split chronologically by date with a 6-hour purge gap so lookback windows never cross split boundaries.
def split_chronological(df, cfg=None):
    cfg = cfg or load_config()
    splits = cfg["data"]["splits"]
    purge_hours = int(cfg["data"]["purge_hours"])

    train_df = df[df["Timestamps"] <= splits["train_end"]].copy()
    val_df = df[(df["Timestamps"] >= splits["val_start"]) & (df["Timestamps"] <= splits["val_end"])].copy()
    test_df = df[(df["Timestamps"] >= splits["test_start"]) & (df["Timestamps"] <= splits["test_end"])].copy()

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("One or more chronological splits are empty. Check config/config.yaml.")

    purge_gap = pd.Timedelta(hours=purge_hours)
    if val_df["Timestamps"].min() - train_df["Timestamps"].max() < purge_gap:
        raise ValueError(f"Train/validation gap is shorter than {purge_hours} hours.")
    if test_df["Timestamps"].min() - val_df["Timestamps"].max() < purge_gap:
        raise ValueError(f"Validation/test gap is shorter than {purge_hours} hours.")
    return train_df, val_df, test_df


# Fit StandardScalers strictly on training rows so validation/test statistics never leak into training.
def scale_splits(train_df, val_df, test_df, save=False, cfg=None):
    cfg = cfg or load_config()
    train_x, train_y = train_df.drop(columns=FEATURE_DROP_COLS), train_df["Power"]
    val_x, val_y = val_df.drop(columns=FEATURE_DROP_COLS), val_df["Power"]
    test_x, test_y = test_df.drop(columns=FEATURE_DROP_COLS), test_df["Power"]

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    train_x_sc = x_scaler.fit_transform(train_x)
    val_x_sc = x_scaler.transform(val_x)
    test_x_sc = x_scaler.transform(test_x)

    # Reshape 1D target Series via .to_frame() because StandardScaler expects 2D input, then flatten back to 1D.
    train_y_sc = y_scaler.fit_transform(train_y.to_frame())[:, 0]
    val_y_sc = y_scaler.transform(val_y.to_frame())[:, 0]
    test_y_sc = y_scaler.transform(test_y.to_frame())[:, 0]

    if save:
        x_path = project_path(cfg["paths"]["x_scaler"])
        y_path = project_path(cfg["paths"]["y_scaler"])
        x_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(x_scaler, x_path)
        joblib.dump(y_scaler, y_path)

    return {
        "train_x": train_x, "val_x": val_x, "test_x": test_x,
        "train_y": train_y, "val_y": val_y, "test_y": test_y,
        "train_x_scaled": train_x_sc, "val_x_scaled": val_x_sc, "test_x_scaled": test_x_sc,
        "train_y_scaled": train_y_sc, "val_y_scaled": val_y_sc, "test_y_scaled": test_y_sc,
        "x_scaler": x_scaler, "y_scaler": y_scaler,
    }


# Keep only origin indices t whose 36-step input window and +1h target (t + 6) have zero NaNs.
def find_valid_windows(features, target, lookback=36, horizon_steps=6):
    total_span = lookback + horizon_steps
    row_ok = (~np.isnan(features).any(axis=1)) & (~np.isnan(target))
    # Rolling sum == total_span at `end` (= t + horizon_steps) ensures [t - lookback + 1 .. t + horizon_steps] has no gaps.
    valid_ends = pd.Series(row_ok).rolling(total_span).sum() == total_span
    return np.where(valid_ends.to_numpy())[0] - horizon_steps


# Run the full preprocessing pipeline: load -> cyclical features -> chronological split -> scaling -> valid windows.
def prepare_splits(cfg=None, save_scalers=False):
    cfg = cfg or load_config()
    lookback = int(cfg["data"]["lookback_steps"])
    horizon_steps = int(cfg["data"]["horizon_steps"])

    df = add_cyclical_features(load_scada(cfg))
    train_df, val_df, test_df = split_chronological(df, cfg)
    scaled = scale_splits(train_df, val_df, test_df, save=save_scalers, cfg=cfg)

    return {
        "cfg": cfg,
        "train_df": train_df, "val_df": val_df, "test_df": test_df,
        **scaled,
        "train_origins": find_valid_windows(scaled["train_x_scaled"], scaled["train_y_scaled"], lookback, horizon_steps),
        "val_origins": find_valid_windows(scaled["val_x_scaled"], scaled["val_y_scaled"], lookback, horizon_steps),
        "test_origins": find_valid_windows(scaled["test_x_scaled"], scaled["test_y_scaled"], lookback, horizon_steps),
    }


# Load the saved feature and target StandardScalers fitted during training.
def load_scalers(cfg=None):
    cfg = cfg or load_config()
    x_path = project_path(cfg["paths"]["x_scaler"])
    y_path = project_path(cfg["paths"]["y_scaler"])
    if not (x_path.exists() and y_path.exists()):
        raise FileNotFoundError(
            f"Saved scalers not found ('{x_path}', '{y_path}'). Run `python src/train.py` first."
        )
    return joblib.load(x_path), joblib.load(y_path)


# Prepare only the test split using saved training scalers (avoids loading training rows during evaluation).
def prepare_test_data(cfg=None):
    cfg = cfg or load_config()
    lookback = int(cfg["data"]["lookback_steps"])
    horizon_steps = int(cfg["data"]["horizon_steps"])

    _, _, test_df = split_chronological(load_scada(cfg), cfg)
    test_df = add_cyclical_features(test_df).reset_index(drop=True)
    test_x = test_df.drop(columns=FEATURE_DROP_COLS)
    test_y = test_df["Power"]

    x_scaler, y_scaler = load_scalers(cfg)
    test_x_sc = x_scaler.transform(test_x)
    test_y_sc = y_scaler.transform(test_y.to_frame())[:, 0]

    return {
        "cfg": cfg,
        "test_df": test_df,
        "test_x": test_x,
        "test_y": test_y,
        "test_x_scaled": test_x_sc,
        "test_y_scaled": test_y_sc,
        "test_origins": find_valid_windows(test_x_sc, test_y_sc, lookback, horizon_steps),
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
    }


# Build 1D actual +1h power and naive persistence arrays in real kW for evaluation.
def build_targets(power_values, origin_positions, horizon_steps=6):
    power_arr = np.asarray(power_values, dtype=np.float64)
    origins = np.asarray(origin_positions, dtype=np.int64)
    y_true = power_arr[origins + horizon_steps]
    y_persist = power_arr[origins]
    return y_true, y_persist


# PyTorch Dataset that slices a 36-step input window and one +1h target on demand to keep RAM low.
class ScadaDataset(Dataset):
    def __init__(self, features, target, origin_positions, lookback=36, horizon_steps=6):
        self.features = np.asarray(features, dtype=np.float32)
        self.target = np.asarray(target, dtype=np.float32)
        self.origin_positions = np.asarray(origin_positions, dtype=np.int64)
        self.lookback = int(lookback)
        self.horizon_steps = int(horizon_steps)

    def __len__(self):
        return len(self.origin_positions)

    def __getitem__(self, idx):
        t = int(self.origin_positions[idx])
        # Use the previous 36 observations [t - 35 .. t] to predict power 1 hour ahead (t + 6).
        x = self.features[t - self.lookback + 1 : t + 1]
        # Shape (1,) matches the model's (batch, 1) output tensor directly in SmoothL1Loss.
        y = np.array([self.target[t + self.horizon_steps]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)
