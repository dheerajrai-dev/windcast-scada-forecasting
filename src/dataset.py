import os
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


class DatasetPipeline:
    def __init__(self, data_path="Data/processed/clean_scada.csv"):
        self.data_path = data_path
        self.x_scaler = None
        self.y_scaler = None

    def load_data(self):
        """Load the cleaned SCADA CSV sorted chronologically."""
        data = pd.read_csv(self.data_path, parse_dates=["Timestamps"])
        return data.sort_values("Timestamps").reset_index(drop=True)

    def cyclic_feature_engineering(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add causal sin/cos encodings for wind direction and time of day/year."""
        required = {"Timestamps", "WindDirAbs", "WindDirRel"}
        missing = required.difference(data.columns)
        if missing:
            raise ValueError(f"Missing required columns for cyclical features: {', '.join(sorted(missing))}")

        timestamps = pd.to_datetime(data["Timestamps"], errors="raise")
        result = data.copy()

        for col, prefix, min_deg, max_deg in (
            ("WindDirAbs", "wind_dir_abs", 0.0, 360.0),
            ("WindDirRel", "wind_dir_rel", -180.0, 180.0),
        ):
            direction = pd.to_numeric(data[col], errors="raise")
            if (direction.notna() & ~direction.between(min_deg, max_deg)).any():
                raise ValueError(f"{col} contains values outside [{min_deg}, {max_deg}] degrees.")
            radians = np.deg2rad(direction.to_numpy(dtype=float))
            result[f"{prefix}_sin"] = np.sin(radians)
            result[f"{prefix}_cos"] = np.cos(radians)

        hour = timestamps.dt.hour + timestamps.dt.minute / 60.0 + timestamps.dt.second / 3600.0
        hour_rad = 2.0 * np.pi * hour / 24.0
        result["hour_sin"] = np.sin(hour_rad)
        result["hour_cos"] = np.cos(hour_rad)

        year_days = np.where(timestamps.dt.is_leap_year, 366.0, 365.0)
        doy_rad = 2.0 * np.pi * (timestamps.dt.day_of_year - 1 + hour / 24.0) / year_days
        result["doy_sin"] = np.sin(doy_rad)
        result["doy_cos"] = np.cos(doy_rad)

        return result

    def chronological_split(self, data):
        """Split data chronologically into Train, Val, and Test with 6-hour purge gaps."""
        train_data = data[data["Timestamps"] <= "2015-12-31 23:50:00"].copy()
        val_data = data[
            (data["Timestamps"] >= "2016-01-01 06:00:00")
            & (data["Timestamps"] <= "2016-12-31 23:50:00")
        ].copy()
        test_data = data[
            (data["Timestamps"] >= "2017-01-01 06:00:00")
            & (data["Timestamps"] <= "2018-09-30 23:50:00")
        ].copy()

        if train_data.empty:
            raise ValueError("The training split is empty. Check the training cutoff date.")
        if val_data.empty:
            raise ValueError("The validation split is empty. Check the validation date range.")
        if test_data.empty:
            raise ValueError("The test split is empty. Check the test date range.")
        if val_data["Timestamps"].min() - train_data["Timestamps"].max() < pd.Timedelta(hours=6):
            raise ValueError("The train/validation split gap is shorter than 6 hours.")
        if test_data["Timestamps"].min() - val_data["Timestamps"].max() < pd.Timedelta(hours=6):
            raise ValueError("The validation/test split gap is shorter than 6 hours.")

        return train_data, val_data, test_data

    def feature_split(self, train_data, val_data, test_data):
        """Separate numeric model inputs from raw angle/timestamp columns and Power target."""
        drop_cols = ["Timestamps", "WindDirAbs", "WindDirRel"]
        return (
            (train_data.drop(columns=drop_cols), train_data["Power"]),
            (val_data.drop(columns=drop_cols), val_data["Power"]),
            (test_data.drop(columns=drop_cols), test_data["Power"]),
        )

    def scale_features(self, train_features, val_features, test_features):
        """Fit StandardScaler on Train features only and transform all splits."""
        self.x_scaler = StandardScaler()
        return (
            self.x_scaler.fit_transform(train_features),
            self.x_scaler.transform(val_features),
            self.x_scaler.transform(test_features),
        )

    def scale_target(self, train_target, val_target, test_target):
        """Fit StandardScaler on Train target only and transform all splits."""
        self.y_scaler = StandardScaler()
        return (
            self.y_scaler.fit_transform(train_target.to_frame())[:, 0],
            self.y_scaler.transform(val_target.to_frame())[:, 0],
            self.y_scaler.transform(test_target.to_frame())[:, 0],
        )

    def save_scalers(self, output_dir="Data/processed"):
        """Save fitted x_scaler and y_scaler using joblib."""
        if self.x_scaler is None or self.y_scaler is None:
            raise ValueError("Fit x_scaler and y_scaler before saving.")
        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.x_scaler, os.path.join(output_dir, "x_scaler.joblib"))
        joblib.dump(self.y_scaler, os.path.join(output_dir, "y_scaler.joblib"))

    def find_valid_windows(self, features, target, lookback=36, horizons=(1, 3, 6, 18, 36)):
        """Return origin indices t whose full lookback and future horizons contain no NaNs."""
        max_h = max(horizons)
        total_span = lookback + max_h
        row_ok = (~np.isnan(features).any(axis=1)) & (~np.isnan(target))
        valid_ends = pd.Series(row_ok).rolling(total_span).sum() == total_span
        return np.where(valid_ends.values)[0] - max_h

    def prepare_splits(self, lookback=36, horizons=(1, 3, 6, 18, 36)):
        """Run load -> cyclical features -> split -> scale -> valid windows in one call."""
        df = self.cyclic_feature_engineering(self.load_data())
        train_df, val_df, test_df = self.chronological_split(df)
        (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = self.feature_split(train_df, val_df, test_df)

        tr_x_sc, va_x_sc, te_x_sc = self.scale_features(tr_x, va_x, te_x)
        tr_y_sc, va_y_sc, te_y_sc = self.scale_target(tr_y, va_y, te_y)

        return {
            "train_df": train_df, "val_df": val_df, "test_df": test_df,
            "tr_x": tr_x, "va_x": va_x, "te_x": te_x,
            "tr_y": tr_y, "va_y": va_y, "te_y": te_y,
            "tr_x_sc": tr_x_sc, "va_x_sc": va_x_sc, "te_x_sc": te_x_sc,
            "tr_y_sc": tr_y_sc, "va_y_sc": va_y_sc, "te_y_sc": te_y_sc,
            "tr_o": self.find_valid_windows(tr_x_sc, tr_y_sc, lookback, horizons),
            "va_o": self.find_valid_windows(va_x_sc, va_y_sc, lookback, horizons),
            "te_o": self.find_valid_windows(te_x_sc, te_y_sc, lookback, horizons),
        }


class ScadaDataset(Dataset):
    """PyTorch Dataset that slices (lookback, num_features) and (num_horizons,) on demand."""

    def __init__(self, features, target, origin_positions, lookback=36, horizons=(1, 3, 6, 18, 36)):
        self.features = np.array(features, dtype=np.float32)
        self.target = np.array(target, dtype=np.float32)
        self.origin_positions = origin_positions
        self.lookback = lookback
        self.horizons = list(horizons)

    def __len__(self):
        return len(self.origin_positions)

    def __getitem__(self, idx):
        t = int(self.origin_positions[idx])
        x_window = self.features[t - self.lookback + 1 : t + 1]
        y_window = self.target[[t + h for h in self.horizons]]
        return torch.from_numpy(x_window), torch.from_numpy(y_window)
