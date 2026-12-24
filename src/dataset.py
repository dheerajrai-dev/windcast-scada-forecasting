import os
import joblib
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class DatasetPipeline:
    def __init__(self, data_path="Data/processed/clean_scada.csv"):
        self.data_path = data_path
        self.x_scaler = None
        self.y_scaler = None

    def load_data(self):
        """
        Load the dataset from the specified path.

        Returns:
            pd.DataFrame: The loaded dataset with Timestamps parsed and sorted.
        """
        try:
            # Parse Timestamps as real datetime values and sort oldest-to-newest
            data = pd.read_csv(self.data_path, parse_dates=["Timestamps"])
            data = data.sort_values("Timestamps").reset_index(drop=True)
            return data
        
        except FileNotFoundError:
            print(f"File not found at {self.data_path}. Please check the path.")
            return None

    def cyclic_feature_engineering(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Add cyclical encodings for wind direction and timestamp to the SCADA data.

        Each output row uses only its own timestamp and wind-direction readings, so
        no future observations are used. Existing columns and source NaNs are kept.
        """
        required_columns = {"Timestamps", "WindDirAbs", "WindDirRel"}
        missing_columns = required_columns.difference(data.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"Missing required columns for cyclical features: {missing}")

        timestamps = pd.to_datetime(data["Timestamps"], errors="raise")
        result = data.copy()

        for column, feature_prefix, minimum, maximum in (
            ("WindDirAbs", "wind_dir_abs", 0.0, 360.0),
            ("WindDirRel", "wind_dir_rel", -180.0, 180.0),
        ):
            direction = pd.to_numeric(data[column], errors="raise")
            invalid = direction.notna() & ~direction.between(minimum, maximum)
            if invalid.any():
                raise ValueError(
                    f"{column} contains values outside the valid range "
                    f"[{minimum}, {maximum}] degrees."
                )

            radians = np.deg2rad(direction.to_numpy(dtype=float))
            result[f"{feature_prefix}_sin"] = np.sin(radians)
            result[f"{feature_prefix}_cos"] = np.cos(radians)

        hour = (
            timestamps.dt.hour
            + timestamps.dt.minute / 60.0
            + timestamps.dt.second / 3600.0
            + timestamps.dt.microsecond / 3_600_000_000.0
        )
        hour_radians = 2.0 * np.pi * hour / 24.0
        result["hour_sin"] = np.sin(hour_radians)
        result["hour_cos"] = np.cos(hour_radians)

        fraction_of_day = (
            timestamps.dt.hour * 3600.0
            + timestamps.dt.minute * 60.0
            + timestamps.dt.second
            + timestamps.dt.microsecond / 1_000_000.0
        ) / 86_400.0
        year_length = np.where(timestamps.dt.is_leap_year, 366.0, 365.0)
        day_of_year_phase = (
            timestamps.dt.day_of_year - 1 + fraction_of_day
        ) / year_length
        year_radians = 2.0 * np.pi * day_of_year_phase
        result["doy_sin"] = np.sin(year_radians)
        result["doy_cos"] = np.cos(year_radians)

        return result

    def chronological_split(self, data):
        """
        Split the dataset into training, validation, and testing sets chronologically
        with a 6-hour purge gap between splits.

        Train: 2006-01-30 to 2015-12-31 23:50
        Val:   2016-01-01 06:00 to 2016-12-31 23:50 (6h gap after Train)
        Test:  2017-01-01 06:00 to 2018-09-30 23:50 (6h gap after Val)
        """
        if data is None:
            print("No data to split. Please load the data first.")
            return None, None, None

        # Use the exact column name 'Timestamps' and leave 6 hours empty at each boundary
        train_data = data[data["Timestamps"] <= "2015-12-31 23:50:00"].copy()

        val_data = data[
            (data["Timestamps"] >= "2016-01-01 06:00:00")
            & (data["Timestamps"] <= "2016-12-31 23:50:00")
        ].copy()

        test_data = data[
            (data["Timestamps"] >= "2017-01-01 06:00:00")
            & (data["Timestamps"] <= "2018-09-30 23:50:00")
        ].copy()

        # Verify at least a 6-hour gap exists between consecutive splits
        assert (val_data["Timestamps"].min() - train_data["Timestamps"].max()) >= pd.Timedelta(hours=6)
        assert (test_data["Timestamps"].min() - val_data["Timestamps"].max()) >= pd.Timedelta(hours=6)

        return train_data, val_data, test_data

    def feature_split(self, train_data, val_data, test_data):
        """
        Split the datasets into input features and the target variable ('Power').

        Note: 'Timestamps' is excluded from features because it is a date, not a sensor number.
            'WindDirAbs' and 'WindDirRel' are excluded because they are cyclic and have been encoded into sine/cosine features.
            'Power' stays inside features (as past power at time t) and is also the target.
        """
        target = "Power"

        # Exclude Timestamps from model inputs; keep all numeric sensor columns
        train_features = train_data.drop(columns=["Timestamps","WindDirAbs","WindDirRel"])
        train_target = train_data[target]

        val_features = val_data.drop(columns=["Timestamps","WindDirAbs","WindDirRel"])
        val_target = val_data[target]

        test_features = test_data.drop(columns=["Timestamps","WindDirAbs","WindDirRel"])
        test_target = test_data[target]

        return (train_features, train_target), (val_features, val_target), (test_features, test_target)

    def scale_features(self, train_features, val_features, test_features):
        """
        Scale the features using StandardScaler fit on training data only.
        """
        self.x_scaler = StandardScaler()

        # Fit ONLY on training data, then transform validation and test (NaNs stay NaN)
        train_scaled = self.x_scaler.fit_transform(train_features)
        val_scaled = self.x_scaler.transform(val_features)
        test_scaled = self.x_scaler.transform(test_features)

        return train_scaled, val_scaled, test_scaled

    def scale_target(self, train_target, val_target, test_target):
        """
        Scale the target ('Power') using StandardScaler fit on training data only.
        """
        self.y_scaler = StandardScaler()

        # StandardScaler expects a 2D table, so convert Series -> 2D with .to_frame(), then take [:, 0]
        train_y = self.y_scaler.fit_transform(train_target.to_frame())[:, 0]
        val_y = self.y_scaler.transform(val_target.to_frame())[:, 0]
        test_y = self.y_scaler.transform(test_target.to_frame())[:, 0]

        return train_y, val_y, test_y

    def save_scalers(self, output_dir="Data/processed"):
        """
        Save the fitted x_scaler and y_scaler to disk using joblib.
        """
        if self.x_scaler is None or self.y_scaler is None:
            raise ValueError("Fit x_scaler and y_scaler before saving.")

        os.makedirs(output_dir, exist_ok=True)
        joblib.dump(self.x_scaler, os.path.join(output_dir, "x_scaler.joblib"))
        joblib.dump(self.y_scaler, os.path.join(output_dir, "y_scaler.joblib"))

    def find_valid_windows(self, features, target, lookback=36, horizons=(1, 3, 6, 18, 36)):
        """
        Find all forecast origin indices t where the 36-step history and all future horizons
        have zero NaN values (so no window crosses a gap, outage, or split boundary).
        """
        max_horizon = max(horizons)
        total_span = lookback + max_horizon

        # Check which rows have zero NaNs in both features and target
        row_ok = (~np.isnan(features).any(axis=1)) & (~np.isnan(target))

        # A window ending at (t + max_horizon) is valid only if all 72 steps are True
        valid_ends = pd.Series(row_ok).rolling(total_span).sum() == total_span
        end_positions = np.where(valid_ends.values)[0]
        origin_positions = end_positions - max_horizon

        return origin_positions


class ScadaDataset(Dataset):
    """Simple PyTorch Dataset that slices (lookback, num_features) and (num_horizons,) on demand."""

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

        # Past 36 steps ending at current time t: shape (36, num_features)
        x_window = self.features[t - self.lookback + 1 : t + 1]

        # Future 5 power steps (+10m, +30m, +1h, +3h, +6h): shape (5,)
        y_window = self.target[[t + h for h in self.horizons]]

        return torch.from_numpy(x_window), torch.from_numpy(y_window)


if __name__ == "__main__":
    # Quick check to see each step of DatasetPipeline working
    pipeline = DatasetPipeline()
    df = pipeline.load_data()
    df = pipeline.cyclic_feature_engineering(df)
    train_df, val_df, test_df = pipeline.chronological_split(df)

    print("Train:", train_df["Timestamps"].min(), "to", train_df["Timestamps"].max(), "| rows:", len(train_df))
    print("Val:  ", val_df["Timestamps"].min(), "to", val_df["Timestamps"].max(), "| rows:", len(val_df))
    print("Test: ", test_df["Timestamps"].min(), "to", test_df["Timestamps"].max(), "| rows:", len(test_df))

    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = pipeline.feature_split(train_df, val_df, test_df)
    tr_x_sc, va_x_sc, te_x_sc = pipeline.scale_features(tr_x, va_x, te_x)
    tr_y_sc, va_y_sc, te_y_sc = pipeline.scale_target(tr_y, va_y, te_y)
    pipeline.save_scalers("Data/processed")
    print("Saved x_scaler.joblib and y_scaler.joblib to Data/processed")

    tr_origins = pipeline.find_valid_windows(tr_x_sc, tr_y_sc)
    va_origins = pipeline.find_valid_windows(va_x_sc, va_y_sc)
    te_origins = pipeline.find_valid_windows(te_x_sc, te_y_sc)
    print(f"Valid windows -> Train: {len(tr_origins):,} | Val: {len(va_origins):,} | Test: {len(te_origins):,}")

    train_dataset = ScadaDataset(tr_x_sc, tr_y_sc, tr_origins)
    sample_x, sample_y = train_dataset[0]
    print("Sample window shapes -> X:", tuple(sample_x.shape), "| y:", tuple(sample_y.shape))
    print("Any NaN in sample window -> X:", bool(torch.isnan(sample_x).any()), "| y:", bool(torch.isnan(sample_y).any()))
