import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

if __package__:
    from .dataset import DatasetPipeline
else:
    from dataset import DatasetPipeline


RAW_XLSX = "Data/raw/VestasV52_10_min_raw_SCADA_DkIT 30_Jan2006-12_Mar2020.xlsx"
CLEAN_CSV = "Data/processed/clean_scada.csv"
FAULT_CACHE = "Data/processed/pitch_faults.csv"
FIG_DIR = "figures"

MODEL_LABELS = {
    "Persistence": "Persistence",
    "Ridge": "Ridge",
    "LightGBM": "LightGBM",
    "lstm_h64": "LSTM-64",
    "gru_h64": "GRU-64",
    "gru_h75": "GRU-75 (Matched)",
}

MODEL_COLORS = {
    "Persistence": "#64748b",
    "Ridge": "#d97706",
    "LightGBM": "#0f766e",
    "lstm_h64": "#1d4ed8",
    "gru_h64": "#7c3aed",
    "gru_h75": "#dc2626",
}


def load_pitch_faults():
    """Load confirmed Pitch >= 80 deg fault rows, caching a tiny CSV for fast replotting."""
    if os.path.exists(FAULT_CACHE):
        return pd.read_csv(FAULT_CACHE)

    if not os.path.exists(RAW_XLSX):
        return pd.DataFrame(columns=["WindSpeed", "Power"])

    print("Extracting Pitch >= 80 deg fault rows from raw Excel (one-time cache)...")
    raw_df = pd.read_excel(RAW_XLSX, usecols=["WindSpeed", "Power", "Pitch"])
    fault_mask = (raw_df["Pitch"] >= 80.0) & raw_df["WindSpeed"].between(0, 30) & raw_df["Power"].between(-20, 900)
    fault_df = raw_df.loc[fault_mask, ["WindSpeed", "Power"]].copy()
    os.makedirs(os.path.dirname(FAULT_CACHE), exist_ok=True)
    fault_df.to_csv(FAULT_CACHE, index=False)
    return fault_df


def plot_power_curve_audit():
    """Chart 1: Cleaned normal operation vs filtered Pitch >= 80 deg fault states."""
    clean_df = pd.read_csv(CLEAN_CSV, usecols=["WindSpeed", "Power"]).dropna()
    fault_df = load_pitch_faults()

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.scatter(
        clean_df["WindSpeed"], clean_df["Power"],
        s=3, alpha=0.15, color="#1d4ed8", label="Cleaned Normal Operation", rasterized=True
    )
    if not fault_df.empty:
        ax.scatter(
            fault_df["WindSpeed"], fault_df["Power"],
            s=6, alpha=0.35, color="#f97316", label="Filtered Faults (Pitch >= 80 deg)", rasterized=True
        )
    ax.axhline(850, color="#dc2626", linestyle="--", linewidth=1.4, label="850 kW Rated Capacity")

    ax.set_title("Vestas V52 Power Curve Audit: Normal Operation vs. Blade-Pitch Faults")
    ax.set_xlabel("Wind Speed (m/s)")
    ax.set_ylabel("Active Power (kW)")
    ax.set_xlim(0, 28)
    ax.set_ylim(-30, 900)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", markerscale=2.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "01_power_curve_audit.png"), dpi=150)
    plt.close(fig)


def plot_horizon_skill_rmse():
    """Chart 2: Test RMSE (kW) and Persistence Skill Score across all 5 horizons."""
    df = pd.read_csv("results/model_comparison_summary.csv")
    horizons = ["+10m", "+30m", "+1h", "+3h", "+6h"]
    x = np.arange(len(horizons))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)

    for model_name in MODEL_LABELS:
        sub = df[df["Model"] == model_name].set_index("Horizon").loc[horizons]
        color = MODEL_COLORS[model_name]
        label = MODEL_LABELS[model_name]

        rmse_err = sub["RMSE_Std"].to_numpy() if sub["RMSE_Std"].max() > 0 else None
        ax1.errorbar(
            x, sub["RMSE_Mean"], yerr=rmse_err, marker="o", capsize=3,
            linewidth=1.8, color=color, label=label
        )

        if model_name != "Persistence":
            skill_err = sub["Skill_Std"].to_numpy() if sub["Skill_Std"].max() > 0 else None
            ax2.errorbar(
                x, sub["Skill_Mean"], yerr=skill_err, marker="o", capsize=3,
                linewidth=1.8, color=color, label=label
            )

    ax1.set_title("Test RMSE by Forecast Horizon (Mean +/- Std, 3 Seeds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(horizons)
    ax1.set_xlabel("Forecast Horizon")
    ax1.set_ylabel("RMSE (kW)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    ax2.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.2, label="Persistence (0.0)")
    ax2.set_title("Persistence Skill Score by Horizon (Higher is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(horizons)
    ax2.set_xlabel("Forecast Horizon")
    ax2.set_ylabel("Skill Score (1 - RMSE / RMSE_persist)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "02_horizon_skill_rmse.png"), dpi=150)
    plt.close(fig)


def plot_storm_ramp_overlay():
    """Chart 3: 48-hour volatile test slice (+1h horizon) comparing key models."""
    data = DatasetPipeline().prepare_splits()
    te_o = data["te_o"]

    # Target at +1h (step h=6, column index 2)
    target_ts = data["test_df"]["Timestamps"].iloc[te_o + 6].reset_index(drop=True)
    y_actual = data["te_y"].to_numpy()[te_o + 6]

    # Pick the contiguous 48-hour (288-step) window with largest total power variation
    diffs = pd.Series(y_actual).diff().abs()
    best_start, best_var = 0, -1.0
    for i in range(0, len(y_actual) - 288, 12):
        if (target_ts.iloc[i + 287] - target_ts.iloc[i]) == pd.Timedelta(hours=47, minutes=50):
            total_var = float(diffs.iloc[i : i + 288].sum())
            if total_var > best_var:
                best_var = total_var
                best_start = i

    sl = slice(best_start, best_start + 288)
    ts_slice = target_ts.iloc[sl]

    traces = [
        ("Actual Power", y_actual[sl], "#0f172a", "-", 2.0),
        ("Persistence", np.load("results/persistence_test.npy")[sl, 2], MODEL_COLORS["Persistence"], ":", 1.5),
        ("LightGBM", np.load("results/lightgbm_test.npy")[sl, 2], MODEL_COLORS["LightGBM"], "--", 1.5),
        ("LSTM-64 (seed 42)", np.load("results/lstm_h64_seed42_test.npy")[sl, 2], MODEL_COLORS["lstm_h64"], "-", 1.5),
        ("GRU-75 Matched (seed 42)", np.load("results/gru_h75_seed42_test.npy")[sl, 2], MODEL_COLORS["gru_h75"], "-.", 1.5),
    ]

    fig, ax = plt.subplots(figsize=(12, 4.8), dpi=150)
    for label, vals, color, ls, lw in traces:
        ax.plot(ts_slice, vals, label=label, color=color, linestyle=ls, linewidth=lw, alpha=0.9)

    ax.set_title("48-Hour Volatile Storm-Ramp Window (+1h Forecast Horizon)")
    ax.set_xlabel("Timestamp (UTC)")
    ax.set_ylabel("Active Power (kW)")
    ax.set_ylim(-20, 900)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d\n%H:%M"))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "03_storm_ramp_overlay.png"), dpi=150)
    plt.close(fig)


def plot_ramp_and_efficiency():
    """Chart 4: Calm vs Steep-Ramp RMSE (+1h) and Parameter-Efficiency trade-off."""
    ramp_df = pd.read_csv("results/ramp_event_analysis.csv")
    runs_df = pd.read_csv("results/experiment_runs.csv")
    base_df = pd.read_csv("results/baselines_test.csv")

    models = list(MODEL_LABELS.keys())
    h1 = ramp_df[ramp_df["Horizon"] == "+1h"]
    calm_rmse = [h1[(h1["Model"] == m) & (h1["Slice"] == "Calm (<150 kW)")]["RMSE"].iloc[0] for m in models]
    steep_rmse = [h1[(h1["Model"] == m) & (h1["Slice"] == "Steep Ramp (>=150 kW)")]["RMSE"].iloc[0] for m in models]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5), dpi=150)

    x = np.arange(len(models))
    width = 0.36
    ax1.bar(x - width / 2, calm_rmse, width, color="#3b82f6", label="Calm (<150 kW change)")
    ax1.bar(x + width / 2, steep_rmse, width, color="#ef4444", label="Steep Ramp (>=150 kW change)")
    ax1.set_title("+1h Forecast RMSE: Calm vs. Steep Wind-Ramp Windows")
    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in models], rotation=18, ha="right")
    ax1.set_ylabel("RMSE (kW)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right panel: Param count vs Mean Overall Test RMSE (with epoch speed annotation)
    summary = runs_df.groupby("model_name").agg(
        params=("param_count", "first"),
        rmse_mean=("test_rmse", "mean"),
        sec_epoch=("sec_per_epoch", "mean"),
        lat_ms=("inference_ms_per_batch", "mean"),
    )

    for model_name in ["gru_h64", "lstm_h64", "gru_h75"]:
        row = summary.loc[model_name]
        ax2.scatter(
            row["params"] / 1000.0, row["rmse_mean"],
            s=row["sec_epoch"] * 10, color=MODEL_COLORS[model_name], alpha=0.85, edgecolors="#0f172a"
        )
        ax2.annotate(
            f"{MODEL_LABELS[model_name]}\n({row['sec_epoch']:.1f}s/ep, {row['lat_ms']:.1f}ms)",
            xy=(row["params"] / 1000.0, row["rmse_mean"]),
            xytext=(8, -4), textcoords="offset points", fontsize=8.5
        )

    lgbm_overall = float(base_df[base_df["Model"] == "LightGBM"]["RMSE"].mean())
    ax2.axhline(
        lgbm_overall,
        color=MODEL_COLORS["LightGBM"],
        linestyle="--",
        linewidth=1.3,
        label=f"LightGBM Mean RMSE ({lgbm_overall:.2f} kW)",
    )

    ax2.set_title("Model Size vs. Overall Test RMSE (Bubble = Sec/Epoch)")
    ax2.set_xlabel("Trainable Parameters (Thousands)")
    ax2.set_ylabel("Mean Overall Test RMSE Across 5 Horizons (kW)")
    ax2.set_xlim(39, 66)
    ax2.set_ylim(99.8, 102.2)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "04_ramp_and_efficiency.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_power_curve_audit()
    plot_horizon_skill_rmse()
    plot_storm_ramp_overlay()
    plot_ramp_and_efficiency()
    print("Saved all 4 figures to figures/")
