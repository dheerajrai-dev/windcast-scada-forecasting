"""Generate the 4 1-hour-ahead analysis figures from cleaned data and 2-seed test predictions."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .dataset import load_config, prepare_test_data, project_path
except ImportError:
    from dataset import load_config, prepare_test_data, project_path

MODEL_ORDER = ["Persistence", "Ridge", "LightGBM", "LSTM", "GRU"]
MODEL_COLORS = {
    "Persistence": "#64748b",
    "Ridge": "#d97706",
    "LightGBM": "#0f766e",
    "LSTM": "#1d4ed8",
    "GRU": "#dc2626",
}


# Load confirmed Pitch >= 80 deg fault rows, caching a small CSV for fast replotting.
def load_pitch_faults(cfg):
    fault_cache = project_path(cfg["paths"]["pitch_faults"])
    raw_xlsx = project_path(cfg["paths"]["raw_data"])

    if fault_cache.exists():
        return pd.read_csv(fault_cache)
    if not raw_xlsx.exists():
        return pd.DataFrame(columns=["WindSpeed", "Power"])

    print("Extracting Pitch >= 80 deg fault rows from raw Excel (one-time cache)...")
    raw_df = pd.read_excel(raw_xlsx, usecols=["WindSpeed", "Power", "Pitch"])
    fault_mask = (raw_df["Pitch"] >= 80.0) & raw_df["WindSpeed"].between(0, 30) & raw_df["Power"].between(-20, 900)
    fault_df = raw_df.loc[fault_mask, ["WindSpeed", "Power"]].copy()
    fault_cache.parent.mkdir(parents=True, exist_ok=True)
    fault_df.to_csv(fault_cache, index=False)
    return fault_df


# Chart 1: Plot cleaned normal power curve vs. filtered Pitch >= 80 deg fault states.
def plot_power_curve_audit(cfg):
    clean_df = pd.read_csv(project_path(cfg["paths"]["clean_data"]), usecols=["WindSpeed", "Power"]).dropna()
    fault_df = load_pitch_faults(cfg)
    fig_dir = project_path(cfg["paths"]["figures_dir"])

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.scatter(
        clean_df["WindSpeed"], clean_df["Power"],
        s=3, alpha=0.15, color="#1d4ed8", label="Cleaned Normal Operation", rasterized=True,
    )
    if not fault_df.empty:
        ax.scatter(
            fault_df["WindSpeed"], fault_df["Power"],
            s=6, alpha=0.35, color="#f97316", label="Filtered Faults (Pitch >= 80 deg)", rasterized=True,
        )
    ax.axhline(float(cfg["data"]["rated_power_kw"]), color="#dc2626", linestyle="--", linewidth=1.4, label="850 kW Rated Capacity")

    ax.set_title("Vestas V52 Power Curve Audit: Normal Operation vs. Blade-Pitch Faults")
    ax.set_xlabel("Wind Speed (m/s)")
    ax.set_ylabel("Active Power (kW)")
    ax.set_xlim(0, 28)
    ax.set_ylim(-30, 900)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", markerscale=2.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "01_power_curve_audit.png", dpi=150)
    plt.close(fig)


# Chart 2: Compare +1h Test RMSE (kW) and Persistence Skill Score across baselines, LSTM, and GRU.
def plot_model_comparison(cfg):
    results_dir = project_path(cfg["paths"]["results_dir"])
    fig_dir = project_path(cfg["paths"]["figures_dir"])
    df = pd.read_csv(results_dir / "model_comparison_summary.csv").set_index("Model").loc[MODEL_ORDER]

    x = np.arange(len(MODEL_ORDER))
    colors = [MODEL_COLORS[m] for m in MODEL_ORDER]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)

    ax1.bar(x, df["RMSE_Mean"], yerr=df["RMSE_Std"], capsize=4, color=colors, alpha=0.9)
    ax1.set_title("+1h Forecast Test RMSE (Mean +/- Std, 2 Seeds)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODEL_ORDER, rotation=15, ha="right")
    ax1.set_ylabel("RMSE (kW)")
    ax1.grid(True, axis="y", alpha=0.3)

    skill_models = MODEL_ORDER[1:]
    sx = np.arange(len(skill_models))
    sub = df.loc[skill_models]
    ax2.bar(sx, sub["Skill_Mean"], yerr=sub["Skill_Std"], capsize=4, color=[MODEL_COLORS[m] for m in skill_models], alpha=0.9)
    ax2.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.2)
    ax2.set_title("+1h Persistence Skill Score (Higher is Better)")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(skill_models, rotation=15, ha="right")
    ax2.set_ylabel("Skill Score (1 - RMSE / RMSE_persist)")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(fig_dir / "02_model_comparison_1h.png", dpi=150)
    plt.close(fig)


# Chart 3: Plot a 48-hour volatile test slice (+1h ahead) comparing actual and predicted power.
def plot_storm_ramp_overlay(cfg):
    results_dir = project_path(cfg["paths"]["results_dir"])
    fig_dir = project_path(cfg["paths"]["figures_dir"])
    horizon_steps = int(cfg["data"]["horizon_steps"])
    data = prepare_test_data(cfg)
    test_origins = data["test_origins"]

    # Shift origins by +6 steps (1 hour) so timestamps match the actual +1h target being predicted.
    target_ts = data["test_df"]["Timestamps"].iloc[test_origins + horizon_steps].reset_index(drop=True)
    y_actual = data["test_y"].to_numpy()[test_origins + horizon_steps]

    diffs = pd.Series(y_actual).diff().abs()
    best_start, best_var = 0, -1.0
    for i in range(0, len(y_actual) - 288, 12):
        if (target_ts.iloc[i + 287] - target_ts.iloc[i]) == pd.Timedelta(hours=47, minutes=50):
            total_var = float(diffs.iloc[i : i + 288].sum())
            if total_var > best_var:
                best_var, best_start = total_var, i

    sl = slice(best_start, best_start + 288)
    ts_slice = target_ts.iloc[sl]

    pred_specs = [
        ("Persistence", "persistence_test.npy", MODEL_COLORS["Persistence"], ":", 1.5),
        ("LightGBM", "lightgbm_test.npy", MODEL_COLORS["LightGBM"], "--", 1.5),
        ("LSTM (seed 42)", "lstm_seed42_test.npy", MODEL_COLORS["LSTM"], "-", 1.6),
        ("GRU (seed 42)", "gru_seed42_test.npy", MODEL_COLORS["GRU"], "-.", 1.6),
    ]
    traces = [("Actual Power", y_actual[sl], "#0f172a", "-", 2.0)]
    for label, filename, color, ls, lw in pred_specs:
        arr = np.load(results_dir / filename).reshape(-1)
        if len(arr) != len(test_origins):
            raise ValueError(f"{filename} has {len(arr)} rows, expected {len(test_origins)}.")
        traces.append((label, arr[sl], color, ls, lw))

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
    fig.savefig(fig_dir / "03_storm_ramp_overlay.png", dpi=150)
    plt.close(fig)


# Chart 4: Compare +1h Calm vs. Steep Wind-Ramp RMSE across all models.
def plot_ramp_analysis(cfg):
    results_dir = project_path(cfg["paths"]["results_dir"])
    fig_dir = project_path(cfg["paths"]["figures_dir"])
    ramp_df = pd.read_csv(results_dir / "ramp_event_analysis.csv")

    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    x = np.arange(len(MODEL_ORDER))
    width = 0.36

    calm = [ramp_df[(ramp_df["Model"] == m) & (ramp_df["Slice"] == "Calm (<150 kW)")]["RMSE"].iloc[0] for m in MODEL_ORDER]
    ramp = [ramp_df[(ramp_df["Model"] == m) & (ramp_df["Slice"] == "Steep Ramp (>=150 kW)")]["RMSE"].iloc[0] for m in MODEL_ORDER]

    ax.bar(x - width / 2, calm, width, color="#3b82f6", label="Calm (<150 kW change)")
    ax.bar(x + width / 2, ramp, width, color="#ef4444", label="Steep Ramp (>=150 kW change)")
    ax.set_title("+1h Forecast RMSE: Calm vs. Steep Wind-Ramp Windows")
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=15, ha="right")
    ax.set_ylabel("RMSE (kW)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout()
    fig.savefig(fig_dir / "04_ramp_analysis.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    cfg = load_config()
    project_path(cfg["paths"]["figures_dir"]).mkdir(parents=True, exist_ok=True)
    plot_power_curve_audit(cfg)
    plot_model_comparison(cfg)
    plot_storm_ramp_overlay(cfg)
    plot_ramp_analysis(cfg)
    print(f"Saved all 4 figures to {project_path(cfg['paths']['figures_dir'])}/")
