"""Train 2-seed 1-hour-ahead LSTM and GRU models, select one final model on validation RMSE, and evaluate."""

import json
from pathlib import Path
import random
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from .dataset import ScadaDataset, build_targets, load_config, prepare_splits, project_path
    from .evaluate import evaluate
    from .models import WindForecaster, load_trained_model
except ImportError:
    from dataset import ScadaDataset, build_targets, load_config, prepare_splits, project_path
    from evaluate import evaluate
    from models import WindForecaster, load_trained_model


# Set Python, NumPy, and PyTorch seeds so weight initialization and DataLoader shuffling are reproducible.
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Wrap scaled features, scaled targets, and valid window origins into a PyTorch DataLoader.
def make_dataloader(x_scaled, y_scaled, origins, cfg, shuffle=False):
    dataset = ScadaDataset(
        x_scaled,
        y_scaled,
        origins,
        lookback=int(cfg["data"]["lookback_steps"]),
        horizon_steps=int(cfg["data"]["horizon_steps"]),
    )
    return DataLoader(dataset, batch_size=int(cfg["training"]["batch_size"]), shuffle=shuffle)


# Run one training or validation epoch; disables gradients automatically during validation.
def run_epoch(dataloader, model, criterion, device, optimizer=None, max_grad_norm=1.0):
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0

    with torch.set_grad_enabled(is_train):
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            if is_train:
                loss.backward()
                # Clip gradients to prevent exploding updates in recurrent layers.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)

    return running_loss / len(dataloader.dataset)


# Train with Huber loss (SmoothL1Loss), AdamW, LR reduction on plateau, and early stopping.
def train_model(train_loader, val_loader, model, device, epochs, lr, patience, checkpoint_path):
    # SmoothL1Loss is less sensitive to sudden wind-gust outliers than plain MSE.
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    ckpt_path = Path(checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss, best_epoch, no_improve = float("inf"), 1, 0

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(train_loader, model, criterion, device, optimizer=optimizer)
        val_loss = run_epoch(val_loader, model, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss, best_epoch, no_improve = val_loss, epoch, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    # Restore the checkpoint with the lowest validation loss before running evaluation.
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    return best_val_loss, best_epoch


# Predict on a DataLoader and inverse-transform scaled (N, 1) outputs into 1D kW predictions.
def predict_kw(dataloader, model, y_scaler, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            preds.append(model(inputs.to(device)).cpu().numpy())
    # Flatten (N, 1) inverse-transformed predictions so each window gets one scalar kW forecast.
    return y_scaler.inverse_transform(np.vstack(preds))[:, 0]


# Select the winning architecture strictly from validation RMSE (never test RMSE).
def select_best_by_validation(runs_df):
    val_means = runs_df.groupby("model_name", as_index=False)["val_rmse"].mean()
    best_model = str(val_means.sort_values("val_rmse").iloc[0]["model_name"])
    best_run = runs_df[runs_df["model_name"] == best_model].sort_values("val_rmse").iloc[0]
    return best_model, int(best_run["seed"]), float(best_run["val_rmse"])


# Merge 2-seed LSTM and GRU mean/std stats with Persistence, Ridge, and LightGBM baselines.
def build_comparison_summary(runs_df, cfg):
    results_dir = project_path(cfg["paths"]["results_dir"])
    baselines_path = results_dir / "baselines_test.csv"
    summary_rows = []

    if baselines_path.exists():
        for _, r in pd.read_csv(baselines_path).iterrows():
            summary_rows.append({
                "Model": r["Model"],
                "MAE_Mean": round(float(r["MAE"]), 3),
                "MAE_Std": 0.0,
                "RMSE_Mean": round(float(r["RMSE"]), 3),
                "RMSE_Std": 0.0,
                "Skill_Mean": round(float(r["Skill Score"]), 4),
                "Skill_Std": 0.0,
                "Ramp_RMSE_Mean": round(float(r["Ramp RMSE"]), 3),
                "Ramp_RMSE_Std": 0.0,
            })

    for model_name, grp in runs_df.groupby("model_name", sort=False):
        multi = len(grp) > 1
        summary_rows.append({
            "Model": model_name,
            "MAE_Mean": round(float(grp["test_mae"].mean()), 3),
            "MAE_Std": round(float(grp["test_mae"].std(ddof=1)), 3) if multi else 0.0,
            "RMSE_Mean": round(float(grp["test_rmse"].mean()), 3),
            "RMSE_Std": round(float(grp["test_rmse"].std(ddof=1)), 3) if multi else 0.0,
            "Skill_Mean": round(float(grp["test_skill"].mean()), 4),
            "Skill_Std": round(float(grp["test_skill"].std(ddof=1)), 4) if multi else 0.0,
            "Ramp_RMSE_Mean": round(float(grp["test_ramp_rmse"].mean()), 3),
            "Ramp_RMSE_Std": round(float(grp["test_ramp_rmse"].std(ddof=1)), 3) if multi else 0.0,
        })

    return pd.DataFrame(summary_rows)


# Train LSTM and GRU across 2 seeds, select the best model on validation RMSE, then run test evaluation.
def run_benchmark(cfg=None):
    cfg = cfg or load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = prepare_splits(cfg, save_scalers=True)

    # Keep test evaluation separate until after validation-based model selection completes.
    train_loader = make_dataloader(data["train_x_scaled"], data["train_y_scaled"], data["train_origins"], cfg, shuffle=True)
    val_loader = make_dataloader(data["val_x_scaled"], data["val_y_scaled"], data["val_origins"], cfg, shuffle=False)

    n_features = data["train_x_scaled"].shape[1]
    horizon_steps = int(cfg["data"]["horizon_steps"])
    rated_kw = float(cfg["data"]["rated_power_kw"])
    ramp_kw = float(cfg["data"]["ramp_threshold_kw"])
    hidden_size = int(cfg["model"]["hidden_size"])
    num_layers = int(cfg["model"]["num_layers"])
    dropout = float(cfg["model"]["dropout"])

    # Compute 1D +1h validation targets in real kW for validation selection.
    y_val_true, y_val_persist = build_targets(data["val_y"], data["val_origins"], horizon_steps)

    ckpt_dir = project_path(cfg["paths"]["checkpoints_dir"])
    results_dir = project_path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    # 1. Train both architectures across two seeds and score them only on validation data.
    for model_name, cell_type in [("LSTM", "lstm"), ("GRU", "gru")]:
        for seed in cfg["training"]["seeds"]:
            print(f"\n=== Training {model_name} (seed={seed}) on {device} ===")
            set_seed(int(seed))
            model = WindForecaster(
                n_features, hidden_size, num_layers, output_size=1, cell_type=cell_type, dropout=dropout
            ).to(device)
            ckpt_path = ckpt_dir / f"{cell_type}_seed{seed}.pt"

            _, best_ep = train_model(
                train_loader,
                val_loader,
                model,
                device,
                epochs=int(cfg["training"]["epochs"]),
                lr=float(cfg["training"]["learning_rate"]),
                patience=int(cfg["training"]["early_stopping_patience"]),
                checkpoint_path=ckpt_path,
            )

            val_preds = predict_kw(val_loader, model, data["y_scaler"], device)
            val_res = evaluate(y_val_true, val_preds, y_persist=y_val_persist, ramp_threshold=ramp_kw, rated_power_kw=rated_kw)

            rows.append({
                "model_name": model_name,
                "cell_type": cell_type,
                "seed": int(seed),
                "hidden_size": hidden_size,
                "epochs_to_best": best_ep,
                "val_mae": round(val_res["MAE"], 3),
                "val_rmse": round(val_res["RMSE"], 3),
                "val_skill": round(val_res["Skill Score"], 4),
            })

    # 2. Select the single final model strictly using validation RMSE (test set untouched).
    runs_df = pd.DataFrame(rows)
    best_model, best_seed, best_val_rmse = select_best_by_validation(runs_df)
    best_row = runs_df[(runs_df["model_name"] == best_model) & (runs_df["seed"] == best_seed)].iloc[0]
    best_ckpt = ckpt_dir / f"{best_row['cell_type']}_seed{best_seed}.pt"
    final_ckpt = project_path(cfg["paths"]["final_model"])
    shutil.copy2(best_ckpt, final_ckpt)

    # 3. Now evaluate the saved checkpoints once on the untouched test split.
    test_loader = make_dataloader(data["test_x_scaled"], data["test_y_scaled"], data["test_origins"], cfg, shuffle=False)
    y_test_true, y_test_persist = build_targets(data["test_y"], data["test_origins"], horizon_steps)

    test_metrics = []
    for row in rows:
        ckpt_path = ckpt_dir / f"{row['cell_type']}_seed{row['seed']}.pt"
        model = load_trained_model(ckpt_path, n_features, hidden_size, num_layers, row["cell_type"], device=device)
        test_preds = predict_kw(test_loader, model, data["y_scaler"], device)
        np.save(
            results_dir / f"{row['cell_type']}_seed{row['seed']}_test.npy",
            np.clip(test_preds, 0.0, rated_kw).astype(np.float32),
        )
        test_res = evaluate(y_test_true, test_preds, y_persist=y_test_persist, ramp_threshold=ramp_kw, rated_power_kw=rated_kw)
        test_metrics.append({
            **row,
            "test_mae": round(test_res["MAE"], 3),
            "test_rmse": round(test_res["RMSE"], 3),
            "test_skill": round(test_res["Skill Score"], 4),
            "test_ramp_rmse": round(test_res["Ramp RMSE"], 3),
        })

    runs_df = pd.DataFrame(test_metrics)
    runs_df.to_csv(results_dir / "experiment_runs.csv", index=False)
    build_comparison_summary(runs_df, cfg).to_csv(results_dir / "model_comparison_summary.csv", index=False)

    final_row = runs_df[(runs_df["model_name"] == best_model) & (runs_df["seed"] == best_seed)].iloc[0]
    final_meta = {
        "model_name": best_model,
        "cell_type": str(final_row["cell_type"]),
        "seed": best_seed,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "horizon": str(cfg["data"]["horizon_label"]),
        "val_mae": float(final_row["val_mae"]),
        "val_rmse": best_val_rmse,
        "test_mae": float(final_row["test_mae"]),
        "test_rmse": float(final_row["test_rmse"]),
        "checkpoint_path": str(cfg["paths"]["final_model"]),
    }
    (results_dir / "final_model.json").write_text(json.dumps(final_meta, indent=2), encoding="utf-8")

    print(f"\nFinal selected model (lowest validation RMSE): {best_model} (seed={best_seed}, val_rmse={best_val_rmse:.3f} kW)")
    print(f"Final test result: MAE={final_meta['test_mae']:.3f} kW | RMSE={final_meta['test_rmse']:.3f} kW")
    print(f"Saved final checkpoint to {final_ckpt} and metadata to {results_dir / 'final_model.json'}")


if __name__ == "__main__":
    run_benchmark()
