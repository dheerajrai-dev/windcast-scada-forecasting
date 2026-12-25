import os
import random
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

if __package__:
    from .dataset import DatasetPipeline, ScadaDataset
    from .metrics import evaluate
    from .model import Forcaster, count_trainable_params, find_matched_gru_hidden
else:
    from dataset import DatasetPipeline, ScadaDataset
    from metrics import evaluate
    from model import Forcaster, count_trainable_params, find_matched_gru_hidden


def set_seed(seed):
    """Set random seeds for repeatable runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def run_epoch(dataloader, model, criterion, device, optimizer=None, max_grad_norm=1.0):
    """Run one training epoch (if optimizer is passed) or validation epoch."""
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
                optimizer.step()
            running_loss += loss.item() * inputs.size(0)

    return running_loss / len(dataloader.dataset)


def train_model(train_loader, val_loader, model, device, epochs=15, lr=1e-3, patience=4, checkpoint_path="checkpoints/model.pt"):
    """Train across epochs with LR scheduling, early stopping, and best checkpoint saving."""
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    checkpoint_dir = os.path.dirname(checkpoint_path)
    if checkpoint_dir:
        os.makedirs(checkpoint_dir, exist_ok=True)
    best_val_loss, best_epoch, no_improve = float("inf"), 1, 0
    times = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = run_epoch(train_loader, model, criterion, device, optimizer=optimizer)
        val_loss = run_epoch(val_loader, model, criterion, device)
        times.append(time.perf_counter() - t0)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | {times[-1]:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss, best_epoch, no_improve = val_loss, epoch, 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    return best_val_loss, best_epoch, round(float(np.mean(times)), 2)


def predict_kw(dataloader, model, y_scaler, device):
    """Predict on a DataLoader and convert scaled outputs back to real kW."""
    model.eval()
    preds = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            preds.append(model(inputs.to(device)).cpu().numpy())
    return y_scaler.inverse_transform(np.vstack(preds))


def measure_inference_ms(dataloader, model, device, warmup_batches=5):
    """Measure average inference time per batch in milliseconds."""
    model.eval()
    batches = 0
    start = None
    with torch.no_grad():
        for i, (inputs, _) in enumerate(dataloader):
            if i == warmup_batches:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                start = time.perf_counter()
            _ = model(inputs.to(device))
            if start is not None:
                batches += 1
    if start is None or batches == 0:
        return 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - start) * 1000.0 / batches, 3)


def build_comparison_summary(runs_df, baselines_csv="results/baselines_test.csv"):
    """Merge 3-seed RNN mean/std stats with baseline results."""
    horizons = ["+10m", "+30m", "+1h", "+3h", "+6h"]
    summary_rows = []

    if os.path.exists(baselines_csv):
        base_df = pd.read_csv(baselines_csv)
        for _, r in base_df.iterrows():
            summary_rows.append({
                "Model": r["Model"], "Horizon": r["Horizon"],
                "MAE_Mean": round(r["MAE"], 3), "MAE_Std": 0.0,
                "RMSE_Mean": round(r["RMSE"], 3), "RMSE_Std": 0.0,
                "Skill_Mean": round(r["Skill Score"], 4), "Skill_Std": 0.0,
            })

    for model_name, grp in runs_df.groupby("model_name", sort=False):
        for h in horizons:
            summary_rows.append({
                "Model": model_name, "Horizon": h,
                "MAE_Mean": round(float(grp[f"test_mae_{h}"].mean()), 3),
                "MAE_Std": round(float(grp[f"test_mae_{h}"].std(ddof=1)), 3),
                "RMSE_Mean": round(float(grp[f"test_rmse_{h}"].mean()), 3),
                "RMSE_Std": round(float(grp[f"test_rmse_{h}"].std(ddof=1)), 3),
                "Skill_Mean": round(float(grp[f"test_skill_{h}"].mean()), 4),
                "Skill_Std": round(float(grp[f"test_skill_{h}"].std(ddof=1)), 4),
            })

    return pd.DataFrame(summary_rows)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pipeline = DatasetPipeline()
    data = pipeline.prepare_splits()
    pipeline.save_scalers()

    n_features = data["tr_x_sc"].shape[1]
    train_loader = DataLoader(ScadaDataset(data["tr_x_sc"], data["tr_y_sc"], data["tr_o"]), batch_size=256, shuffle=True)
    val_loader = DataLoader(ScadaDataset(data["va_x_sc"], data["va_y_sc"], data["va_o"]), batch_size=256, shuffle=False)
    test_loader = DataLoader(ScadaDataset(data["te_x_sc"], data["te_y_sc"], data["te_o"]), batch_size=256, shuffle=False)

    lstm_params = count_trainable_params(Forcaster(n_features, 64, 2, 5, cell_type="lstm"))
    matched_h = find_matched_gru_hidden(n_features, 2, 5, lstm_params)

    horizons = [1, 3, 6, 18, 36]
    va_kw, te_kw = data["va_y"].to_numpy(), data["te_y"].to_numpy()
    va_o, te_o = data["va_o"], data["te_o"]

    y_val_true = np.column_stack([va_kw[va_o + h] for h in horizons])
    y_val_persist = np.column_stack([va_kw[va_o] for _ in horizons])
    y_test_true = np.column_stack([te_kw[te_o + h] for h in horizons])
    y_test_persist = np.column_stack([te_kw[te_o] for _ in horizons])

    configs = [("lstm_h64", "lstm", 64), ("gru_h64", "gru", 64), (f"gru_h{matched_h}", "gru", matched_h)]
    rows = []
    os.makedirs("results", exist_ok=True)

    for name, cell, h in configs:
        for seed in (42, 100, 2026):
            set_seed(seed)
            ckpt = f"checkpoints/{name}_seed{seed}.pt"
            model = Forcaster(n_features, h, 2, 5, cell_type=cell, dropout=0.2).to(device)
            _, best_ep, sec_ep = train_model(train_loader, val_loader, model, device, checkpoint_path=ckpt)

            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            val_preds = predict_kw(val_loader, model, pipeline.y_scaler, device)
            test_preds = predict_kw(test_loader, model, pipeline.y_scaler, device)
            np.save(f"results/{name}_seed{seed}_test.npy", np.clip(test_preds, 0.0, 850.0).astype(np.float32))

            val_res = evaluate(y_val_true, val_preds, y_persist=y_val_persist)
            test_res = evaluate(y_test_true, test_preds, y_persist=y_test_persist)

            row = {
                "model_name": name, "seed": seed, "hidden_size": h,
                "param_count": count_trainable_params(model),
                "epochs_to_best": best_ep, "sec_per_epoch": sec_ep,
                "inference_ms_per_batch": measure_inference_ms(test_loader, model, device),
                "val_mae": round(val_res["Mean Absolute Error"], 3),
                "val_rmse": round(val_res["Root Mean Squared Error"], 3),
                "val_skill": round(val_res["Persistence Skill Score"], 4),
                "test_mae": round(test_res["Mean Absolute Error"], 3),
                "test_rmse": round(test_res["Root Mean Squared Error"], 3),
                "test_skill": round(test_res["Persistence Skill Score"], 4),
            }
            for h_name, m in test_res["Per Horizon"].items():
                row[f"test_mae_{h_name}"] = round(m["MAE"], 3)
                row[f"test_rmse_{h_name}"] = round(m["RMSE"], 3)
                row[f"test_skill_{h_name}"] = round(m["Skill Score"], 4)
            rows.append(row)

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv("results/experiment_runs.csv", index=False)
    build_comparison_summary(runs_df).to_csv("results/model_comparison_summary.csv", index=False)
    print("Saved results/experiment_runs.csv and results/model_comparison_summary.csv")
