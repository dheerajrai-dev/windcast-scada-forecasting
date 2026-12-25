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


def training(dataloader, model, criterion, optimizer, device, max_grad_norm=1.0):
    """Train the model for one epoch."""
    model.train()
    running_loss = 0.0
    for inputs, targets in dataloader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)


def validation(dataloader, model, criterion, device):
    """Validate the model for one epoch without gradients."""
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs, targets = inputs.to(device), targets.to(device)
            loss = criterion(model(inputs), targets)
            running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)


def train_model(train_loader, val_loader, model, device, epochs=15, lr=1e-3, patience=4, checkpoint_path="checkpoints/model.pt"):
    """Train across epochs with LR scheduling, early stopping, and best checkpoint saving."""
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    best_val_loss = float("inf")
    best_epoch = 1
    no_improve = 0
    times = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = training(train_loader, model, criterion, optimizer, device)
        val_loss = validation(val_loader, model, criterion, device)
        times.append(time.perf_counter() - t0)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | {times[-1]:.1f}s")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    return best_val_loss, best_epoch, round(float(np.mean(times)), 2)


def predict_kw(dataloader, model, y_scaler, device):
    """Predict on a DataLoader and convert scaled outputs back to real kW."""
    model.eval()
    preds = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            preds.append(model(inputs.to(device)).cpu().numpy())
    return y_scaler.inverse_transform(np.vstack(preds))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load, split, scale, and build L=36 DataLoaders
    pipeline = DatasetPipeline()
    df = pipeline.cyclic_feature_engineering(pipeline.load_data())
    train_df, val_df, test_df = pipeline.chronological_split(df)
    (tr_x, tr_y), (va_x, va_y), (te_x, te_y) = pipeline.feature_split(train_df, val_df, test_df)

    tr_x_sc, va_x_sc, te_x_sc = pipeline.scale_features(tr_x, va_x, te_x)
    tr_y_sc, va_y_sc, te_y_sc = pipeline.scale_target(tr_y, va_y, te_y)
    n_features = tr_x_sc.shape[1]

    tr_o = pipeline.find_valid_windows(tr_x_sc, tr_y_sc)
    va_o = pipeline.find_valid_windows(va_x_sc, va_y_sc)
    te_o = pipeline.find_valid_windows(te_x_sc, te_y_sc)

    train_loader = DataLoader(ScadaDataset(tr_x_sc, tr_y_sc, tr_o), batch_size=256, shuffle=True)
    val_loader = DataLoader(ScadaDataset(va_x_sc, va_y_sc, va_o), batch_size=256, shuffle=False)
    test_loader = DataLoader(ScadaDataset(te_x_sc, te_y_sc, te_o), batch_size=256, shuffle=False)

    # 2. Match GRU hidden size to LSTM-64 parameter count
    lstm_params = count_trainable_params(Forcaster(n_features, 64, 2, 5, cell_type="lstm"))
    matched_h = find_matched_gru_hidden(n_features, 2, 5, lstm_params)

    horizons = [1, 3, 6, 18, 36]
    te_kw = te_y.to_numpy()
    y_test_true = np.column_stack([te_kw[te_o + h] for h in horizons])
    y_test_persist = np.column_stack([te_kw[te_o] for _ in horizons])

    # 3. Train LSTM-64, GRU-64, and matched GRU across 3 seeds
    configs = [("lstm_h64", "lstm", 64), ("gru_h64", "gru", 64), (f"gru_h{matched_h}", "gru", matched_h)]
    rows = []
    os.makedirs("results", exist_ok=True)

    for name, cell, h in configs:
        for seed in [42, 100, 2026]:
            set_seed(seed)
            ckpt = f"checkpoints/{name}_seed{seed}.pt"
            model = Forcaster(n_features, h, 2, 5, cell_type=cell, dropout=0.2).to(device)
            _, best_ep, sec_ep = train_model(train_loader, val_loader, model, device, checkpoint_path=ckpt)

            model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            preds_kw = predict_kw(test_loader, model, pipeline.y_scaler, device)
            np.save(f"results/{name}_seed{seed}_test.npy", np.clip(preds_kw, 0.0, 850.0).astype(np.float32))

            res = evaluate(y_test_true, preds_kw, y_persist=y_test_persist)
            rows.append({
                "model_name": name, "seed": seed, "params": count_trainable_params(model),
                "best_epoch": best_ep, "sec_per_epoch": sec_ep,
                "test_mae": round(res["Mean Absolute Error"], 3),
                "test_rmse": round(res["Root Mean Squared Error"], 3),
                "test_skill": round(res["Persistence Skill Score"], 4),
            })

    pd.DataFrame(rows).to_csv("results/experiment_runs.csv", index=False)
    print("Saved results/experiment_runs.csv")
