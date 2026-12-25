import os
import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

if __package__:
    from .dataset import DatasetPipeline, ScadaDataset
    from .metrics import evaluate
    from .model import Forcaster, count_trainable_params
else:
    from dataset import DatasetPipeline, ScadaDataset
    from metrics import evaluate
    from model import Forcaster, count_trainable_params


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


def set_seed(seed):
    """Set random seeds for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_model(train_loader, val_loader, model, device, epochs=15, lr=1e-3, patience=4, checkpoint_path="checkpoints/lstm_h64_seed42.pt"):
    """Train across epochs with LR scheduling, early stopping, and best checkpoint saving."""
    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    best_val_loss = float("inf")
    no_improve = 0

    for epoch in range(1, epochs + 1):
        train_loss = training(train_loader, model, criterion, optimizer, device)
        val_loss = validation(val_loader, model, criterion, device)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            no_improve = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}.")
                break

    return best_val_loss


if __name__ == "__main__":
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load data, split, scale, and build Train/Val DataLoaders
    pipeline = DatasetPipeline()
    df = pipeline.cyclic_feature_engineering(pipeline.load_data())
    train_df, val_df, test_df = pipeline.chronological_split(df)
    (tr_x, tr_y), (va_x, va_y), _ = pipeline.feature_split(train_df, val_df, test_df)
    tr_x_sc, va_x_sc, _ = pipeline.scale_features(tr_x, va_x, va_x)
    tr_y_sc, va_y_sc, _ = pipeline.scale_target(tr_y, va_y, va_y)

    tr_origins = pipeline.find_valid_windows(tr_x_sc, tr_y_sc)
    va_origins = pipeline.find_valid_windows(va_x_sc, va_y_sc)
    train_loader = DataLoader(ScadaDataset(tr_x_sc, tr_y_sc, tr_origins), batch_size=256, shuffle=True)
    val_loader = DataLoader(ScadaDataset(va_x_sc, va_y_sc, va_origins), batch_size=256, shuffle=False)
    n_features = tr_x_sc.shape[1]

    # 2. Quick single-batch sanity check (confirm loss drops cleanly)
    x_one, y_one = next(iter(train_loader))
    x_one, y_one = x_one[:64].to(device), y_one[:64].to(device)
    sanity_model = Forcaster(n_features, 64, 2, 5, dropout=0.0).to(device)
    sanity_opt = torch.optim.AdamW(sanity_model.parameters(), lr=1e-2)
    loss_fn = nn.SmoothL1Loss(beta=1.0)
    for step in range(150):
        sanity_opt.zero_grad()
        loss = loss_fn(sanity_model(x_one), y_one)
        loss.backward()
        sanity_opt.step()
        if step == 0:
            start_loss = loss.item()
    print(f"Sanity check (1 batch) -> Start: {start_loss:.4f} | End: {loss.item():.4f}")

    # 3. Train 2-layer LSTM (h=64) and save best checkpoint
    ckpt_path = "checkpoints/lstm_h64_seed42.pt"
    model = Forcaster(n_features, hidden_size=64, num_layers=2, output_size=5, cell_type="lstm", dropout=0.2).to(device)
    print("LSTM params:", count_trainable_params(model))
    train_model(train_loader, val_loader, model, device, epochs=15, lr=1e-3, patience=4, checkpoint_path=ckpt_path)

    # 4. Load best checkpoint and score Validation set in real kW
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()
    val_preds = []
    with torch.no_grad():
        for inputs, _ in val_loader:
            val_preds.append(model(inputs.to(device)).cpu().numpy())

    val_preds_kw = pipeline.y_scaler.inverse_transform(np.vstack(val_preds))
    horizons = [1, 3, 6, 18, 36]
    va_y_kw = va_y.to_numpy()
    y_val_true = np.column_stack([va_y_kw[va_origins + h] for h in horizons])
    y_val_persist = np.column_stack([va_y_kw[va_origins] for _ in horizons])

    val_res = evaluate(y_val_true, val_preds_kw, y_persist=y_val_persist)
    print(f"Validation RMSE: {val_res['Root Mean Squared Error']:.2f} kW | Skill Score: {val_res['Persistence Skill Score']:.4f}")
