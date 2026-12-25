import os
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.multioutput import MultiOutputRegressor

if __package__:
    from .dataset import DatasetPipeline
    from .metrics import evaluate
else:
    from dataset import DatasetPipeline
    from metrics import evaluate


if __name__ == "__main__":
    data = DatasetPipeline().prepare_splits()
    tr_x_sc, te_x_sc = data["tr_x_sc"], data["te_x_sc"]
    tr_o, te_o = data["tr_o"], data["te_o"]

    horizons = [1, 3, 6, 18, 36]
    tr_kw = data["tr_y"].to_numpy()
    te_kw = data["te_y"].to_numpy()

    y_train = np.column_stack([tr_kw[tr_o + h] for h in horizons])
    y_test = np.column_stack([te_kw[te_o + h] for h in horizons])
    y_persist = np.column_stack([te_kw[te_o] for _ in horizons])

    ridge = Ridge().fit(tr_x_sc[tr_o], y_train)
    y_pred_ridge = ridge.predict(te_x_sc[te_o])

    lgbm = MultiOutputRegressor(LGBMRegressor(random_state=42, verbose=-1)).fit(tr_x_sc[tr_o], y_train)
    y_pred_lgbm = lgbm.predict(te_x_sc[te_o])

    models = [("Persistence", y_persist), ("Ridge", y_pred_ridge), ("LightGBM", y_pred_lgbm)]

    os.makedirs("results", exist_ok=True)
    rows = []
    for name, preds in models:
        res = evaluate(y_test, preds, y_persist=y_persist)
        print(f"{name:<11} RMSE: {res['Root Mean Squared Error']:.2f} | Skill: {res['Persistence Skill Score']:.4f}")
        np.save(f"results/{name.lower()}_test.npy", np.clip(preds, 0.0, 850.0).astype(np.float32))
        for horizon, metrics_dict in res["Per Horizon"].items():
            rows.append({"Model": name, "Horizon": horizon, **metrics_dict})

    pd.DataFrame(rows).to_csv("results/baselines_test.csv", index=False)
    print("Saved results/baselines_test.csv and baseline .npy files")
