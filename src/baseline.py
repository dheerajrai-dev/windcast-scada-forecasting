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

# 1. Load cleaned data, add cyclical features, and split chronologically
pipeline = DatasetPipeline()
df = pipeline.load_data()
df = pipeline.cyclic_feature_engineering(df)
train_df, val_df, test_df = pipeline.chronological_split(df)

# 2. Separate features/target, scale using Train only, and find valid window origins
(tr_x, tr_y), (va_x, va_y), (te_x, te_y) = pipeline.feature_split(train_df, val_df, test_df)
tr_x_sc, va_x_sc, te_x_sc = pipeline.scale_features(tr_x, va_x, te_x)
tr_y_sc, va_y_sc, te_y_sc = pipeline.scale_target(tr_y, va_y, te_y)

tr_origins = pipeline.find_valid_windows(tr_x_sc, tr_y_sc)
te_origins = pipeline.find_valid_windows(te_x_sc, te_y_sc)

# 3. Build 5 future targets (+10m, +30m, +1h, +3h, +6h) in real kW
horizons = [1, 3, 6, 18, 36]
tr_y_kw = tr_y.to_numpy()
te_y_kw = te_y.to_numpy()

y_train = np.column_stack([tr_y_kw[tr_origins + h] for h in horizons])
y_test = np.column_stack([te_y_kw[te_origins + h] for h in horizons])

# 4. Run Persistence, Ridge, and LightGBM on the exact same test windows
y_persist = np.column_stack([te_y_kw[te_origins] for _ in horizons])

ridge = Ridge()
ridge.fit(tr_x_sc[tr_origins], y_train)
y_pred_ridge = ridge.predict(te_x_sc[te_origins])

baseline = MultiOutputRegressor(LGBMRegressor(random_state=42, verbose=-1))
baseline.fit(tr_x_sc[tr_origins], y_train)
y_pred_lgbm = baseline.predict(te_x_sc[te_origins])

# 5. Score all three models in real kW
res_persist = evaluate(y_test, y_persist, y_persist=y_persist)
res_ridge = evaluate(y_test, y_pred_ridge, y_persist=y_persist)
res_lgbm = evaluate(y_test, y_pred_lgbm, y_persist=y_persist)

print("Persistence RMSE:", round(res_persist["Root Mean Squared Error"], 2), "| Skill:", round(res_persist["Persistence Skill Score"], 4))
print("Ridge       RMSE:", round(res_ridge["Root Mean Squared Error"], 2), "| Skill:", round(res_ridge["Persistence Skill Score"], 4))
print("LightGBM    RMSE:", round(res_lgbm["Root Mean Squared Error"], 2), "| Skill:", round(res_lgbm["Persistence Skill Score"], 4))

# 6. Save scoreboard table to results/baselines_test.csv
os.makedirs("results", exist_ok=True)
rows = []
for name, res in [("Persistence", res_persist), ("Ridge", res_ridge), ("LightGBM", res_lgbm)]:
    for horizon, metrics_dict in res["Per Horizon"].items():
        rows.append({"Model": name, "Horizon": horizon, **metrics_dict})

pd.DataFrame(rows).to_csv("results/baselines_test.csv", index=False)
print("Saved results/baselines_test.csv")
