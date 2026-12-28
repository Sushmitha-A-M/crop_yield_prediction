import json
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

# 1. Load cleaned dataset
df = pd.read_csv("crop_yield_clean.csv")

TARGET = "yield_tonnes_hectare"
CATEGORICAL_COLS = ["region", "crop_type"]
NUMERIC_COLS = [
    "rainfall_mm",
    "temperature_c",
    "soil_nitrogen",
    "soil_phosphorus",
    "soil_potassium",
    "irrigation_hours_week",
]

X = df[CATEGORICAL_COLS + NUMERIC_COLS]
y = df[TARGET]

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Preprocessing pipeline (fit on train only)
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLS),
        ("num", StandardScaler(), NUMERIC_COLS),
    ]
)

# 4. Candidate models & hyperparameter grids
models = {
    "Linear Regression": (
        LinearRegression(),
        {},
    ),
    "Ridge Regression": (
        Ridge(),
        {"model__alpha": [0.1, 1.0, 10.0]},
    ),
    "Random Forest": (
        RandomForestRegressor(random_state=42, n_jobs=-1),
        {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_split": [2, 5],
        },
    ),
    "Gradient Boosting": (
        GradientBoostingRegressor(random_state=42),
        {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
    ),
    "XGBoost": (
        XGBRegressor(random_state=42, verbosity=0, n_jobs=-1),
        {
            "model__n_estimators": [100, 200],
            "model__learning_rate": [0.05, 0.1],
            "model__max_depth": [3, 5],
        },
    ),
}

results = []
best_model_name = None
best_pipeline = None
best_r2 = -np.inf

# 5. Train, tune, and evaluate
for name, (estimator, param_grid) in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])

    if param_grid:
        search = GridSearchCV(
            pipe, param_grid, cv=5, scoring="r2", n_jobs=-1
        )
        search.fit(X_train, y_train)
        fitted_pipe = search.best_estimator_
        best_params = search.best_params_
    else:
        pipe.fit(X_train, y_train)
        fitted_pipe = pipe
        best_params = {}

    y_pred = fitted_pipe.predict(X_test)
    r2 = float(r2_score(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))

    results.append(
        {
            "model": name,
            "r2": round(r2, 4),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "best_params": best_params,
        }
    )
    print(f"{name:20s} | R2: {r2:.4f} | RMSE: {rmse:.4f} | MAE: {mae:.4f}")

    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_pipeline = fitted_pipe

# 6. Save best model, metrics, and UI metadata
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipeline, "models/best_model.joblib")

results_sorted = sorted(results, key=lambda x: x["r2"], reverse=True)
with open("models/metrics.json", "w") as f:
    json.dump(
        {"best_model": best_model_name, "results": results_sorted},
        f,
        indent=2,
    )

# Save actual vs predicted sample for app charts
sample_df = pd.DataFrame(
    {
        "actual": y_test.values[:200],
        "predicted": best_pipeline.predict(X_test)[:200],
    }
)
sample_df.to_csv("models/test_predictions.csv", index=False)

print(f"\nBest model saved: {best_model_name} (R2 = {best_r2:.4f})")
