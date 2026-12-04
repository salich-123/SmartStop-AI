
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== SMARTSTOP AI - IMPROVED MODEL TRAINING =====")

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load data
print("\n1. Loading cleaned dataset...")

df = pd.read_csv(INPUT_FILE, parse_dates=["start_time"])

df = df.dropna(subset=["start_time", "run_time_in_seconds"])
df = df[df["run_time_in_seconds"] > 0].copy()

print("Valid records:", len(df))

# 2. Create time features
print("\n2. Creating time-based features...")

df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["month"] = df["start_time"].dt.month

df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

# 3. Create a directed route-segment feature
print("\n3. Creating route-segment feature...")

df["route_segment"] = (
    df["direction"].astype(str)
    + "_"
    + df["start_point"].astype(str)
    + "_"
    + df["end_point"].astype(str)
)

print("Unique route connections:", df["route_segment"].nunique())

# 4. Select model features
categorical_features = [
    "route_segment"
]

numeric_features = [
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour"
]

feature_columns = categorical_features + numeric_features
target_column = "run_time_in_seconds"

# 5. Chronological split
print("\n4. Splitting data chronologically...")

df = df.sort_values("start_time").reset_index(drop=True)

split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

X_train = train_df[feature_columns]
X_test = test_df[feature_columns]

y_train = train_df[target_column]
y_test = test_df[target_column]

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print(
    "Training period:",
    train_df["start_time"].min(),
    "to",
    train_df["start_time"].max()
)

print(
    "Testing period:",
    test_df["start_time"].min(),
    "to",
    test_df["start_time"].max()
)

# 6. Preprocessing
print("\n5. Preparing preprocessing pipeline...")

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numeric_features
        )
    ]
)

# 7. Build improved Random Forest
print("\n6. Building improved Random Forest...")

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "regressor",
            RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_leaf=2,
                max_features=0.8,
                max_samples=0.5,
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)

# 8. Train using log-transformed target
print("\n7. Training improved model...")
print("Please wait...")

model.fit(X_train, np.log1p(y_train))

print("Training completed.")

# 9. Predict
print("\n8. Predicting test data...")

predictions = np.expm1(model.predict(X_test))
predictions = np.maximum(predictions, 0)

# 10. Evaluate
print("\n9. Evaluating improved model...")

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

baseline = np.full(len(y_test), y_train.median())

baseline_mae = mean_absolute_error(y_test, baseline)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline))
baseline_r2 = r2_score(y_test, baseline)

print("\n===== IMPROVED MODEL PERFORMANCE =====")

print("MAE:", round(mae, 2), "seconds")
print("RMSE:", round(rmse, 2), "seconds")
print("R2 Score:", round(r2, 4))

print("\n===== BASELINE PERFORMANCE =====")

print("MAE:", round(baseline_mae, 2), "seconds")
print("RMSE:", round(baseline_rmse, 2), "seconds")
print("R2 Score:", round(baseline_r2, 4))

# 11. Save metrics
metrics = pd.DataFrame({
    "Model": ["Improved Random Forest", "Median Baseline"],
    "MAE_seconds": [mae, baseline_mae],
    "RMSE_seconds": [rmse, baseline_rmse],
    "R2_score": [r2, baseline_r2]
})

metrics.to_csv(
    REPORT_DIR / "improved_model_metrics.csv",
    index=False
)

# 12. Save predictions
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

comparison.head(10000).to_csv(
    REPORT_DIR / "improved_prediction_comparison.csv",
    index=False
)

# 13. Save improved model separately
joblib.dump(
    {
        "model": model,
        "target_transform": "log1p",
        "features": feature_columns
    },
    MODEL_DIR / "improved_random_forest_model.pkl"
)

print("\nImproved model saved successfully.")

print("\nReports saved in:", REPORT_DIR)
print("Model saved in:", MODEL_DIR)

print("\n===== IMPROVED MODEL TRAINING COMPLETED =====")
