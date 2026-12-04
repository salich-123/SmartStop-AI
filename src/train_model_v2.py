
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== SMARTSTOP AI - MODEL V2 TRAINING =====")

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
print("\n1. Loading cleaned dataset...")

df = pd.read_csv(INPUT_FILE, parse_dates=["start_time"])

df = df.dropna(subset=["start_time", "run_time_in_seconds"])
df = df[df["run_time_in_seconds"] > 0].copy()

# 2. Create time features
print("\n2. Creating time features...")

df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["month"] = df["start_time"].dt.month

df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

# 3. Select features
print("\n3. Selecting model features...")

categorical_features = [
    "direction",
    "start_point",
    "end_point"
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

# 4. Chronological split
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

# 5. Preprocessing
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

# 6. Build Random Forest
print("\n6. Building Random Forest...")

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

# 7. Train model
print("\n7. Training model...")
print("Please wait...")

model.fit(X_train, np.log1p(y_train))

print("Training completed.")

# 8. Predict
print("\n8. Predicting test data...")

predictions = np.expm1(model.predict(X_test))
predictions = np.maximum(predictions, 0)

# 9. Evaluate
print("\n9. Evaluating model...")

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== MODEL V2 PERFORMANCE =====")

print("MAE:", round(mae, 2), "seconds")
print("RMSE:", round(rmse, 2), "seconds")
print("R2 Score:", round(r2, 4))

# 10. Save metrics
metrics = pd.DataFrame({
    "Model": ["Random Forest V2 - Without Segment"],
    "MAE_seconds": [mae],
    "RMSE_seconds": [rmse],
    "R2_score": [r2]
})

metrics.to_csv(
    REPORT_DIR / "model_v2_metrics.csv",
    index=False
)

# 11. Save predictions
comparison = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

comparison.head(10000).to_csv(
    REPORT_DIR / "model_v2_predictions.csv",
    index=False
)

# 12. Save model separately
joblib.dump(
    {
        "model": model,
        "target_transform": "log1p",
        "features": feature_columns
    },
    MODEL_DIR / "random_forest_v2_model.pkl"
)

print("\nModel V2 saved successfully.")
print("Reports saved in:", REPORT_DIR)
print("Model saved in:", MODEL_DIR)

print("\n===== MODEL V2 TRAINING COMPLETED =====")
