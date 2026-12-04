
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== SMARTSTOP AI - RANDOM FOREST MODEL TRAINING =====")

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
MODEL_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load cleaned dataset
print("\n1. Loading cleaned dataset...")

df = pd.read_csv(INPUT_FILE, parse_dates=["start_time"])

print("Original records:", len(df))

# 3. Prepare valid target records
print("\n2. Preparing travel-time data...")

df = df.dropna(subset=["start_time", "run_time_in_seconds"])
df = df[df["run_time_in_seconds"] > 0].copy()

print("Valid records:", len(df))

# 4. Create model features
print("\n3. Creating model features...")

df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["month"] = df["start_time"].dt.month

df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

# 5. Sort by time for chronological split
print("\n4. Sorting records by date and time...")

df = df.sort_values("start_time").reset_index(drop=True)

# Identifier columns are not used as model features.
# Route and stop IDs are treated as categories, not continuous numbers.

categorical_features = [
    "direction",
    "segment",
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

X = df[feature_columns]
y = df[target_column]

# 6. Chronological train-test split
print("\n5. Splitting training and testing data...")

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print(
    "Training date range:",
    df["start_time"].iloc[0],
    "to",
    df["start_time"].iloc[split_index - 1]
)

print(
    "Testing date range:",
    df["start_time"].iloc[split_index],
    "to",
    df["start_time"].iloc[-1]
)

# 7. Encode categorical features
print("\n6. Preparing categorical and numerical features...")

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

# 8. Build Random Forest model
print("\n7. Building Random Forest Regression model...")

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

# 9. Train model using log-transformed target
print("\n8. Training model...")
print("This may take some time...")

y_train_log = np.log1p(y_train)

model.fit(X_train, y_train_log)

print("Model training completed.")

# 10. Predict travel times
print("\n9. Predicting test records...")

predictions_log = model.predict(X_test)

predictions = np.expm1(predictions_log)
predictions = np.maximum(predictions, 0)

# 11. Calculate model evaluation metrics
print("\n10. Evaluating model performance...")

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# Baseline: always predict the training median
baseline_prediction = np.full(
    len(y_test),
    y_train.median()
)

baseline_mae = mean_absolute_error(
    y_test,
    baseline_prediction
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_prediction)
)

baseline_r2 = r2_score(
    y_test,
    baseline_prediction
)

print("\n===== MODEL PERFORMANCE =====")

print("\nRandom Forest:")
print("MAE:", round(mae, 2), "seconds")
print("RMSE:", round(rmse, 2), "seconds")
print("R2 Score:", round(r2, 4))

print("\nMedian Baseline:")
print("MAE:", round(baseline_mae, 2), "seconds")
print("RMSE:", round(baseline_rmse, 2), "seconds")
print("R2 Score:", round(baseline_r2, 4))

# 12. Save evaluation metrics
metrics = pd.DataFrame({
    "Model": ["Random Forest", "Median Baseline"],
    "MAE_seconds": [mae, baseline_mae],
    "RMSE_seconds": [rmse, baseline_rmse],
    "R2_score": [r2, baseline_r2]
})

metrics.to_csv(
    REPORT_DIR / "initial_model_metrics.csv",
    index=False
)

# 13. Save actual vs predicted sample
comparison = pd.DataFrame({
    "Actual_travel_time": y_test.values,
    "Predicted_travel_time": predictions
})

comparison.head(10000).to_csv(
    REPORT_DIR / "prediction_comparison.csv",
    index=False
)

# 14. Save trained model
print("\n11. Saving trained model...")

joblib.dump(
    {
        "model": model,
        "target_transform": "log1p"
    },
    MODEL_DIR / "random_forest_eta_model.pkl"
)

print("\nModel saved successfully.")

print("\nReports saved in:", REPORT_DIR)
print("Model saved in:", MODEL_DIR)

print("\n===== MODEL TRAINING COMPLETED =====")
