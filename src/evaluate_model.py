
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("\n===== SMARTSTOP AI - MODEL EVALUATION =====")

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
MODEL_FILE = BASE_DIR / "models" / "random_forest_eta_model.pkl"
REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load dataset and trained model
print("\n1. Loading dataset and trained model...")

df = pd.read_csv(DATA_FILE, parse_dates=["start_time"])

saved_model = joblib.load(MODEL_FILE)
model = saved_model["model"]

# 3. Prepare the same features used during training
print("\n2. Preparing evaluation data...")

df = df.dropna(subset=["start_time", "run_time_in_seconds"])
df = df[df["run_time_in_seconds"] > 0].copy()

df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["month"] = df["start_time"].dt.month

df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

df = df.sort_values("start_time").reset_index(drop=True)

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

# 4. Recreate chronological test split
print("\n3. Recreating test dataset...")

split_index = int(len(df) * 0.80)

test_df = df.iloc[split_index:].copy()

X_test = test_df[feature_columns]
y_test = test_df["run_time_in_seconds"]

print("Test records:", len(test_df))

# 5. Generate predictions
print("\n4. Generating model predictions...")

predictions_log = model.predict(X_test)

predictions = np.expm1(predictions_log)
predictions = np.maximum(predictions, 0)

actual = y_test.to_numpy()

errors = actual - predictions
absolute_errors = np.abs(errors)

print("Predictions generated successfully.")

# 6. Overall performance
print("\n5. Overall model performance...")

mae = mean_absolute_error(actual, predictions)
rmse = np.sqrt(mean_squared_error(actual, predictions))
r2 = r2_score(actual, predictions)

overall_metrics = pd.DataFrame({
    "Metric": ["MAE_seconds", "RMSE_seconds", "R2_score"],
    "Value": [mae, rmse, r2]
})

overall_metrics.to_csv(
    REPORT_DIR / "detailed_model_metrics.csv",
    index=False
)

print("MAE:", round(mae, 2), "seconds")
print("RMSE:", round(rmse, 2), "seconds")
print("R2 Score:", round(r2, 4))

# 7. Feature importance
print("\n6. Analysing feature importance...")

preprocessor = model.named_steps["preprocessor"]
regressor = model.named_steps["regressor"]

encoded_names = preprocessor.get_feature_names_out()
encoded_importance = regressor.feature_importances_

importance_df = pd.DataFrame({
    "Encoded_Feature": encoded_names,
    "Importance": encoded_importance
})

# Combine one-hot encoded columns into their original feature groups.
def get_original_feature(encoded_name):
    name = encoded_name.replace("categorical__", "")
    name = name.replace("numerical__", "")

    if name.startswith("direction_"):
        return "direction"
    if name.startswith("segment_"):
        return "segment"
    if name.startswith("start_point_"):
        return "start_point"
    if name.startswith("end_point_"):
        return "end_point"

    return name

importance_df["Feature"] = (
    importance_df["Encoded_Feature"].apply(get_original_feature)
)

grouped_importance = (
    importance_df
    .groupby("Feature")["Importance"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

grouped_importance.to_csv(
    REPORT_DIR / "feature_importance.csv",
    index=False
)

print("\nFeature importance ranking:")
print(grouped_importance.to_string(index=False))

# 8. Peak and non-peak evaluation
print("\n7. Comparing peak and non-peak performance...")

test_df["Actual"] = actual
test_df["Predicted"] = predictions
test_df["Absolute_Error"] = absolute_errors

peak_results = []

for label, group in test_df.groupby("is_peak_hour"):
    if len(group) == 0:
        continue

    peak_results.append({
        "Period": "Peak hours" if label == 1 else "Non-peak hours",
        "Records": len(group),
        "MAE_seconds": mean_absolute_error(
            group["Actual"], group["Predicted"]
        ),
        "RMSE_seconds": np.sqrt(
            mean_squared_error(group["Actual"], group["Predicted"])
        )
    })

peak_df = pd.DataFrame(peak_results)

peak_df.to_csv(
    REPORT_DIR / "peak_vs_nonpeak_performance.csv",
    index=False
)

print(peak_df.to_string(index=False))

# 9. Normal and unusually long travel-time evaluation
print("\n8. Comparing normal and unusually long travel times...")

upper_limit = 219.5

test_df["Travel_Time_Group"] = np.where(
    test_df["Actual"] > upper_limit,
    "Unusually long",
    "Within IQR limit"
)

outlier_results = []

for label, group in test_df.groupby("Travel_Time_Group"):
    outlier_results.append({
        "Travel_Time_Group": label,
        "Records": len(group),
        "MAE_seconds": mean_absolute_error(
            group["Actual"], group["Predicted"]
        ),
        "RMSE_seconds": np.sqrt(
            mean_squared_error(group["Actual"], group["Predicted"])
        )
    })

outlier_df = pd.DataFrame(outlier_results)

outlier_df.to_csv(
    REPORT_DIR / "travel_time_group_performance.csv",
    index=False
)

print(outlier_df.to_string(index=False))

# 10. Segment-wise prediction errors
print("\n9. Analysing prediction errors by segment...")

segment_errors = (
    test_df
    .groupby("segment")
    .agg(
        records=("Absolute_Error", "count"),
        average_actual_time=("Actual", "mean"),
        average_predicted_time=("Predicted", "mean"),
        MAE_seconds=("Absolute_Error", "mean")
    )
    .reset_index()
    .sort_values("MAE_seconds", ascending=False)
)

segment_errors.to_csv(
    REPORT_DIR / "segment_prediction_errors.csv",
    index=False
)

print("\nTop 15 segments with highest prediction error:")
print(segment_errors.head(15).to_string(index=False))

# 11. Save prediction comparison
print("\n10. Saving prediction comparison...")

test_df[
    [
        "segment",
        "direction",
        "hour",
        "Actual",
        "Predicted",
        "Absolute_Error"
    ]
].head(10000).to_csv(
    REPORT_DIR / "detailed_prediction_comparison.csv",
    index=False
)

# 12. Final report
print("\n===== EVALUATION COMPLETED =====")

print("Overall MAE:", round(mae, 2), "seconds")
print("Overall RMSE:", round(rmse, 2), "seconds")
print("Overall R2:", round(r2, 4))

print("\nAll evaluation reports saved in:")
print(REPORT_DIR)
