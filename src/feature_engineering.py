
import pandas as pd
from pathlib import Path

print("\n===== SMARTSTOP AI - FEATURE ENGINEERING =====")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "smartstop_ml_dataset.csv"
REPORT_DIR = BASE_DIR / "reports" / "feature_engineering"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load cleaned dataset
print("\n1. Loading cleaned dataset...")

df = pd.read_csv(INPUT_FILE)

print("Original records:", len(df))

# 2. Convert date and time columns
print("\n2. Converting date and time columns...")

df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")

# 3. Create time-based features
print("\n3. Creating time-based features...")

df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["month"] = df["start_time"].dt.month

df["is_weekend"] = (
    df["day_of_week"].isin([5, 6]).astype(int)
)

# Morning peak: 7 AM to 10 AM
# Evening peak: 4 PM to 7 PM
df["is_peak_hour"] = (
    df["hour"].between(7, 10)
    | df["hour"].between(16, 19)
).astype(int)

# 4. Select useful ML features
print("\n4. Selecting machine learning features...")

feature_columns = [
    "deviceid",
    "direction",
    "segment",
    "start_point",
    "end_point",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour"
]

target_column = "run_time_in_seconds"

ml_df = df[feature_columns + [target_column]].copy()

# 5. Remove records with missing feature or target values
print("\n5. Checking missing values...")

before_missing = len(ml_df)

ml_df = ml_df.dropna()

print("Records removed due to missing values:",
      before_missing - len(ml_df))

# 6. Exclude zero or negative travel-time targets
# Original cleaned dataset remains unchanged.
print("\n6. Preparing valid travel-time targets...")

before_target = len(ml_df)

ml_df = ml_df[ml_df[target_column] > 0].copy()

print("Zero/negative travel-time records excluded:",
      before_target - len(ml_df))

# 7. Check unusually long travel times
print("\n7. Checking unusually long travel times...")

q1 = ml_df[target_column].quantile(0.25)
q3 = ml_df[target_column].quantile(0.75)
iqr = q3 - q1

upper_limit = q3 + (1.5 * iqr)

unusual_count = (ml_df[target_column] > upper_limit).sum()

print("IQR upper limit:", round(upper_limit, 2), "seconds")
print("Records above this limit:", unusual_count)

# Keep these records for now.
# We will investigate outliers before model training.

# 8. Save feature-engineered dataset
print("\n8. Saving feature-engineered dataset...")

ml_df.to_csv(OUTPUT_FILE, index=False)

# 9. Generate feature summary report
summary = pd.DataFrame({
    "Column": ml_df.columns,
    "Data Type": ml_df.dtypes.astype(str).values,
    "Missing Values": ml_df.isnull().sum().values,
    "Unique Values": ml_df.nunique().values
})

summary.to_csv(
    REPORT_DIR / "feature_summary.csv",
    index=False
)

# 10. Display final summary
print("\n===== FEATURE ENGINEERING SUMMARY =====")

print("Original records:", len(df))
print("Final ML records:", len(ml_df))
print("Total input features:", len(feature_columns))
print("Target column:", target_column)

print("\nFeatures created:")
print([
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_peak_hour"
])

print("\nFinal dataset columns:")
print(ml_df.columns.tolist())

print("\nTarget statistics:")
print(ml_df[target_column].describe())

print("\nSaved ML dataset:", OUTPUT_FILE)
print("Saved feature report:", REPORT_DIR / "feature_summary.csv")

print("\n===== FEATURE ENGINEERING COMPLETED =====")
