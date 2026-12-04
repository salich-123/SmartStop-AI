
import pandas as pd
from pathlib import Path

# Project paths
input_path = Path("data/raw/segment_level_data.csv")
output_path = Path("data/processed/segment_level_cleaned.csv")

print("\n===== SMARTSTOP AI - DATA CLEANING =====")

# 1. Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv(input_path)

original_rows = len(df)
print(f"Original records: {original_rows}")

# 2. Convert date and timestamp columns
print("\n2. Converting date and time columns...")

datetime_columns = [
    "date",
    "start_time",
    "arrival_time",
    "departure_time"
]

for column in datetime_columns:
    df[column] = pd.to_datetime(
        df[column],
        errors="coerce"
    )

# 3. Check invalid timestamps
print("\n3. Checking invalid timestamps...")

invalid_timestamps = df[datetime_columns].isna().any(axis=1).sum()

print(f"Records with invalid timestamps: {invalid_timestamps}")

# 4. Check invalid travel durations
print("\n4. Checking travel duration values...")

negative_runtime = (df["run_time_in_seconds"] < 0).sum()
negative_dwell = (df["dwell_time_in_seconds"] < 0).sum()

zero_runtime = (df["run_time_in_seconds"] == 0).sum()

print(f"Negative travel durations: {negative_runtime}")
print(f"Negative dwell durations: {negative_dwell}")
print(f"Zero travel durations: {zero_runtime}")

# 5. Remove invalid records
print("\n5. Removing invalid records...")

df = df.dropna(subset=datetime_columns)

df = df[
    (df["run_time_in_seconds"] >= 0) &
    (df["dwell_time_in_seconds"] >= 0)
].copy()

# 6. Remove duplicate records
print("\n6. Checking duplicate records...")

duplicate_count = df.duplicated().sum()

print(f"Duplicate records found: {duplicate_count}")

df = df.drop_duplicates().copy()

# 7. Validate timestamp sequence
print("\n7. Validating timestamp sequence...")

invalid_sequence = (
    (df["arrival_time"] < df["start_time"]) |
    (df["departure_time"] < df["arrival_time"])
)

print(f"Invalid timestamp sequences: {invalid_sequence.sum()}")

df = df[~invalid_sequence].copy()

# 8. Save cleaned dataset
print("\n8. Saving cleaned dataset...")

output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

# 9. Final report
print("\n===== CLEANING SUMMARY =====")

print(f"Original records: {original_rows}")
print(f"Cleaned records: {len(df)}")
print(f"Removed records: {original_rows - len(df)}")
print(f"Total columns: {len(df.columns)}")
print(f"Remaining missing values: {df.isnull().sum().sum()}")

print("\nCleaned data types:")
print(df.dtypes)

print(f"\nSaved file: {output_path}")

print("\n===== DATA CLEANING COMPLETED =====")
