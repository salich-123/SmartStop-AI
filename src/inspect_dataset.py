
import pandas as pd
from pathlib import Path

# Dataset location
file_path = Path("data/raw/segment_level_data.csv")

print("\n===== SMARTSTOP AI - DATASET INSPECTION =====")

if not file_path.exists():
    print("Dataset file not found!")
    raise SystemExit

# Display first 5 records
df_sample = pd.read_csv(file_path, nrows=5)

print("\n1. COLUMN NAMES")
print(df_sample.columns.tolist())

print("\n2. FIRST 5 RECORDS")
print(df_sample.to_string(index=False))

# Inspect complete dataset in chunks
total_rows = 0
missing_values = None
data_types = None

for chunk in pd.read_csv(file_path, chunksize=100000):
    total_rows += len(chunk)

    current_missing = chunk.isnull().sum()

    if missing_values is None:
        missing_values = current_missing
        data_types = chunk.dtypes
    else:
        missing_values += current_missing

print("\n3. TOTAL ROWS")
print(total_rows)

print("\n4. TOTAL COLUMNS")
print(len(df_sample.columns))

print("\n5. DATA TYPES")
print(data_types)

print("\n6. MISSING VALUES")
print(missing_values)

print("\n7. DUPLICATE ROWS")
duplicates = 0

for chunk in pd.read_csv(file_path, chunksize=100000):
    duplicates += chunk.duplicated().sum()

print(duplicates)

print("\n===== INSPECTION COMPLETED =====")
