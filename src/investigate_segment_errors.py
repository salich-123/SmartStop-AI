
import pandas as pd
import numpy as np
from pathlib import Path

print("\n===== SMARTSTOP AI - SEGMENT ERROR INVESTIGATION =====")

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "segment_level_cleaned.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "segment_investigation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load dataset
print("\n1. Loading dataset...")

df = pd.read_csv(DATA_FILE, parse_dates=["start_time"])

df = df.dropna(subset=["start_time", "run_time_in_seconds"])
df = df[df["run_time_in_seconds"] > 0].copy()

print("Total records:", len(df))

# 2. Select Segment 1
print("\n2. Investigating Segment 1...")

segment_df = df[df["segment"] == 1].copy()

print("Segment 1 records:", len(segment_df))
print("Devices:", segment_df["deviceid"].nunique())
print("Directions:", segment_df["direction"].unique())
print("Start points:", segment_df["start_point"].unique())
print("End points:", segment_df["end_point"].unique())

# 3. Travel-time statistics
print("\n3. Segment 1 travel-time statistics...")

print(segment_df["run_time_in_seconds"].describe())

# 4. Travel-time groups
print("\n4. Travel-time distribution groups...")

bins = [0, 60, 120, 220, 600, 1800, float("inf")]

labels = [
    "1-60 sec",
    "61-120 sec",
    "121-220 sec",
    "221-600 sec",
    "601-1800 sec",
    "Above 1800 sec"
]

segment_df["travel_time_group"] = pd.cut(
    segment_df["run_time_in_seconds"],
    bins=bins,
    labels=labels
)

distribution = (
    segment_df["travel_time_group"]
    .value_counts(sort=False)
    .reset_index()
)

distribution.columns = ["Travel_Time_Group", "Record_Count"]

distribution.to_csv(
    OUTPUT_DIR / "segment_1_travel_distribution.csv",
    index=False
)

print(distribution.to_string(index=False))

# 5. Hourly analysis
print("\n5. Hourly travel-time analysis...")

segment_df["hour"] = segment_df["start_time"].dt.hour

hourly = (
    segment_df
    .groupby("hour")
    .agg(
        record_count=("run_time_in_seconds", "count"),
        average_time=("run_time_in_seconds", "mean"),
        median_time=("run_time_in_seconds", "median"),
        maximum_time=("run_time_in_seconds", "max")
    )
    .reset_index()
)

hourly.to_csv(
    OUTPUT_DIR / "segment_1_hourly_analysis.csv",
    index=False
)

print(hourly.to_string(index=False))

# 6. Device analysis
print("\n6. Device-wise analysis...")

device_analysis = (
    segment_df
    .groupby("deviceid")
    .agg(
        record_count=("run_time_in_seconds", "count"),
        average_time=("run_time_in_seconds", "mean"),
        median_time=("run_time_in_seconds", "median"),
        maximum_time=("run_time_in_seconds", "max")
    )
    .reset_index()
    .sort_values("average_time", ascending=False)
)

device_analysis.to_csv(
    OUTPUT_DIR / "segment_1_device_analysis.csv",
    index=False
)

print("\nTop 10 devices by average travel time:")
print(device_analysis.head(10).to_string(index=False))

# 7. Inspect extreme records
print("\n7. Top 20 longest Segment 1 records...")

extreme_records = (
    segment_df
    .nlargest(20, "run_time_in_seconds")
    [[
        "date",
        "deviceid",
        "direction",
        "start_point",
        "end_point",
        "start_time",
        "run_time_in_seconds"
    ]]
)

extreme_records.to_csv(
    OUTPUT_DIR / "segment_1_extreme_records.csv",
    index=False
)

print(extreme_records.to_string(index=False))

print("\nReports saved in:", OUTPUT_DIR)
print("\n===== SEGMENT INVESTIGATION COMPLETED =====")
