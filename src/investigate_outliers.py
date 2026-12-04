
import pandas as pd
from pathlib import Path

print("\n===== SMARTSTOP AI - OUTLIER INVESTIGATION =====")

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "processed" / "smartstop_ml_dataset.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "outlier_investigation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load ML dataset
print("\n1. Loading feature-engineered dataset...")

df = pd.read_csv(INPUT_FILE)

print("Total records:", len(df))

# 2. Calculate IQR upper limit
print("\n2. Calculating unusual travel-time limit...")

q1 = df["run_time_in_seconds"].quantile(0.25)
q3 = df["run_time_in_seconds"].quantile(0.75)

iqr = q3 - q1
upper_limit = q3 + (1.5 * iqr)

print("Q1:", round(q1, 2))
print("Q3:", round(q3, 2))
print("IQR:", round(iqr, 2))
print("Upper limit:", round(upper_limit, 2), "seconds")

# 3. Separate unusual records for investigation
print("\n3. Identifying unusually long travel times...")

unusual_df = df[
    df["run_time_in_seconds"] > upper_limit
].copy()

print("Unusual records:", len(unusual_df))
print(
    "Percentage:",
    round(len(unusual_df) / len(df) * 100, 2),
    "%"
)

# 4. Analyse unusual records by route segment
print("\n4. Analysing unusual travel times by segment...")

segment_analysis = (
    unusual_df
    .groupby(["segment", "start_point", "end_point", "direction"])
    .agg(
        unusual_record_count=("run_time_in_seconds", "count"),
        average_travel_time=("run_time_in_seconds", "mean"),
        median_travel_time=("run_time_in_seconds", "median"),
        maximum_travel_time=("run_time_in_seconds", "max")
    )
    .reset_index()
    .sort_values("unusual_record_count", ascending=False)
)

segment_analysis.to_csv(
    OUTPUT_DIR / "unusual_travel_by_segment.csv",
    index=False
)

print("\nTop 15 segments with unusual records:")
print(segment_analysis.head(15).to_string(index=False))

# 5. Analyse unusual records by hour
print("\n5. Analysing unusual records by hour...")

hour_analysis = (
    unusual_df
    .groupby("hour")
    .agg(
        unusual_record_count=("run_time_in_seconds", "count"),
        average_travel_time=("run_time_in_seconds", "mean")
    )
    .reset_index()
    .sort_values("unusual_record_count", ascending=False)
)

hour_analysis.to_csv(
    OUTPUT_DIR / "unusual_travel_by_hour.csv",
    index=False
)

print("\nUnusual records by hour:")
print(hour_analysis.to_string(index=False))

# 6. Analyse unusual records by bus/device
print("\n6. Analysing unusual records by bus/device...")

device_analysis = (
    unusual_df
    .groupby("deviceid")
    .agg(
        unusual_record_count=("run_time_in_seconds", "count"),
        average_travel_time=("run_time_in_seconds", "mean"),
        maximum_travel_time=("run_time_in_seconds", "max")
    )
    .reset_index()
    .sort_values("unusual_record_count", ascending=False)
)

device_analysis.to_csv(
    OUTPUT_DIR / "unusual_travel_by_device.csv",
    index=False
)

print("\nTop 10 devices with unusual records:")
print(device_analysis.head(10).to_string(index=False))

# 7. Inspect the longest travel-time records
print("\n7. Inspecting the 20 longest travel-time records...")

longest_records = (
    df.nlargest(20, "run_time_in_seconds")
    [[
        "deviceid",
        "direction",
        "segment",
        "start_point",
        "end_point",
        "hour",
        "day_of_week",
        "run_time_in_seconds"
    ]]
)

longest_records.to_csv(
    OUTPUT_DIR / "top_20_longest_travel_records.csv",
    index=False
)

print(longest_records.to_string(index=False))

# 8. Save overall investigation summary
summary = pd.DataFrame({
    "Metric": [
        "Total records",
        "IQR upper limit (seconds)",
        "Unusual records",
        "Unusual records percentage",
        "Unique segments with unusual records",
        "Unique devices with unusual records"
    ],
    "Value": [
        len(df),
        round(upper_limit, 2),
        len(unusual_df),
        round(len(unusual_df) / len(df) * 100, 2),
        unusual_df["segment"].nunique(),
        unusual_df["deviceid"].nunique()
    ]
})

summary.to_csv(
    OUTPUT_DIR / "investigation_summary.csv",
    index=False
)

print("\n===== INVESTIGATION SUMMARY =====")
print(summary.to_string(index=False))

print("\nReports saved in:", OUTPUT_DIR)
print("\n===== OUTLIER INVESTIGATION COMPLETED =====")
