
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# SMARTSTOP AI - EXPLORATORY DATA ANALYSIS
# ==========================================

INPUT_FILE = Path("data/processed/segment_level_cleaned.csv")
OUTPUT_DIR = Path("reports/eda")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

print("\n===== SMARTSTOP AI - EDA ANALYSIS =====")

# 1. Load cleaned dataset
print("\n1. Loading cleaned dataset...")

df = pd.read_csv(
    INPUT_FILE,
    parse_dates=[
        "date",
        "start_time",
        "arrival_time",
        "departure_time"
    ]
)

print(f"Total records: {len(df)}")
print(f"Total columns: {len(df.columns)}")

# 2. Create time-based features for analysis
df["hour"] = df["start_time"].dt.hour
df["day_of_week"] = df["start_time"].dt.dayofweek
df["day_name"] = df["start_time"].dt.day_name()

print("\n2. Dataset date range:")
print(f"Start: {df['date'].min()}")
print(f"End: {df['date'].max()}")

# 3. General statistical summary
print("\n3. Travel duration statistics:")
print(df["run_time_in_seconds"].describe())

print("\nDwell time statistics:")
print(df["dwell_time_in_seconds"].describe())

# ==========================================
# CHART 1: DAILY BUS ACTIVITY
# ==========================================

print("\n4. Creating daily bus activity chart...")

daily_activity = (
    df.groupby(df["date"].dt.date)
    .size()
)

plt.figure(figsize=(12, 5))
daily_activity.plot(kind="line", marker="o")

plt.title("Daily Bus Segment Activity")
plt.xlabel("Date")
plt.ylabel("Number of Segment Records")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "01_daily_activity.png")
plt.close()

# ==========================================
# CHART 2: TRAVEL TIME DISTRIBUTION
# ==========================================

print("5. Creating travel time distribution chart...")

positive_runtime = df.loc[
    df["run_time_in_seconds"] > 0,
    "run_time_in_seconds"
]

upper_limit = positive_runtime.quantile(0.99)

plt.figure(figsize=(10, 5))

sns.histplot(
    positive_runtime.clip(upper=upper_limit),
    bins=50,
    kde=True
)

plt.title("Bus Segment Travel Time Distribution")
plt.xlabel("Travel Time (Seconds)")
plt.ylabel("Frequency")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "02_travel_time_distribution.png")
plt.close()

# ==========================================
# CHART 3: TOP 15 SLOWEST SEGMENTS
# ==========================================

print("6. Finding slowest route segments...")

segment_analysis = (
    df.groupby("segment")
    .agg(
        average_runtime=("run_time_in_seconds", "mean"),
        total_records=("run_time_in_seconds", "count")
    )
    .query("total_records >= 30")
    .sort_values("average_runtime", ascending=False)
    .head(15)
)

segment_analysis.to_csv(
    OUTPUT_DIR / "top_15_slowest_segments.csv"
)

plt.figure(figsize=(11, 7))

sns.barplot(
    data=segment_analysis.reset_index(),
    x="average_runtime",
    y="segment"
)

plt.title("Top 15 Slowest Route Segments")
plt.xlabel("Average Travel Time (Seconds)")
plt.ylabel("Segment ID")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "03_slowest_segments.png")
plt.close()

# ==========================================
# CHART 4: HOURLY AVERAGE TRAVEL TIME
# ==========================================

print("7. Analysing hourly travel patterns...")

hourly_analysis = (
    df.groupby("hour")["run_time_in_seconds"]
    .agg(["mean", "count"])
)

hourly_analysis.to_csv(
    OUTPUT_DIR / "hourly_travel_analysis.csv"
)

plt.figure(figsize=(11, 5))

plt.plot(
    hourly_analysis.index,
    hourly_analysis["mean"],
    marker="o"
)

plt.title("Average Bus Travel Time by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Travel Time (Seconds)")
plt.xticks(range(24))
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "04_hourly_travel_time.png")
plt.close()

# ==========================================
# CHART 5: DWELL TIME DISTRIBUTION
# ==========================================

print("8. Analysing bus dwell time...")

dwell_sample = df["dwell_time_in_seconds"].sample(
    n=min(50000, len(df)),
    random_state=42
)

plt.figure(figsize=(9, 5))

sns.boxplot(
    x=dwell_sample,
    showfliers=False
)

plt.title("Bus Dwell Time Distribution")
plt.xlabel("Dwell Time (Seconds)")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "05_dwell_time_boxplot.png")
plt.close()

# ==========================================
# CHART 6: DIRECTION-WISE TRAVEL TIME
# ==========================================

print("9. Comparing travel time by direction...")

direction_sample = df.sample(
    n=min(50000, len(df)),
    random_state=42
)

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=direction_sample,
    x="direction",
    y="run_time_in_seconds",
    showfliers=False
)

plt.title("Travel Time Comparison by Direction")
plt.xlabel("Direction")
plt.ylabel("Travel Time (Seconds)")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "06_direction_comparison.png")
plt.close()

# ==========================================
# CHART 7: ZERO RUNTIME INVESTIGATION
# ==========================================

print("10. Investigating zero travel-time records...")

zero_runtime = df[
    df["run_time_in_seconds"] == 0
]

zero_by_segment = (
    zero_runtime.groupby("segment")
    .size()
    .sort_values(ascending=False)
    .head(10)
)

zero_by_segment.to_csv(
    OUTPUT_DIR / "zero_runtime_segments.csv"
)

if not zero_by_segment.empty:

    plt.figure(figsize=(10, 5))

    zero_by_segment.sort_values().plot(
        kind="barh"
    )

    plt.title("Top Segments with Zero Travel Time")
    plt.xlabel("Number of Zero Runtime Records")
    plt.ylabel("Segment ID")
    plt.tight_layout()

    plt.savefig(OUTPUT_DIR / "07_zero_runtime_segments.png")
    plt.close()

# ==========================================
# CHART 8: FEATURE CORRELATION
# ==========================================

print("11. Analysing operational feature relationships...")

correlation_columns = [
    "run_time_in_seconds",
    "dwell_time_in_seconds",
    "hour",
    "day_of_week"
]

correlation = df[correlation_columns].corr()

correlation.to_csv(
    OUTPUT_DIR / "feature_correlation.csv"
)

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Operational Feature Correlation")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "08_feature_correlation.png")
plt.close()

# ==========================================
# FINAL SUMMARY
# ==========================================

print("\n===== EDA SUMMARY =====")

print(f"Total records analysed: {len(df)}")

print(f"Average travel time: {df['run_time_in_seconds'].mean():.2f} seconds")

print(f"Average dwell time: {df['dwell_time_in_seconds'].mean():.2f} seconds")

print(f"Zero runtime records: {len(zero_runtime)}")

print(f"Unique route segments: {df['segment'].nunique()}")

print(f"Unique buses/devices: {df['deviceid'].nunique()}")

print(f"Unique trips: {df['trip_id'].nunique()}")

print(f"\nAll EDA outputs saved in: {OUTPUT_DIR}")

print("\n===== EDA ANALYSIS COMPLETED =====")
