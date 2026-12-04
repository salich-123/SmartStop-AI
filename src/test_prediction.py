
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime, timedelta

print("\n===== SMARTSTOP AI - ETA PREDICTION TEST =====")

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_FILE = BASE_DIR / "models" / "random_forest_eta_model.pkl"

# 1. Load saved model
print("\n1. Loading best Random Forest model...")

saved_model = joblib.load(MODEL_FILE)

model = saved_model["model"]

# Original model feature list
features = [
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

print("Model loaded successfully!")
print("Features:", features)

# 2. Prepare sample route
print("\n2. Preparing sample route...")

sample_time = datetime(2024, 9, 15, 8, 30)

sample = pd.DataFrame([{
    "direction": 1,
    "segment": 1,
    "start_point": 1000,
    "end_point": 101,
    "hour": sample_time.hour,
    "day_of_week": sample_time.weekday(),
    "month": sample_time.month,
    "is_weekend": int(sample_time.weekday() in [5, 6]),
    "is_peak_hour": int(
        7 <= sample_time.hour <= 10
        or 16 <= sample_time.hour <= 19
    )
}])

sample = sample[features]

print(sample.to_string(index=False))

# 3. Predict travel time
print("\n3. Predicting travel duration...")

log_prediction = model.predict(sample)[0]

predicted_seconds = max(0, np.expm1(log_prediction))

minutes = int(predicted_seconds // 60)
seconds = int(predicted_seconds % 60)

print("\n===== PREDICTION RESULT =====")

print("Route: 1000 -> 101")
print("Predicted travel time:", round(predicted_seconds, 2), "seconds")
print("Estimated duration:", minutes, "minutes", seconds, "seconds")

# 4. Calculate arrival time
print("\n4. Calculating estimated arrival time...")

estimated_arrival = sample_time + timedelta(
    seconds=float(predicted_seconds)
)

print("Sample departure time:", sample_time)
print("Estimated arrival time:", estimated_arrival)

print("\n===== ETA TEST COMPLETED =====")
