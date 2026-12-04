
import pandas as pd
import numpy as np
import joblib
import time
import winsound

from pathlib import Path
from datetime import datetime, timedelta

print("\n========================================")
print("          SMARTSTOP AI SYSTEM")
print("     Intelligent Bus Stop Alarm")
print("========================================")

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE_DIR / "models" / "random_forest_eta_model.pkl"

# 1. Load trained ML model
print("\n1. Loading trained ML model...")

saved_model = joblib.load(MODEL_FILE)
model = saved_model["model"]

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

# 2. Get passenger journey details
print("\n2. Enter your journey details")

direction = int(input("Enter direction (1 or 2): "))
segment = int(input("Enter segment ID: "))
start_point = int(input("Enter starting point ID: "))
end_point = int(input("Enter destination point ID: "))

alert_minutes = float(
    input("Alert how many minutes before arrival? (Default 2): ") or 2
)

if direction not in [1, 2]:
    raise ValueError("Direction must be 1 or 2.")

if alert_minutes < 0:
    raise ValueError("Alert time cannot be negative.")

# 3. Capture departure time
departure_time = datetime.now()

hour = departure_time.hour
day_of_week = departure_time.weekday()

is_weekend = int(day_of_week in [5, 6])

is_peak_hour = int(
    7 <= hour <= 10 or 16 <= hour <= 19
)

sample = pd.DataFrame([{
    "direction": direction,
    "segment": segment,
    "start_point": start_point,
    "end_point": end_point,
    "hour": hour,
    "day_of_week": day_of_week,
    "month": departure_time.month,
    "is_weekend": is_weekend,
    "is_peak_hour": is_peak_hour
}])

sample = sample[features]

# 4. Predict travel time
print("\n3. Predicting travel time...")

log_prediction = model.predict(sample)[0]
predicted_seconds = max(0, float(np.expm1(log_prediction)))

estimated_arrival = departure_time + timedelta(
    seconds=predicted_seconds
)

alarm_trigger_time = estimated_arrival - timedelta(
    minutes=alert_minutes
)

# 5. Display journey details
print("\n========================================")
print("             JOURNEY DETAILS")
print("========================================")

print("Starting point:", start_point)
print("Destination point:", end_point)
print("Departure time:", departure_time.strftime("%H:%M:%S"))

print(
    "Predicted travel duration:",
    round(predicted_seconds / 60, 2),
    "minutes"
)

print(
    "Estimated arrival:",
    estimated_arrival.strftime("%H:%M:%S")
)

print(
    "Alarm trigger time:",
    alarm_trigger_time.strftime("%H:%M:%S")
)

# 6. Wait until alarm time
print("\n4. SmartStop alarm is active...")

wait_seconds = (
    alarm_trigger_time - datetime.now()
).total_seconds()

if wait_seconds <= 0:
    print("\nDestination is approaching. Triggering alert now!")

else:
    print("Waiting for destination alert...")

    while wait_seconds > 0:
        remaining = int(np.ceil(wait_seconds))

        print(
            f"\rTime until alert: {remaining} seconds",
            end="",
            flush=True
        )

        time.sleep(min(1, wait_seconds))

        wait_seconds = (
            alarm_trigger_time - datetime.now()
        ).total_seconds()

# 7. Trigger alarm
print("\n\n========================================")
print("          DESTINATION ALERT!")
print("========================================")

print("Your destination stop is approaching!")
print("Please get ready to get off the bus.")

for _ in range(3):
    winsound.Beep(1000, 700)
    time.sleep(0.3)

print("\nSmartStop AI journey alert completed!")
print("========================================")
