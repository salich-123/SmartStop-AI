
import time
import winsound
from datetime import datetime, timedelta

print("\n===== SMARTSTOP AI - LIVE ALARM TEST =====")

# Test journey duration (10 seconds)
predicted_travel_seconds = 10

# Alert 3 seconds before arrival
alert_before_seconds = 3

# 1. Calculate timings
departure_time = datetime.now()

estimated_arrival = departure_time + timedelta(
    seconds=predicted_travel_seconds
)

alarm_trigger_time = estimated_arrival - timedelta(
    seconds=alert_before_seconds
)

wait_seconds = (
    alarm_trigger_time - datetime.now()
).total_seconds()

print("\nDeparture time:", departure_time.strftime("%H:%M:%S"))
print("Estimated arrival:", estimated_arrival.strftime("%H:%M:%S"))
print("Alarm time:", alarm_trigger_time.strftime("%H:%M:%S"))

# 2. Wait until alarm time
print("\nAlarm is scheduled. Waiting...")

while wait_seconds > 0:
    print("Time until alert:", round(wait_seconds), "seconds")
    time.sleep(1)
    wait_seconds = (
        alarm_trigger_time - datetime.now()
    ).total_seconds()

# 3. Trigger alarm
print("\n===== DESTINATION ALERT =====")

print("Your destination stop is approaching!")
print("Please get ready to get off the bus.")

# Windows beep sound
for _ in range(3):
    winsound.Beep(1000, 700)
    time.sleep(0.3)

print("\n===== ALARM TEST COMPLETED =====")
