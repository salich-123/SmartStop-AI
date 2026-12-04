
from datetime import datetime, timedelta

print("\n===== SMARTSTOP AI - STOP ALARM SYSTEM =====")

# 1. Sample journey details
departure_time = datetime(2024, 9, 15, 8, 30, 0)

predicted_travel_seconds = 377.93

# 2. Set alert time before destination
alert_before_minutes = 2

# 3. Calculate estimated arrival
estimated_arrival = departure_time + timedelta(
    seconds=predicted_travel_seconds
)

# 4. Calculate alarm trigger time
alarm_trigger_time = estimated_arrival - timedelta(
    minutes=alert_before_minutes
)

# 5. Display journey information
print("\n1. Journey Information")

print("Departure time:", departure_time)
print("Predicted travel time:", round(predicted_travel_seconds, 2), "seconds")
print("Estimated arrival:", estimated_arrival)

# 6. Display alarm information
print("\n2. Stop Alarm Information")

print("Alert before destination:", alert_before_minutes, "minutes")
print("Alarm trigger time:", alarm_trigger_time)

# 7. Check alarm timing
print("\n3. Alarm Status")

if alarm_trigger_time <= departure_time:
    print("ALARM: Trigger immediately")
else:
    print("ALARM: Scheduled before estimated arrival")

print("\nPassenger alert:")
print("Your destination stop is approaching!")

print("\n===== STOP ALARM CALCULATION COMPLETED =====")
