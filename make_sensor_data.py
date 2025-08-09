import pandas as pd, numpy as np
from datetime import datetime, timedelta, timezone

# Generate timestamps for last 2 days, 1-min interval
start = datetime.now(timezone.utc) - timedelta(days=2)
periods = 2 * 24 * 60
rng = pd.date_range(start=start, periods=periods, freq='1min')

# Add daily temperature cycle + noise
hours = rng.hour + rng.minute/60.0
temp = 22 + 6*np.sin(2*np.pi*(hours/24.0)) + np.random.normal(0, 0.8, size=len(rng))

# Humidity inversely correlated to temp + noise, clipped to [20,95]
humidity = 55 - 5*np.sin(2*np.pi*(hours/24.0)) + np.random.normal(0, 2.0, size=len(rng))
humidity = np.clip(humidity, 20, 95)

df = pd.DataFrame({
    "timestamp": rng.astype(str),
    "temperature_c": np.round(temp, 2),
    "humidity_pct": np.round(humidity, 2)
})

df.to_csv("sensor_raw.csv", index=False)
print("Created sensor_raw.csv with", len(df), "rows")
