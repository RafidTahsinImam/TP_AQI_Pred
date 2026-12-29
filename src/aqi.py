"""Convert PM2.5 (µg/m³) to the US AQI, using the EPA's 2024 table."""

# lowest PM2.5, highest PM2.5, lowest AQI, highest AQI, category
BREAKS = [(0.0, 9.0, 0, 50, "Good"),
          (9.1, 35.4, 51, 100, "Moderate"),
          (35.5, 55.4, 101, 150, "Unhealthy for sensitive groups"),
          (55.5, 125.4, 151, 200, "Unhealthy"),
          (125.5, 225.4, 201, 300, "Very unhealthy"),
          (225.5, 325.4, 301, 500, "Hazardous")]


def pm25_to_aqi(pm25):
    c = int(max(pm25, 0) * 10 + 1e-6) / 10            # the EPA cuts to one decimal, no rounding up
    for lo, hi, aqi_lo, aqi_hi, category in BREAKS:
        if c <= hi:
            return round((aqi_hi - aqi_lo) / (hi - lo) * (c - lo) + aqi_lo), category
    return 500, "Hazardous"