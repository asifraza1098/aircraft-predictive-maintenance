import numpy as np

rolling_sensors = ["sensor_2", "sensor_4", "sensor_11", "sensor_12", "sensor_15"]
windows = [5, 10, 20]


def rolling_slope(values):
    """Slope per cycle within a consecutive historical window."""
    values = np.asarray(values, dtype=float)

    if len(values) < 2:
        return 0.0

    x = np.arange(len(values), dtype=float)
    x_centered = x - x.mean()

    return np.dot(x_centered, values - values.mean()) / np.dot(x_centered, x_centered)


def engineer_features(df):
    """Create features using only current and historical rows."""
    result = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True).copy()

    for sensor in rolling_sensors:
        grouped = result.groupby("unit_id")[sensor]

        for window in windows:
            rolling = grouped.rolling(window=window, min_periods=1)

            result[f"{sensor}_mean_{window}"] = rolling.mean().reset_index(
                level=0, drop=True
            )

            result[f"{sensor}_std_{window}"] = (
                rolling.std(ddof=0).reset_index(level=0, drop=True).fillna(0)
            )

            result[f"{sensor}_slope_{window}"] = rolling.apply(
                rolling_slope, raw=True
            ).reset_index(level=0, drop=True)

    return result
