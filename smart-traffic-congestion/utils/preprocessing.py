"""Data creation, loading and feature engineering shared by training and the app."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "traffic_data.csv"
MODEL_PATH = ROOT / "models" / "traffic_model.pkl"

LABELS = ["Low", "Moderate", "High"]
ROADS = {"Highway": (4000, 90), "Arterial": (2200, 55), "Local": (900, 35)}  # capacity, free speed
WEATHER = ["Clear", "Cloudy", "Rain", "Fog"]
NUMERIC = ["hour", "day_of_week", "is_weekend", "temperature", "rainfall_mm",
           "traffic_volume", "avg_speed"]
CATEGORICAL = ["weather", "road_type"]
FEATURES = NUMERIC + CATEGORICAL


def generate_data(days: int = 180, seed: int = 42) -> pd.DataFrame:
    """Create SYNTHETIC hourly records (not real measurements) for three road types."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2025-01-01", periods=days * 24, freq="h")
    n, hour = len(times), times.hour.to_numpy()
    weekend = times.dayofweek.to_numpy() >= 5
    # Daily demand: two rush-hour peaks on weekdays, one midday peak on weekends
    peak = lambda centre, width: np.exp(-(((hour - centre) / width) ** 2))
    demand = np.where(weekend, 0.15 + 0.50 * peak(14, 5),
                      0.15 + 0.70 * peak(9, 2) + 0.75 * peak(18, 2.5) + 0.30 * peak(13, 4))
    weather = rng.choice(WEATHER, size=n, p=[0.5, 0.25, 0.18, 0.07])
    rain = np.where(weather == "Rain", rng.gamma(2.0, 3.0, n), 0.0)
    temp = 27 + 5 * np.sin((hour - 9) / 24 * 2 * np.pi) + rng.normal(0, 2, n) - 3 * (rain > 0)
    slow = np.select([weather == "Rain", weather == "Fog"], [1.15, 1.10], 1.0)

    frames = []
    for road, (capacity, free_speed) in ROADS.items():
        ratio = np.clip(demand * slow * rng.normal(1, 0.12, n), 0.03, 1.2)
        frames.append(pd.DataFrame({
            "date_time": times, "road_type": road,
            "traffic_volume": (ratio * capacity).round(),
            "avg_speed": np.clip(free_speed * (1 - 0.55 * ratio ** 2)
                                 + rng.normal(0, 3, n), 5, None).round(1),
            "temperature": temp.round(1), "weather": weather, "rainfall_mm": rain.round(1),
            "data_source": "synthetic",
        }))
    df = pd.concat(frames, ignore_index=True)
    for col in ["temperature", "avg_speed", "weather"]:  # realistic gaps to clean up
        df.loc[rng.random(len(df)) < 0.01, col] = np.nan
    return df


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}. Run: python train_model.py")
    return pd.read_csv(DATA_PATH, parse_dates=["date_time"]).drop_duplicates()


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = df["date_time"].dt.hour
    df["day"] = df["date_time"].dt.day
    df["day_of_week"] = df["date_time"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_target(df: pd.DataFrame) -> pd.DataFrame:
    """Label = congestion in the NEXT hour, from next-hour volume / road capacity.

    Low: below 0.45, Moderate: 0.45 to below 0.75, High: 0.75 and above.
    """
    df = add_time_features(df).sort_values(["road_type", "date_time"])
    group = df.groupby("road_type")
    next_volume = group["traffic_volume"].shift(-1)
    gap = group["date_time"].shift(-1) - df["date_time"]
    ratio = next_volume / df["road_type"].map({k: v[0] for k, v in ROADS.items()})
    df["congestion"] = pd.cut(ratio, [-np.inf, 0.45, 0.75, np.inf], labels=LABELS, right=False)
    df = df[(gap == pd.Timedelta(hours=1)) & df["congestion"].notna()]
    df["congestion"] = df["congestion"].astype(str)
    return df.sort_values("date_time").reset_index(drop=True)
