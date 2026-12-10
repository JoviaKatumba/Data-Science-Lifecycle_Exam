"""Data collection: Open-Meteo hourly weather (Kampala) and synthetic text corpus
Group B35097_B40339 | DSC8203 Data Science Lifecycle | random seed 42
Run from the repository root:  python scripts/<this file>
(Extracted from the executed notebook, which is the authoritative, explained version.)
"""
import matplotlib
matplotlib.use("Agg")
def display(x):
    print(x)

# ---- shared setup (notebook cell 2) ----
import os
import re
import time
import requests
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

# Reproducibility
SEED = 42
np.random.seed(SEED)

# Project directory
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

# Group members' access numbers
ACCESS_NO_1 = "B35097"
ACCESS_NO_2 = "B40339"

RAW_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_raw.csv"
TEXT_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_text.csv"
CLEAN_FILE = f"{ACCESS_NO_1}_{ACCESS_NO_2}_clean.csv"

# ---- notebook cell 5 ----
import certifi
import truststore
import requests
# import pandas as pd

# Open-Meteo historical weather API

BASE_URL = "https://archive-api.open-meteo.com/v1/archive"
# BASE_URL = "https://archive-api.open-meteo.com/v1/archive?latitude=52.52&longitude=13.41&start_date=2026-11-18&end_date=2026-12-02&hourly=temperature_2m&utm_source=chatgpt.com&format=csv"

params = {
    "latitude": 0.3476,
    "longitude": 32.5825,
    "start_date": "2015-01-01",
    "end_date": "2025-12-31",

    "hourly": [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation",
        "wind_speed_10m",
        "wind_direction_10m",
        "surface_pressure",
        "cloud_cover"
    ],

    "timezone": "Africa/Kampala",
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",
    "precipitation_unit": "mm"
}

# Use Windows' trusted certificate store for HTTPS verification.
truststore.inject_into_ssl()

response = requests.get(
    BASE_URL,
    params=params,
    timeout=120
)

response.raise_for_status()

weather_json = response.json()

# Convert API response into DataFrame
weather_df = pd.DataFrame(weather_json["hourly"])

# Rename columns
weather_df.rename(columns={
    "time": "datetime",
    "temperature_2m": "temperature",
    "relative_humidity_2m": "humidity",
    "precipitation": "precipitation",
    "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction",
    "surface_pressure": "pressure",
    "cloud_cover": "cloud_cover"
}, inplace=True)

weather_df["datetime"] = pd.to_datetime(
    weather_df["datetime"]
)

# Add source metadata
weather_df["location"] = "Kampala, Uganda"
weather_df["latitude"] = weather_json["latitude"]
weather_df["longitude"] = weather_json["longitude"]
weather_df["data_source"] = "Open-Meteo ERA5 archive"

# Save raw dataset
weather_df.to_csv(
    DATA_DIR / RAW_FILE,
    index=False
)

print("Dataset shape:", weather_df.shape)
print(weather_df.head())

# ---- notebook cell 7 ----
from pathlib import Path
import random
import pandas as pd

OUTPUT_FILE = DATA_DIR / TEXT_FILE
# DATA_DIR = Path(".")
# TEXT_FILE = "AccessNos_text.csv"
NUM_DOCS = 320
SEED = 42

REGIONS = [
    "Central Uganda",
    "Eastern Uganda",
    "Western Uganda",
    "Northern Uganda",
    "Karamoja sub-region",
    "Lake Victoria basin",
]

CROPS = [
    "maize",
    "robusta coffee",
    "beans",
    "cassava",
    "sorghum",
    "banana",
]

WEATHER_EVENTS = [
    "below-average rainfall",
    "prolonged dry spells",
    "heavy rainfall and localized flooding",
    "erratic onset of seasonal rains",
    "above-average precipitation",
    "flash floods and soil waterlogging",
    "mid-season drought stress",
    "high daytime temperatures with low soil moisture",
]

FORECAST_SOURCES = [
    "seasonal rainfall forecast",
    "short-term weather outlook",
    "agrometeorological advisory",
    "climate risk bulletin",
    "early warning update",
]

PLANNING_ACTIONS = [
    "adjusting planting dates and seed varieties",
    "staggering land preparation and weeding schedules",
    "improving drainage channels and soil conservation",
    "prioritizing drought-tolerant crop varieties",
    "timing fertilizer application and harvest windows",
    "revising irrigation and water-harvesting plans",
]

TEMPLATES = [
    "A {forecast} for {region} projects {event} during the upcoming agricultural window, affecting {crop} cultivation and prompting extension officers to advise {action}.",
    "Farmers in {region} report {event} this season, raising concerns over {crop} yield stability and seasonal rainfall prediction accuracy for agricultural planning.",
    "Agrometeorological monitoring in {region} highlights how {event} interacts with extreme weather patterns, guiding decisions on {crop} planting and {action}.",
    "Recent climate analysis for {region} links {event} to {crop} production risk, emphasizing timely seasonal rainfall forecasts and {action}.",
]


def generate_synthetic_corpus(num_docs: int = NUM_DOCS, seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict] = []

    for i in range(1, num_docs + 1):
        region = rng.choice(REGIONS)
        crop = rng.choice(CROPS)
        event = rng.choice(WEATHER_EVENTS)
        forecast = rng.choice(FORECAST_SOURCES)
        action = rng.choice(PLANNING_ACTIONS)
        template = rng.choice(TEMPLATES)

        text = template.format(
            forecast=forecast,
            region=region,
            event=event,
            crop=crop,
            action=action,
        )

        # Add occasional second sentence for realistic length variation
        if rng.random() < 0.65:
            secondary_crop = rng.choice([c for c in CROPS if c != crop])
            secondary_event = rng.choice([e for e in WEATHER_EVENTS if e != event])
            text += (
                f" District agricultural planners are also monitoring {secondary_event} "
                f"to protect {secondary_crop} output and food security."
            )

        year = rng.choice(range(2018, 2027))
        rows.append({
            "AccessNo": f"SYN_{i:04d}",
            "year": year,
            "region": region,
            "crop": crop,
            "is_synthetic": True,
            "text": text,
        })

    return pd.DataFrame(rows)


def main() -> None:
    df = generate_synthetic_corpus(NUM_DOCS, SEED)
    TEXT_FILE.mkdir(parents=True, exist_ok=True)
    df.to_csv(TEXT_FILE, index=False)
    print(f"Generated {len(df)} synthetic documents and saved to {TEXT_FILE}")


if __name__ == "__main__":
   # TEXT_FILE = DATA_DIR / TEXT_FILE
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = generate_synthetic_corpus(NUM_DOCS, SEED)
    df.to_csv(OUTPUT_FILE, index=False)

    print(f"Generated {len(df)} documents and saved to {OUTPUT_FILE}")
    print(df.shape)
