"""Cleaning, daily aggregation, feature engineering, EDA, hypothesis tests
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

# ---- notebook cell 9 ----
# Import raw datasets

weather = pd.read_csv(
    DATA_DIR / RAW_FILE
)

texts = pd.read_csv(
    DATA_DIR / TEXT_FILE
)

print("Weather shape:", weather.shape)
print("Text shape:", texts.shape)

print(weather.info())
print(texts.info())

# ---- notebook cell 12 ----
# Missing values
print("Missing values:")
print(weather.isnull().sum())

# Duplicate records
print("Duplicate records:",
      weather.duplicated().sum())

# Duplicate timestamps
print("Duplicate timestamps:",
      weather["datetime"].duplicated().sum())

# Descriptive statistics
print(weather.describe())

# Check invalid values
print("Invalid humidity:",
      ((weather["humidity"] < 0) |
       (weather["humidity"] > 100)).sum())

print("Negative precipitation:",
      (weather["precipitation"] < 0).sum())

print("Negative wind speed:",
      (weather["wind_speed"] < 0).sum())

# ---- notebook cell 13 ----
# Remove duplicates and validate observations
# Convert date to datetime
weather["datetime"] = pd.to_datetime(
    weather["datetime"],
    errors="coerce"
)

# Remove missing timestamps
weather = weather.dropna(
    subset=["datetime"]
)

# Remove duplicate timestamps
weather = weather.drop_duplicates(
    subset=["datetime"]
)

# Define physical validation conditions
valid = (
    weather["humidity"].between(0, 100) &
    weather["precipitation"].ge(0) &
    weather["wind_speed"].ge(0) &
    weather["cloud_cover"].between(0, 100) &
    weather["wind_direction"].between(0, 360) &
    weather["temperature"].between(-10, 60) &
    weather["pressure"].between(500, 1100)
)

# Retain records passing validation
weather = weather.loc[valid].copy()

print("Records after validation:", len(weather))

# ---- notebook cell 15 ----
# Check missingness before imputation
print(weather.isnull().sum())

numeric_cols = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "wind_direction",
    "pressure",
    "cloud_cover"
]

# Time interpolation for suitable continuous variables
weather = weather.sort_values("datetime")

interpolation_cols = [
    "temperature",
    "humidity",
    "wind_speed",
    "pressure",
    "cloud_cover"
]

# Apply time-weighted interpolation using datetime as the index
weather = weather.set_index("datetime")

weather[interpolation_cols] = weather[interpolation_cols].interpolate(
    method="time",
    limit=3,
    limit_direction="both"
)

weather = weather.reset_index()

# Do not interpolate precipitation automatically.
# Preserve unknown rainfall as missing.

# ---- notebook cell 17 ----
# Set datetime as index
weather = weather.set_index("datetime")

# Daily aggregation
daily = weather.resample("D").agg({

    "temperature": "mean",
    "humidity": "mean",
    "precipitation": "sum",
    "wind_speed": "mean",
    "wind_direction": "mean",
    "pressure": "mean",
    "cloud_cover": "mean"

}).reset_index()

daily.rename(
    columns={"datetime": "date"},
    inplace=True
)

print(daily.shape)
print(daily.head())

# ---- notebook cell 19 ----
# Extract date-related features

daily["month"] = daily["date"].dt.month
daily["year"] = daily["date"].dt.year
daily["day_of_week"] = daily["date"].dt.dayofweek

# Seasonal grouping
def classify_season(month):

    if month in [3, 4, 5]:
        return "MAM"

    elif month in [6, 7, 8]:
        return "JJA"

    elif month in [9, 10, 11]:
        return "SON"

    else:
        return "DJF"

daily["season"] = daily["month"].apply(
    classify_season
)

# Rainfall occurrence
daily["rainfall_occurrence"] = (
    daily["precipitation"] > 0
).astype(int)

# Provisional heavy rainfall indicator
daily["heavy_rainfall"] = (
    daily["precipitation"] >= 20
).astype(int)

# Lagged rainfall
daily["previous_day_rainfall"] = (
    daily["precipitation"].shift(1)
)

# Seven-day rolling rainfall
daily["rainfall_7day"] = (
    daily["precipitation"]
    .rolling(7, min_periods=7)
    .sum()
)

print(daily.head())

# ---- notebook cell 21 ----
# Prepare text dataset

texts = texts.copy()

# The synthetic text dataset had only a year and no publication date.
# Create a UTC publication date at the start of each year.
if "publication_date" not in texts.columns:
    texts["publication_date"] = pd.to_datetime(
        texts["year"].astype("string") + "-01-01",
        utc=True,
        errors="coerce"
    )
else:
    texts["publication_date"] = pd.to_datetime(
        texts["publication_date"],
        utc=True,
        errors="coerce"
    )

# Use the synthetic document identifier as the document ID.
if "document_id" not in texts.columns:
    texts["document_id"] = texts["AccessNo"]

texts = texts.dropna(
    subset=["publication_date"]
)

# Convert publication dates to Uganda local dates
texts["date"] = (
    texts["publication_date"]
    .dt.tz_convert("Africa/Kampala")
    .dt.date
)

daily["date"] = daily["date"].dt.date

# Count documents per date
text_counts = (
    texts.groupby("date")
    .agg(
        document_count=("document_id", "nunique")
    )
    .reset_index()
)

# Merge
integrated = daily.merge(
    text_counts,
    on="date",
    how="left",
    validate="one_to_one",
    indicator=True
)

# Record merge quality
print(integrated["_merge"].value_counts())

integrated["document_count"] = (
    integrated["document_count"].fillna(0)
)

integrated.drop(
    columns=["_merge"],
    inplace=True
)

# ---- notebook cell 23 ----
# Remove rows with missing essential modelling variables

essential_cols = [
    "date",
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "pressure",
    "cloud_cover"
]

clean = integrated.dropna(
    subset=essential_cols
).copy()

# Check final dataset
print("Final shape:", clean.shape)
print(clean.isnull().sum())

# Save clean dataset
clean.to_csv(
    DATA_DIR / CLEAN_FILE,
    index=False
)

print("Clean dataset saved successfully.")

# ---- notebook cell 25 ----
# Import cleaned dataset

df = pd.read_csv(
    DATA_DIR / CLEAN_FILE
)

df["date"] = pd.to_datetime(df["date"])

print("Dataset dimensions:", df.shape)

print("\nFirst five records:")
display(df.head())

print("\nDataset information:")
df.info()

print("\nDescriptive statistics:")
display(df.describe().T)

# ---- notebook cell 27 ----
continuous_vars = [
    "temperature",
    "humidity",
    "precipitation",
    "wind_speed",
    "pressure",
    "cloud_cover"
]

for col in continuous_vars:

    plt.figure(figsize=(8, 4))

    sns.histplot(
        df[col].dropna(),
        kde=True,
        bins=30
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.tight_layout()
    plt.show()

# ---- notebook cell 29 ----
distribution_stats = df[
    continuous_vars
].agg([
    "mean",
    "median",
    "std",
    "min",
    "max",
    "skew",
    "kurt"
]).T

display(distribution_stats)

# ---- notebook cell 31 ----
Q1 = df["precipitation"].quantile(0.25)

Q3 = df["precipitation"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

df["rainfall_anomaly"] = (
    (df["precipitation"] < lower_bound) |
    (df["precipitation"] > upper_bound)
)

print(
    "Potential rainfall anomalies:",
    df["rainfall_anomaly"].sum()
)

display(
    df.loc[
        df["rainfall_anomaly"],
        ["date", "precipitation", "temperature"]
    ].head(20)
)

# ---- notebook cell 33 ----
from scipy import stats

# Remove missing observations
test_data = df[
    ["temperature", "precipitation"]
].dropna()

# Pearson correlation
pearson_r, pearson_p = stats.pearsonr(
    test_data["temperature"],
    test_data["precipitation"]
)

# Spearman correlation
spearman_r, spearman_p = stats.spearmanr(
    test_data["temperature"],
    test_data["precipitation"]
)

print("Pearson correlation:", pearson_r)
print("Pearson p-value:", pearson_p)

print("Spearman correlation:", spearman_r)
print("Spearman p-value:", spearman_p)

# ---- notebook cell 36 ----
# Stakeholder-oriented descriptive indicators

insights = {
    "Highest rainfall month":
        df.groupby("month")["precipitation"]
        .mean().idxmax(),

    "Lowest rainfall month":
        df.groupby("month")["precipitation"]
        .mean().idxmin(),

    "Average daily rainfall (mm)":
        df["precipitation"].mean(),

    "Zero rainfall days (%)":
        (df["precipitation"].eq(0).mean() * 100),

    "Potential rainfall anomalies":
        int(df["rainfall_anomaly"].sum())
}

for key, value in insights.items():

    print(f"{key}: {value}")
