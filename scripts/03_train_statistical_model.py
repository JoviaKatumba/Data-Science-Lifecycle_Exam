"""Chronological split, baseline, Tweedie GLM with interaction, diagnostics, saving Stat model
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

# ---- notebook cell 40 ----
# Import required libraries
import os
import warnings
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
import statsmodels.formula.api as smf

from scipy import stats

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import (
    TimeSeriesSplit,
    GridSearchCV,
    RandomizedSearchCV
)

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.feature_selection import (
    mutual_info_regression,
    RFECV
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

from statsmodels.stats.outliers_influence import (
    variance_inflation_factor
)

from statsmodels.stats.diagnostic import (
    acorr_ljungbox,
    linear_reset,
    het_breuschpagan
)

from statsmodels.stats.stattools import durbin_watson
from statsmodels.graphics.gofplots import qqplot

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)

# ---- notebook cell 41 ----
# Import cleaned dataset

df = pd.read_csv( "data/B35097_B40339_clean.csv" )

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values("date").reset_index(drop=True)

print("Dataset shape:", df.shape)

display(df.head())

print(df.info())

# ---- notebook cell 42 ----
# Verify the dependent variable
TARGET = "precipitation"

print("Target variable:", TARGET)

print(df[TARGET].describe())

print("Missing target values:",
      df[TARGET].isnull().sum())

print("Zero rainfall observations:",
      (df[TARGET] == 0).sum())

print("Positive rainfall observations:",
      (df[TARGET] > 0).sum())

print("Rainfall skewness:",
      df[TARGET].skew())

print("Rainfall variance:",
      df[TARGET].var())

# ---- notebook cell 46 ----
# Sort chronologically
df = df.sort_values("date").reset_index(drop=True)

# Create calendar variables
df["month"] = df["date"].dt.month
df["day_of_year"] = df["date"].dt.dayofyear

# Circular encoding of annual seasonality
df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)

# Weather variables available on the previous day
weather_predictors = [
    "temperature",
    "humidity",
    "wind_speed",
    "pressure",
    "cloud_cover"
]

for col in weather_predictors:

    df[f"{col}_lag1"] = df[col].shift(1)

# Previous-day rainfall
df["rainfall_lag1"] = df["precipitation"].shift(1)

# Rainfall over the preceding seven days,
# excluding the current target day
df["rainfall_previous_7days"] = (
    df["precipitation"]
    .shift(1)
    .rolling(7)
    .sum()
)

# Encode wind direction as circular features
df["wind_sin"] = np.sin(
    np.deg2rad(df["wind_direction"])
)

df["wind_cos"] = np.cos(
    np.deg2rad(df["wind_direction"])
)

# Shift wind-direction features by one day
df["wind_sin_lag1"] = df["wind_sin"].shift(1)
df["wind_cos_lag1"] = df["wind_cos"].shift(1)

# Remove original contemporaneous wind components
# from the predictor list.
weather_predictors = [
    "temperature",
    "humidity",
    "wind_speed",
    "pressure",
    "cloud_cover"
]

weather_predictors = [col for col in weather_predictors if col not in ["wind_sin", "wind_cos"]]

# ---- notebook cell 47 ----
# Create the final modelling dataset
FEATURES = [
    "temperature_lag1",
    "humidity_lag1",
    "wind_speed_lag1",
    "pressure_lag1",
    "cloud_cover_lag1",
    "rainfall_lag1",
    "rainfall_previous_7days",
    "wind_sin_lag1",
    "wind_cos_lag1",
    "month_sin",
    "month_cos"
]

model_data = df[
    ["date", TARGET] + FEATURES
].copy()

# Remove rows where lagged features are unavailable
model_data = model_data.dropna(
    subset=[TARGET] + FEATURES
)

model_data = model_data.sort_values(
    "date"
).reset_index(drop=True)

print("Modelling dataset:", model_data.shape)

print(model_data.head())

# ---- notebook cell 50 ----
n = len(model_data)

train_end = int(n * 0.70)
val_end = int(n * 0.85)

train = model_data.iloc[:train_end].copy()

validation = model_data.iloc[
    train_end:val_end
].copy()

test = model_data.iloc[
    val_end:
].copy()

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = validation[FEATURES]
y_val = validation[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("Training period:",
      train["date"].min(), train["date"].max())

print("Validation period:",
      validation["date"].min(), validation["date"].max())

print("Test period:",
      test["date"].min(), test["date"].max())

# ---- notebook cell 51 ----
# Validation design
tscv = TimeSeriesSplit(n_splits=5)

for fold, (train_idx, val_idx) in enumerate(
    tscv.split(X_train), start=1
):

    print(
        f"Fold {fold}: "
        f"Training observations={len(train_idx)}, "
        f"Validation observations={len(val_idx)}"
    )

# ---- notebook cell 53 ----
# Check date overlap
assert train["date"].max() < validation["date"].min()

assert validation["date"].max() < test["date"].min()

assert set(train["date"]).isdisjoint(
    set(test["date"])
)

assert set(validation["date"]).isdisjoint(
    set(test["date"])
)

print("Chronological split and date leakage checks passed.")

# ---- notebook cell 55 ----
# Establish a simple baseline model
# Baseline model: training mean

baseline_value = y_train.mean()

baseline_predictions = np.full(
    len(y_test),
    baseline_value
)

print("Baseline rainfall prediction:",
      baseline_value)

# ---- notebook cell 58 ----
# Add intercept
X_train_stat = sm.add_constant(
    X_train,
    has_constant="add"
)

X_test_stat = sm.add_constant(
    X_test,
    has_constant="add"
)

# Tweedie statistical model
tweedie_family = sm.families.Tweedie(
    var_power=1.5,
    link=sm.families.links.Log()
)

stat_model = sm.GLM(
    y_train,
    X_train_stat,
    family=tweedie_family
)

stat_results = stat_model.fit(
    maxiter=200
)

print(stat_results.summary())

# ---- notebook cell 59 ----
# Include a theoretically motivated interaction term
# Create interaction term
X_train_interaction = X_train.copy()

X_test_interaction = X_test.copy()

X_train_interaction["temp_humidity"] = (
    X_train_interaction["temperature_lag1"] *
    X_train_interaction["humidity_lag1"]
)

X_test_interaction["temp_humidity"] = (
    X_test_interaction["temperature_lag1"] *
    X_test_interaction["humidity_lag1"]
)

# Add intercept
X_train_interaction_stat = sm.add_constant(
    X_train_interaction,
    has_constant="add"
)

# Fit interaction model
interaction_model = sm.GLM(
    y_train,
    X_train_interaction_stat,
    family=sm.families.Tweedie(
        var_power=1.5,
        link=sm.families.links.Log()
    )
)

interaction_results = interaction_model.fit()

print(interaction_results.summary())

# ---- notebook cell 60 ----
# Compare the model without and with interaction
print("Without interaction AIC:",
      stat_results.aic)

print("With interaction AIC:",
      interaction_results.aic)

print("Without interaction deviance:",
      stat_results.deviance)

print("With interaction deviance:",
      interaction_results.deviance)

# ---- notebook cell 63 ----
# Calculate Pearson and deviance residuals
# Residuals
fitted_values = stat_results.fittedvalues

pearson_residuals = stat_results.resid_pearson

deviance_residuals = stat_results.resid_deviance

# Pearson residual plot
plt.figure(figsize=(8, 5))

plt.scatter(
    fitted_values,
    pearson_residuals,
    alpha=0.5
)

plt.axhline(0, linestyle="--")

plt.xlabel("Fitted rainfall")
plt.ylabel("Pearson residuals")

plt.title("Tweedie GLM: Pearson Residual Diagnostics")

plt.show()

# ---- notebook cell 65 ----
# Residual distribution
plt.figure(figsize=(8, 5))

sns.histplot(
    pearson_residuals,
    kde=True
)

plt.title("Distribution of Pearson Residuals")

plt.show()

# ---- notebook cell 67 ----
# Goodness-of-fit assessment
print("Null deviance:",
      stat_results.null_deviance)

print("Residual deviance:",
      stat_results.deviance)

print("AIC:",
      stat_results.aic)

print("Pearson chi-square:",
      np.sum(pearson_residuals ** 2))

print("Degrees of freedom:",
      stat_results.df_resid)

print("Pearson dispersion estimate:",
      np.sum(pearson_residuals ** 2) /
      stat_results.df_resid)

# ---- notebook cell 69 ----
# Multicollinearity using VIF
# Variance Inflation Factor measures how strongly a predictor can be explained by the remaining predictors
# VIF on training predictors
X_vif = X_train.copy()

X_vif = sm.add_constant(
    X_vif,
    has_constant="add"
)

vif_table = pd.DataFrame()

vif_table["Variable"] = X_vif.columns

vif_table["VIF"] = [
    variance_inflation_factor(
        X_vif.values, i
    )
    for i in range(X_vif.shape[1])
]

display(vif_table)

# ---- notebook cell 72 ----
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# Prepare test predictors
X_test_stat = X_test.copy()

# Add interaction term
X_test_stat["temp_humidity"] = (
    X_test_stat["temperature_lag1"] *
    X_test_stat["humidity_lag1"]
)

# Add intercept
X_test_stat = sm.add_constant(
    X_test_stat,
    has_constant="add"
)

# Predict rainfall using the fitted Tweedie GLM
stat_predictions = interaction_results.predict(
    X_test_stat
)

# Calculate evaluation metrics
stat_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        stat_predictions
    )
)

stat_mae = mean_absolute_error(
    y_test,
    stat_predictions
)

stat_r2 = r2_score(
    y_test,
    stat_predictions
)

stat_metrics = {
    "RMSE": stat_rmse,
    "MAE": stat_mae,
    "R2": stat_r2
}

print("STATISTICAL MODEL TEST RESULTS")

for metric, value in stat_metrics.items():
    print(f"{metric}: {value:.4f}")

# ---- notebook cell 75 ----
# Create reusable statistical model package

stat_model_package = {

    "model": interaction_results,

    "model_name": "Tweedie Generalised Linear Model",

    "target": "precipitation",

    "features": FEATURES,

    "interaction": {
        "name": "temp_humidity",
        "formula": (
            "temperature_lag1 * humidity_lag1"
        )
    },

    "distribution": "Tweedie",

    "variance_power": 1.5,

    "link_function": "Log",

    "prediction_horizon": "Next day",

    "training_period": {
        "start": str(train["date"].min()),
        "end": str(train["date"].max())
    },

    "random_state": SEED
}

# Save trained model
joblib.dump(
    stat_model_package,
    "data/B35097_B40339_Stat_model.pkl"
)

print("Statistical model successfully saved.")
