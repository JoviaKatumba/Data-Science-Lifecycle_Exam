"""ML models, feature selection, RandomizedSearchCV, ablation, final comparison, saving ML and recommended models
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

# ---- notebook cell 77 ----
# Train the models

# Model 1: Linear Regression
linear_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("scaler", StandardScaler()),

    ("model", LinearRegression())
])

# Model 2: Random Forest
rf_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", RandomForestRegressor(
        n_estimators=300,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1
    ))
])

# Model 3: Extra Trees
et_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", ExtraTreesRegressor(
        n_estimators=300,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=SEED,
        n_jobs=-1
    ))
])

# Model 4: Histogram Gradient Boosting
hgb_model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=SEED
    ))
])

models = {
    "Linear Regression": linear_model,
    "Random Forest": rf_model,
    "Extra Trees": et_model,
    "HistGradientBoosting": hgb_model
}

trained_models = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    trained_models[name] = model

    print(name, "successfully trained")

# ---- notebook cell 78 ----
# Evaluate and compare the initial models

def regression_metrics(y_true, y_pred):

    return {
        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "MAE": mean_absolute_error(
            y_true, y_pred
        ),

        "R2": r2_score(
            y_true, y_pred
        )
    }

initial_results = []

for name, model in trained_models.items():

    predictions = model.predict(X_val)

    scores = regression_metrics(
        y_val,
        predictions
    )

    initial_results.append({
        "Model": name,
        **scores
    })

initial_comparison = pd.DataFrame(
    initial_results
).sort_values("RMSE")

display(initial_comparison)

# ---- notebook cell 79 ----
# Visualize model performance comparison
plt.figure(figsize=(10, 5))

sns.barplot(
    data=initial_comparison,
    x="Model",
    y="RMSE"
)

plt.title(
    "Initial Machine Learning Model Comparison"
)

plt.ylabel("Validation RMSE")

plt.xticks(rotation=25)

plt.show()

# ---- notebook cell 80 ----
# Filter-based method

# Calculate Mutual Information
mi_scores = mutual_info_regression(
    X_train,
    y_train,
    random_state=42
)

# Rank features
mi_results = pd.DataFrame({
    "Feature": X_train.columns,
    "MI_Score": mi_scores
})

mi_results = mi_results.sort_values(
    "MI_Score",
    ascending=False
)

display(mi_results)

# ---- notebook cell 81 ----
# elect the top seven features as an initial filter-based experiment
top_mi_features = (
    mi_results
    .head(7)["Feature"]
    .tolist()
)

print("Selected features:")
print(top_mi_features)

# ---- notebook cell 82 ----
# Wrapper-based method: Recursive Feature Elimination with Cross-Validation (RFECV)

# Impute missing values using training data only
imputer = SimpleImputer(strategy="median")

X_train_imputed = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

# Base estimator
rf_estimator = RandomForestRegressor(
    n_estimators=150,
    random_state=42,
    n_jobs=-1
)

# Chronological cross-validation
time_cv = TimeSeriesSplit(n_splits=5)

# RFECV
selector = RFECV(
    estimator=rf_estimator,
    step=1,
    cv=time_cv,
    scoring="neg_root_mean_squared_error",
    min_features_to_select=3,
    n_jobs=-1
)

selector.fit(
    X_train_imputed,
    y_train
)

selected_features = (
    X_train_imputed.columns[
        selector.support_
    ].tolist()
)

print("Optimal number of features:",
      selector.n_features_)

print("Selected features:")
print(selected_features)

# ---- notebook cell 83 ----
# Compare model performance before and after feature selection
# Full feature model
full_rf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ))
])

full_rf.fit(
    X_train,
    y_train
)

full_predictions = full_rf.predict(X_val)

# Reduced feature model
selected_rf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),

    ("model", RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    ))
])

selected_rf.fit(
    X_train[selected_features],
    y_train
)

selected_predictions = selected_rf.predict(
    X_val[selected_features]
)

# Compare
feature_comparison = pd.DataFrame([
    {
        "Feature_Set": "All predictors",
        **regression_metrics(
            y_val, full_predictions
        )
    },
    {
        "Feature_Set": "RFECV selected predictors",
        **regression_metrics(
            y_val, selected_predictions
        )
    }
])

display(feature_comparison)

# ---- notebook cell 84 ----
# Hyperparameter Optimisation

# Define pipeline
rf_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    ),

    (
        "model",
        RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        )
    )
])

# Define search space
param_distributions = {

    "model__n_estimators": [
        100, 200, 300, 500
    ],

    "model__max_depth": [
        5, 10, 15, 20, None
    ],

    "model__min_samples_split": [
        2, 5, 10
    ],

    "model__min_samples_leaf": [
        1, 2, 4, 8
    ],

    "model__max_features": [
        0.5, 0.8, 1.0
    ]
}

# Time-based cross-validation
tscv = TimeSeriesSplit(
    n_splits=5
)

# Randomised search
random_search = RandomizedSearchCV(

    estimator=rf_pipeline,

    param_distributions=param_distributions,

    n_iter=25,

    scoring="neg_root_mean_squared_error",

    cv=tscv,

    random_state=42,

    n_jobs=-1,

    verbose=1,

    refit=True,

    return_train_score=True
)

# Fit using training data only
random_search.fit(
    X_train,
    y_train
)

print("Best Parameters:")
print(random_search.best_params_)

print("Best Cross-validation RMSE:")
print(-random_search.best_score_)

# ---- notebook cell 85 ----
# Report the search space and optimisation results

# Extract search results
search_results = pd.DataFrame(
    random_search.cv_results_
)

# Select relevant columns
search_summary = search_results[
    [
        "params",
        "mean_test_score",
        "std_test_score",
        "mean_train_score",
        "rank_test_score"
    ]
].copy()

# Convert negative RMSE into positive RMSE
search_summary["CV_RMSE"] = (
    -search_summary["mean_test_score"]
)

search_summary["Train_RMSE"] = (
    -search_summary["mean_train_score"]
)

search_summary = search_summary.sort_values(
    "rank_test_score"
)

display(search_summary.head(10))

# ---- notebook cell 86 ----
# Assess performance improvement

# Initial Random Forest
initial_rf = trained_models[
    "Random Forest"
]

initial_rf_predictions = initial_rf.predict(
    X_val
)

# Optimised Random Forest
best_rf = random_search.best_estimator_

optimised_rf_predictions = best_rf.predict(
    X_val
)

# Calculate results
initial_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        initial_rf_predictions
    )
)

optimised_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        optimised_rf_predictions
    )
)

performance_gain = (
    (initial_rmse - optimised_rmse) /
    initial_rmse
) * 100

print("Initial RMSE:", initial_rmse)

print("Optimised RMSE:", optimised_rmse)

print("Percentage improvement:",
      performance_gain)

# ---- notebook cell 88 ----

# Retrieve optimised estimator
best_ml_model = random_search.best_estimator_

# Create complete model package
ml_model_package = {

    "model": best_ml_model,

    "model_name": "Optimised Random Forest Regressor",

    "target": "precipitation",

    "features": FEATURES,

    "prediction_horizon": "Next day",

    "algorithm": "Random Forest",

    "best_parameters": random_search.best_params_,

    "best_cv_rmse": -random_search.best_score_,

    "cv_strategy": "TimeSeriesSplit",

    "cv_folds": 5,

    "random_state": 42,

    "training_period": {
        "start": str(train["date"].min()),
        "end": str(train["date"].max())
    }
}

# Save the model
joblib.dump(
    ml_model_package,
    "data/B35097_B40339_ML_model.pkl"
)

print("Optimised ML model successfully saved.")

# ---- notebook cell 90 ----
# Load the optimised ML model

# Load saved model package
ml_package = joblib.load(
    "data/B35097_B40339_ML_model.pkl"
)

best_ml_model = ml_package["model"]

# Predict validation rainfall
full_predictions = best_ml_model.predict(
    X_val
)

# Calculate full-model performance
full_metrics = regression_metrics(
    y_val,
    full_predictions
)

print("FULL MODEL PERFORMANCE")

print(full_metrics)

# ---- notebook cell 91 ----
# Retrain the model after removing each feature

ablation_results = []

# Baseline full-model validation performance
full_rmse = np.sqrt(
    mean_squared_error(
        y_val,
        full_predictions
    )
)

full_mae = mean_absolute_error(
    y_val,
    full_predictions
)

# Remove one feature at a time
for feature in FEATURES:

    # Retain all other features
    reduced_features = [
        col for col in FEATURES
        if col != feature
    ]

    # Create a fresh model with identical settings
    reduced_model = clone(
        best_ml_model
    )

    # Retrain using reduced predictors
    reduced_model.fit(
        X_train[reduced_features],
        y_train
    )

    # Predict validation observations
    reduced_predictions = reduced_model.predict(
        X_val[reduced_features]
    )

    # Calculate performance
    reduced_rmse = np.sqrt(
        mean_squared_error(
            y_val,
            reduced_predictions
        )
    )

    reduced_mae = mean_absolute_error(
        y_val,
        reduced_predictions
    )

    # Record performance changes
    ablation_results.append({

        "Removed_Feature": feature,

        "RMSE": reduced_rmse,

        "MAE": reduced_mae,

        "RMSE_Change": (
            reduced_rmse - full_rmse
        ),

        "MAE_Change": (
            reduced_mae - full_mae
        )
    })

ablation_df = pd.DataFrame(
    ablation_results
)

ablation_df = ablation_df.sort_values(
    "RMSE_Change",
    ascending=False
)

display(ablation_df)

# ---- notebook cell 94 ----
# Baseline model
# Mean baseline
baseline_value = y_train.mean()

baseline_predictions = np.full(
    len(y_test),
    baseline_value
)

# ---- notebook cell 95 ----
# Statistical model
# Prepare test data
X_test_stat = X_test.copy()

X_test_stat["temp_humidity"] = (
    X_test_stat["temperature_lag1"] *
    X_test_stat["humidity_lag1"]
)

X_test_stat = sm.add_constant(
    X_test_stat,
    has_constant="add"
)

# Statistical predictions
stat_predictions = interaction_results.predict(
    X_test_stat
)

# ---- notebook cell 96 ----
# Machine learning model (Load the optimised model)
ml_package = joblib.load(
    "data/B35097_B40339_ML_model.pkl"
)

best_ml_model = ml_package["model"]

# Generate test predictions
ml_predictions = best_ml_model.predict(
    X_test[ml_package["features"]]
)

# ---- notebook cell 98 ----
# Evaluate baseline
baseline_metrics = regression_metrics(
    y_test,
    baseline_predictions
)

# Evaluate statistical model
stat_metrics = regression_metrics(
    y_test,
    stat_predictions
)

# Evaluate machine learning model
ml_metrics = regression_metrics(
    y_test,
    ml_predictions
)

# Combine results
comparison_results = pd.DataFrame([

    {
        "Model": "Mean Baseline",
        **baseline_metrics
    },

    {
        "Model": "Tweedie GLM",
        **stat_metrics
    },

    {
        "Model": "Optimised Random Forest",
        **ml_metrics
    }

])

display(comparison_results)

# ---- notebook cell 100 ----
baseline_rmse = baseline_metrics["RMSE"]

stat_improvement = (
    (baseline_rmse - stat_metrics["RMSE"])
    / baseline_rmse
) * 100

ml_improvement = (
    (baseline_rmse - ml_metrics["RMSE"])
    / baseline_rmse
) * 100

print(
    "Statistical model improvement:",
    stat_improvement,
    "%"
)

print(
    "Machine learning improvement:",
    ml_improvement,
    "%"
)

# ---- notebook cell 103 ----
# Select the provisional recommended model

selected_model_name = "Optimised Random Forest"

# Load the best ML model
ml_package = joblib.load(
    "data/B35097_B40339_ML_model.pkl"
)

best_ml_model = ml_package["model"]

print("Selected model:", selected_model_name)

# ---- notebook cell 104 ----
# Refit the selected model
# Combine training and validation data
X_development = pd.concat(
    [X_train, X_val]
)

y_development = pd.concat(
    [y_train, y_val]
)

# Create a fresh copy of the optimised model
from sklearn.base import clone

recommended_model = clone(
    best_ml_model
)

# Refit on the complete development dataset
recommended_model.fit(
    X_development,
    y_development
)

# ---- notebook cell 105 ----
# Save the final recommended model
# Create deployment-ready package

recommended_package = {

    "model": recommended_model,

    "model_name": selected_model_name,

    "target": "precipitation",

    "features": FEATURES,

    "prediction_horizon": "Next day",

    "selected_algorithm": "Random Forest",

    "training_period": {
        "start": str(
            train["date"].min()
        ),

        "end": str(
            validation["date"].max()
        )
    },

    "random_state": 42,

    "purpose": (
        "Next-day rainfall prediction "
        "for agricultural risk management"
    )
}

# Save the recommended model
joblib.dump(
    recommended_package,
    "data/B35097_B40339_recommended_model.pkl"
)

print(
    "Recommended model successfully saved."
)

# ---- notebook cell 106 ----
# Evaluate the final recommended model
# Load the final recommended package
final_package = joblib.load(
    "data/B35097_B40339_recommended_model.pkl"
)

# Extract fitted model
final_model = final_package["model"]

# Predict using untouched test data
final_predictions = final_model.predict(
    X_test[final_package["features"]]
)

# Calculate performance
final_recommended_metrics = regression_metrics(
    y_test,
    final_predictions
)

print("FINAL RECOMMENDED MODEL PERFORMANCE")

print(final_recommended_metrics)
