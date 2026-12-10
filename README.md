# Predictive Analysis of Rainfall Patterns and Extreme Weather to Support Agricultural Risk Management in Uganda

**Course:** DSC8203 Data Science Lifecycle, MSc Data Science (MDS), Uganda Christian University, Advent 2026
**Group / access numbers:** B35097 and B40339
**Stakeholder:** Uganda National Meteorological Authority (UNMA)
**Alignment:** SDG 2 (Zero Hunger), SDG 13 (Climate Action), Uganda National Development Plan IV (2025/26-2029/30)

## 1. What this project does
It predicts next day rainfall in Kampala based on the previous day's weather data, builds a baseline, a Tweedie GLM (statistical) model and a tuned Random Forest (machine learning) model. It then mines a text corpus using TF-IDF + K-means and serves the recommended model in a Streamlit decision support application.

## 2. Repository layout
```
app.py                      Streamlit prototype (run: streamlit run app.py)
requirements.txt            Python dependencies
notebooks/                  Executed notebook with Parts A, B and C
scripts/                    01 collection, 02 preprocessing/EDA, 03 statistical model, 04 ML models, 05 NLP
data/
  B35097_B40339_raw.csv         Hourly weather, 96,432 rows x 12 columns
  B35097_B40339_clean.csv       Daily modelling dataset, 4,018 rows x 17 columns
  B35097_B40339_text.csv        320 text documents (see data note below)
  B35097_B40339_Stat_model.pkl  Tweedie GLM with temperature x humidity interaction
  B35097_B40339_ML_model.pkl    Tuned Random Forest (RandomizedSearchCV)
  B35097_B40339_recommended_model.pkl   Final model used by the app
report/                     PDF project report
slides/                     Presentation (PPTX and PDF, 15 slides)
```

## 3. Setup
```bash
git clone https://github.com/<YOUR-USERNAME>/<REPO-NAME>.git
cd <REPO-NAME>
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; [nltk.download(p) for p in ['stopwords','wordnet','omw-1.4','punkt','punkt_tab']]"
```

## 4. Reproducing the results
Run from the repository root.
1. Open `notebooks/B35097_B40339_WeatherClimateEnvironment_Prediction.ipynb` and run all cells, **or** run the scripts in order: `python scripts/01_collect_weather_and_text.py` (needs internet) then `02` to `05`.
2. Launch the app: `streamlit run app.py` (opens at http://localhost:8501).

**Random seed:** 42 everywhere (NumPy, scikit-learn, K-means, RandomizedSearchCV).
**Validation:** chronological 70% train / 15% validation / 15% test, `TimeSeriesSplit` (5 folds) for tuning. No random shuffling.

## 5. Data sources and collection dates
| Data | Source | Collected | Notes |
|---|---|---|---|
| Hourly weather 2015-01-01 to 2025-12-31 | Open-Meteo Historical Weather API (ERA5 reanalysis), https://open-meteo.com/en/docs/historical-weather-api | **01st December 2026** | Model-derived estimates for Kampala (0.3866 N, 32.5801 E), not UNMA station observations. Attribution: CC BY 4.0. |
| Text corpus (320 documents) | **Synthetic**, template-generated agricultural-advisory sentences about Ugandan rainfall (`is_synthetic = True`) | **03rd December 2026** | Not real news or UNMA publications. See limitations. |

## 6. Main results (hold-out test set, last 15% of days)
| Model | RMSE (mm) | MAE (mm) | R² |
|---|---|---|---|
| Mean baseline | 4.508 | 3.384 | -0.009 |
| Tweedie GLM (with interaction) | 4.205 | 2.892 | 0.122 |
| Optimised Random Forest (recommended) | 4.219 | 2.953 | 0.116 |

The ability to predict daily rainfall from the previous day alone is low and the models offer little improvement over the base level in terms of the RMSE.

## 7. Ethics, privacy and security
The personal data, credentials or API keys are not stored (Open-Meteo needs no key). Also the forecasts and predictions are for decision making purposes only and cannot be used as official UNMA forecasts and warnings.

## 8. Limitations
The limitations are as follows;
1. It considers only one location (Kampala)
2. There is no reanalysis of station data
3. The synthetic text corpus so the NLP topics represent the method and not the evidence of real reports
4. There is a small amount of explained variance.

## 9. Authors
B35097 and B40339, MSc Data Science and Analytics, Uganda Christian University.
