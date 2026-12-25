# OLX Used Car Price Prediction — `scikit-learn` ML Pipeline

An end-to-end `scikit-learn` regression project that predicts used car prices (`Price` in PKR) from Pakistani OLX listings using a leak-free `ColumnTransformer` + `Pipeline`, cross-validated hyperparameter tuning (`GridSearchCV`), single-pass held-out test evaluation, and `joblib` model persistence.

---

## Dataset & Problem Framing

- **Source:** `OLX_Car_Data_CSV.csv` (`24,973` raw listings × `9` columns)
- **Cleaning:** Dropped `2,136` rows where all `8` input feature columns were missing (`how="all"`), leaving **`22,837` rows** (retaining valid partial listings such as unregistered `New` cars missing `Registered City` so the pipeline handles imputation cleanly).
- **Task Type:** Regression
- **Target (`y`):** `Price` (continuous PKR value, `0` missing values)
- **Features (`X`, 8 columns):**
  - **Numeric (2):** `Year`, `KMs Driven`
  - **Categorical (6):** `Brand`, `Condition`, `Fuel`, `Model`, `Registered City`, `Transaction Type`
- **Train / Test Split:** `80%` train (`18,269` rows) / `20%` held-out test (`4,568` rows) split **before** any preprocessing with `random_state=42`.

---

## Pipeline Architecture

All preprocessing is encapsulated inside a single `sklearn.pipeline.Pipeline` alongside a `Ridge` regressor to prevent data leakage during cross-validation and inference:

- **Numeric Branch (`ColumnTransformer` → `"num"`):**
  1. `SimpleImputer` (tuned between `median` and `mean`)
  2. `StandardScaler`
- **Categorical Branch (`ColumnTransformer` → `"cat"`):**
  1. `SimpleImputer(strategy="constant", fill_value="Missing")`
  2. `OneHotEncoder(handle_unknown="ignore")`
- **Estimator (`"model"`):** `Ridge` regression

---

## Hyperparameter Search & Results

Hyperparameter tuning was performed strictly on `X_train, y_train` using `GridSearchCV` with 5-fold cross-validation (`scoring="neg_root_mean_squared_error"`):

- **Search Grid:** `preprocessor__num__imputer__strategy` (`["median", "mean"]`) × `model__alpha` (`[0.1, 1.0, 10.0, 50.0, 100.0]`)
- **Total CV Fits:** `10` combinations × `5` folds = **`50` CV fits** (+ `1` final refit on `X_train`)
- **Best Parameters:** `{'model__alpha': 10.0, 'preprocessor__num__imputer__strategy': 'mean'}`

### Model Progression & Held-Out Test Evaluation

| Stage | Evaluation | RMSE (PKR) | Notes |
|---|---|---|---|
| Baseline (`DummyRegressor(strategy="median")`) | 5-fold CV | `1,623,739.32` | Predicts training median price |
| Default `Ridge` Pipeline (`alpha=1.0`, `median`) | 5-fold CV | `1,415,043.53` | Beats baseline by `~208,696 PKR` |
| Tuned `Ridge` Pipeline (`alpha=10.0`, `mean`) | 5-fold CV | `1,396,705.73` | Best `GridSearchCV` pipeline |
| **Final `best_estimator_` (`X_test`, used once)** | **Held-out Test** | **`839,573.21`** | **MAE: `290,111.83 PKR` · Median Abs Residual: `135,287.72 PKR` · $R^2$: `0.4966`** |

### Interpreting Test Metrics & CV-vs-Test Gap
- **Half of all test predictions** are within **`135,287.72 PKR`** of the true price (median absolute residual), and **MAE is `290,111.83 PKR`**.
- **RMSE (`839,573.21 PKR`)** is ~3× higher than MAE because RMSE squares large errors on expensive/extreme outlier listings.
- **CV-vs-Test Gap (`-557,132.52 PKR`):** Test RMSE is lower than CV RMSE, indicating **no overfitting**. Extreme multi-crore outlier listings in the raw OLX data landed disproportionately in `X_train` (inflating squared CV error), and the final `best_estimator_` refit on 100% of `X_train` rather than 80% per CV fold.

---

## Saved Model & Live Inference

The complete trained pipeline (preprocessing + tuned `Ridge`) is saved to `car_price_pipeline.joblib` and verified by reloading with `joblib.load` and predicting on a single unseen car row:

- **Sample Input:** `2016`, `Used`, `Petrol`, `Toyota`, `Corolla GLI`, `Lahore`, `Cash`, `65,000` KMs
- **Predicted Price:** `1,697,016.71 PKR`

---

## Web App & Vercel Deployment

Because `scikit-learn` + `pandas` + `scipy` can exceed Vercel's 250 MB serverless Python bundle limit, `export_model.py` exports the exact trained `ColumnTransformer` + `Ridge` parameters (`386` coefficients, intercept, scaler means/scales, imputer means, and category lists) from `car_price_pipeline.joblib` into a lightweight `model_data.json`.

- **`index.html`** loads `model_data.json` and runs the **exact same math** directly in the browser (verified with `< 1e-6 PKR` max difference across 200+ rows including missing values and unseen categories).
- Includes interactive brand→model filtering, 1-click viva demo presets, live PKR feature-impact breakdown, pipeline architecture visual, and rubric metrics dashboard.
- Ready for zero-backend static deployment on Vercel (`Framework Preset: Other`).

To re-export after retraining the model:
```bash
python export_model.py
```

---

## Project Structure

```text
project 2/
├── OLX_Car_Data_CSV.csv        # Raw OLX Pakistan car dataset
├── projectlinearreg.ipynb      # End-to-end training, tuning, evaluation & joblib export notebook
├── car_price_pipeline.joblib   # Saved scikit-learn Pipeline (ColumnTransformer + tuned Ridge)
├── export_model.py             # Exports exact joblib pipeline weights to JSON & verifies parity
├── model_data.json             # Lightweight exported Ridge weights & rubric metrics (~35 KB)
├── index.html                  # Interactive Car Price Predictor web app (Vercel static app)
├── requirements.txt            # Pinned Python dependencies for reproducibility
└── README.md                   # Project documentation
```

## How to Run Locally

1. Install exact dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open `projectlinearreg.ipynb` in Jupyter / VS Code and run all cells from top to bottom.
