# Tea Sale Price Prediction | OLAX

This project helps a seller estimate what a tea sale might earn. Enter the expected sale date, estate, tea grade and quantity in kilograms. The application returns an estimated price in Sri Lankan rupees (LKR) per kilogram, the estimated proceeds, and the name and version of the model that produced the estimate.

**Estimated proceeds = predicted price per kg × expected kilograms**

For example, if the estimate is LKR 1,200 per kg, a 100 kg sale would bring in approximately LKR 120,000. With the current configuration, changing the expected quantity changes the proceeds while the predicted price per kg stays the same.

Actual auction prices can vary. Use the estimate as a guide, especially when the application flags a rare or high-value grade for review.

## Getting started

The examples below use **Python 3.11 and Windows PowerShell**. Open a terminal in the project folder containing `app.py`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`.

Choose the starting point that matches the files you have.

| What you have | What to do |
|---|---|
| An approved trained model | Place it at `outputs_v8/models/model.joblib` and go to [Run the application](#run-the-application). |
| The authorised OLAX workbook | Follow [Train the models](#train-the-models) to create the model and reports. |
| Source code only | Review the code and run the available tests. Predictions require a compatible model. |

The workbook and trained models are supplied separately to authorised users. Only load trusted Joblib files from the project, using the matching feature code and package versions.

## Train the models

Place the workbook at `data/raw/sale_data.xlsx`. This path matches the analysis notebook. The training script also accepts an explicit path, which helps if you have several copies of the workbook.

The training pipeline reads five fields from the export.

| Field | How it is used |
|---|---|
| Sale Date | Orders sales and provides calendar features |
| Estate | Identifies the estate and its sales history |
| Tea Grade | Identifies the grade and its historical price patterns |
| Sold Kilos | Provides historical quantities and weights for earlier sales |
| Average Price | The target price per kg |

The notebook uses **Sold Proceeds** to check the recorded average price. The training loader excludes it because dividing proceeds by sold kilos reveals the answer. Sale Year/Month can be derived from Sale Date.

The training script checks for missing required values, non-positive prices or quantities, and multiple records for the same estate, grade and sale day. If it stops on repeated records, check whether they are separate lots or duplicate entries before combining them.

### Optional quick check

```powershell
python train.py --data data/raw/sale_data.xlsx --quick --no-shap
```

This runs a smaller search and skips the SHAP chart. It writes to `outputs_v8/quick/`, leaving the model used by Flask unchanged.

### Full training run

```powershell
python train.py --data data/raw/sale_data.xlsx --trials 5
```

Five trials per model is the default. Optuna saves completed trials in a local SQLite cache. Running the same command again can reuse them. Changes to the training data, training code, feature code or trial count can start a new search.

The full run writes to `outputs_v8/` and can replace an earlier model and its reports. To keep an experiment separate, add `--out outputs_experiment`. Flask continues to read its default model path until you replace the deployed bundle and restart the server.

## Run the application

```powershell
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

1. Choose a date after the last sale in the model's history.
2. Select an estate. The grade list updates to show combinations with recorded sales.
3. Choose a grade, enter the expected weight and click **Estimate price**.
4. Review the estimated price, total proceeds and any warnings.

The prediction service accepts dates from 1 to 730 days after the last recorded sale and quantities above zero up to 100,000 kg. It warns when the forecast is more than 30 days beyond the available history or when the selected combination has fewer than 10 previous sale dates. These limits do not guarantee accuracy.

To check which model is running, open [the health endpoint](http://127.0.0.1:5000/api/health). Its model label should agree with the selected model in the reports from the same training run.

## How the forecast works

The model uses the date, estate, grade and information available from earlier sales. The current configuration sets `USE_KILOS = False` because the final quantity sold may be unknown before an auction. The web application uses the expected quantity to calculate proceeds.

The features include calendar and seasonal indicators, previous prices, rolling averages over 3, 5 and 10 sale dates, recent price changes, volatility and the time since the last sale. Grade and estate histories provide context for combinations with few earlier sales.

Historical features are shifted by sale date so that a record cannot use its own price or another price from the same day. For a future prediction, the application uses the history saved with the model. Entering a later date does not add new market observations.

### Training and evaluation

The project compares Ridge, Random Forest, Extra Trees, Gradient Boosting, XGBoost, LightGBM and a Keras neural network. It also evaluates an equal-weight ensemble of the three highest-ranked eligible non-neural regressors and a last-price baseline.

| Period | Purpose |
|---|---|
| Before 1 September 2025 | Training and hyperparameter tuning |
| 1 September 2025 through 28 February 2026 | Validation and model selection |
| From 1 March 2026 through the last available sale | Test evaluation |

Optuna evaluates each configuration on three expanding time windows within the training period. All records from one sale date stay together. Each fold fits its own preprocessing, including category encoding, median imputation and scaling. The model learns from log-transformed prices and returns predictions in LKR per kg.

The pipeline also tunes how much to blend each model's prediction with the historical baseline. It can use different weights for ordinary and premium grades. Premium grades are identified from the top 10% of grade-level median prices in the relevant training history.

The validation score gives 70% weight to overall error, 7% each to estate and grade performance, 6% to monthly performance and 10% to high-value grades. The overall component combines MAE, RMSE and MAPE relative to the baseline. Lower scores are better. A score of 1 represents the baseline.

After selection, the models are refitted on training and validation data for test evaluation. Both evaluation periods use a frozen history at their respective cutoffs. After scoring, the selected model is refitted on all available completed sales for future forecasts.

### Reading the results

The comparison report includes MAE and RMSE in LKR per kg, MAPE as a percentage, and R². RMSE gives more weight to large errors. Review the high-value grade results alongside the overall metrics to understand where the largest errors occur.

The validation winner can perform worse than the last-price baseline in a later period. The test period was reviewed during development, so a fresh period of sales is needed for an independent assessment before relying on the model for operational decisions.

## Generated files

The default output folder is `outputs_v8/`. Keep the model and reports from the same run together.

| File or folder | Contents |
|---|---|
| `models/model.joblib` | Selected prediction rule, fitted preprocessing where applicable, historical snapshot and model metadata |
| `models/ensemble.joblib` | Separate ensemble when another model wins |
| `models/best_ml.joblib` | Leading ML pipeline when saved separately |
| `reports/model_comparison.csv` | Training, validation and test metrics with record counts |
| `reports/ranking.csv` | Validation scores and their components |
| `reports/tuning_*.csv` | Completed tuning trials for each model |
| `reports/hyperparameters.json` | Search spaces, selected settings and blending weights |
| `reports/segments.csv` | Errors and bias by estate, grade, month and price band |
| `reports/selection.json` and `reports/recommendation.txt` | Selected model, ensemble members and recommendation |
| `reports/feature_importance.csv` and `reports/shap.png` | Permutation importance and an approximate SHAP chart when enabled |
| `cache/` | Local tuning progress |

## API

Start Flask before calling these endpoints.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | Check the model label and history cutoff |
| GET | `/api/options` | Get available estates, grades, model version and earliest forecast date |
| POST | `/api/predict` | Request a price and proceeds estimate |

The options endpoint lists estates and grades separately. Pick a valid pair from the web page. To try the API in a second PowerShell terminal, run the following and enter that pair when prompted.

```powershell
$base = "http://127.0.0.1:5000"
$options = Invoke-RestMethod "$base/api/options"
$estate = Read-Host "Estate shown on the page"
$grade = Read-Host "Grade available for this estate"

$body = @{
    date = $options.min_date
    estate = $estate
    grade = $grade
    kilos = 100
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "$base/api/predict" -ContentType "application/json; charset=utf-8" -Body $body
```

Dates use `YYYY-MM-DD`. A successful response includes `predicted_price_per_kg`, `estimated_proceeds`, `model`, `warnings`, `expert_review` and `disclaimer`. Invalid requests return HTTP 400 with an `error` message. The service rejects estate and grade combinations with no recorded sales together.

## Analysis and testing

Run the tests from the project folder.

```powershell
python -m pytest tests -q
```

Open `notebooks/dataAnalysis.ipynb` in VS Code, select the project environment, restart the kernel and run all cells. If the workbook cannot be found, check that the notebook runs from the `notebooks` folder and that the workbook is at `../data/raw/sale_data.xlsx`. It covers data quality, unusual sales, time trends, historical features and correlations. The feature list used for training is defined in `features.py`.

For a manual check, submit the same inputs through the page and the API. Confirm the price and proceeds agree, then try a zero quantity and a date on or before the history cutoff. Both invalid requests should be rejected.

## Deployment

Use the built-in Flask server for local demonstrations. For an internal Windows deployment, install Waitress if it is missing and run it from the project folder with the environment active.

```powershell
python -m pip install waitress
waitress-serve --listen=127.0.0.1:8000 app:app
```

This binds to the local machine. Before allowing network access, use an approved reverse proxy with HTTPS and authentication. The Flask routes do not implement user authentication.

Keep the matching code, dependencies and model bundle together. When new sales are finalised, evaluate the model against the last-price baseline, review errors for premium grades and refresh the model when appropriate. Restart the server after replacing the bundle and verify the model label and cutoff through `/api/health`.

## Project structure

| Path | Purpose |
|---|---|
| `features.py` | Data loading, chronological splits, historical features and forecasting helpers |
| `train.py` | Model tuning, evaluation, selection and saving |
| `predictor.py` | Model loading, input validation and prediction warnings |
| `app.py` | Flask routes for the prediction page and JSON API |
| `templates/index.html` | Prediction form and results |
| `notebooks/dataAnalysis.ipynb` | Exploratory analysis and feature engineering |
| `tests/test_features.py` | Feature tests |
| `requirements.txt` | Python dependencies |

## Confidentiality

The OLAX export contains customer information. Keep the workbook, trained models, caches, generated reports and notebook outputs out of Git. The saved model includes historical information, and the API exposes estate and grade names. Share these materials only through channels approved by the company.

Before committing a notebook, clear its outputs and check the code and Markdown for customer names, prices and transaction details.

## Author

Y.K.M. Malmi Madhubhashini
