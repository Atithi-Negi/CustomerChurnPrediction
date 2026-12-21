# Customer Churn Analysis and Prediction

An end-to-end churn project on 505,206 customers: a Power BI analysis, a fair comparison of three gradient-boosting models, and a Streamlit app that predicts whether a customer will churn, shows which details drive the prediction and suggests retention actions.

**Tools:** Power BI (DAX, Power Query), Python, pandas, scikit-learn, XGBoost, LightGBM, CatBoost, Optuna, Streamlit, Plotly, Matplotlib, pytest

![Power BI overview](docs/images/dashboard/1_overview.png)

## Contents

1. [Results at a glance](#results-at-a-glance)
2. [Power BI analysis](#power-bi-analysis)
3. [Data](#data)
4. [How the pipeline works](#how-the-pipeline-works)
5. [Model comparison](#model-comparison)
6. [How predictions are explained](#how-predictions-are-explained)
7. [Prediction app](#prediction-app)
8. [Run it](#run-it)
9. [Project layout](#project-layout)
10. [Limitations](#limitations)

## Results at a glance

- **Main churn drivers:** support calls and late payments matter most. Customers with none of five risk flags churn at 6.7%; with at least one, 90%.
- **Model:** XGBoost, chosen by cross-validation from three models. On 101,042 customers it never saw, it reaches 93.6% accuracy and 0.953 ROC AUC.
- **Strength:** it finds 99.96% of churners, missing 25 out of 56,099.
- **Weakness:** false alarms. 14% of customers who stayed are flagged as churners.

The app sorts customers into three risk levels. On those unseen customers:

| Risk level | Meaning | Share of customers | Actually churned |
|---|---|---|---|
| Low | Predicted to stay | 38% | 0.1% |
| Medium | Predicted to churn, score below 90% | 29% | 85% |
| High | Predicted to churn, score of 90% or more | 33% | 94% |

## Power BI analysis

The report has six interactive pages covering all 505,206 customers. The first five were built before any modelling and share the same filters.

| Page | Main finding |
|---|---|
| Overview | 55.5% of customers churned; they account for 48.3% of spend |
| Customer profile | Churn jumps to about 90% after age 50 |
| Engagement | Churn rises from 31% at two support calls to 87% at five |
| Contract and spend | Monthly contracts churn at 90%, against 46% for longer ones; subscription plan barely matters |
| Risk drivers | Customers with none of five risk flags churn at 6.7%; with at least one, 90% |
| Model results | Scores for all three models, with a selector to view each one |

![Risk drivers](docs/images/dashboard/5_risk_drivers.png)

![Model results](docs/images/dashboard/6_model_results.png)

## Data

**Source:** [Customer Churn Dataset](https://www.kaggle.com/datasets/muhammadshahidazeem/customer-churn-dataset) on Kaggle, by Muhammad Shahid Azeem, licensed under [GPL 2](data/raw/LICENSE.txt). The data in this repository is shared under the same licence.

The project uses one dataset, `data/raw/customer_churn_data.csv`: 505,206 customers with an ID, ten customer details and the churn label. There are no missing values, and 55.5% of customers churned.

| Type | Columns |
|---|---|
| Numeric | Age, Tenure, Usage Frequency, Support Calls, Payment Delay, Total Spend, Last Interaction |
| Categorical | Gender, Subscription Type, Contract Length |
| Target | Churn (1 = churned, 0 = stayed) |
| Not used | CustomerID (dropped on load) |

**Change from the original:** in December 2026 the files published on Kaggle were combined into this single CSV. All customer records were kept.

## How the pipeline works

```
data/raw/customer_churn_data.csv
        │
        ▼
1_prepare_data.py ── validate and clean ──► data/processed/customers.csv ──► Power BI
        │
        ▼
2_train.py ── 80/20 split, Optuna tuning, 5-fold cross-validation,
        │      cut-off choice, model selection ──► models/*.joblib, models/metadata.json
        ▼
3_evaluate.py ── score the untouched 20% holdout ──► reports/ (tables, charts, MODEL_COMPARISON.md)
        │
        ▼
app/streamlit_app.py ── loads the selected model to score and explain customers
```

1. **Prepare.** Every column is checked against its allowed range or categories, `CustomerID` is dropped and `Total Spend` is rounded. The same validation (`clean_features`) is used for training, for the app's form and for uploaded files, so all three see identical inputs.
2. **Train.** 20% of customers are set aside as the holdout and never touched here. For each model, Optuna runs 20 trials (TPE sampler, fixed seed) on the same 120,000-row sample and search ranges, maximising validation ROC AUC. The best settings are then scored with 5-fold cross-validation. The churn cut-off is chosen from the out-of-fold scores to balance churners and non-churners, and the winning model is picked by a rule fixed in advance.
3. **Evaluate.** All three saved models are scored once on the holdout to produce the final metrics, charts and report.

## Model comparison

Scores on the holdout:

| Model | Accuracy | Precision | Recall | Specificity | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| **XGBoost (selected)** | 93.61% | 89.72% | 99.96% | 85.70% | 94.56% | 0.953 |
| CatBoost | 93.53% | 89.65% | 99.88% | 85.60% | 94.49% | 0.953 |
| LightGBM | 93.51% | 89.57% | 99.95% | 85.47% | 94.48% | 0.953 |

Recall is the share of churners found. Specificity is the share of non-churners correctly identified.

The three models are practically tied. The selection rule was best cross-validated ROC AUC, with ties decided by F1, then speed. All three tied on ROC AUC, and XGBoost had the best F1.

![Model comparison](reports/figures/metric_comparison.png)

Every metric and chart is in [reports/MODEL_COMPARISON.md](reports/MODEL_COMPARISON.md).

### How the comparison was kept fair

- `CustomerID` is dropped on load and never used.
- `Total Spend` is rounded. Only some records have decimals, and a model could otherwise learn from the number format instead of the amount.
- All models share the same features, folds, tuning sample, search ranges and number of tuning trials.
- The holdout was not used for tuning, choosing the cut-off or selecting the model.

## How predictions are explained

XGBoost, LightGBM and CatBoost can each split a prediction into one contribution per customer detail, and these contributions add up to the model's score. The project uses each library's built-in contribution output directly (`models.contributions`), so no separate explanation library is needed.

- **In the app:** for one customer, each detail gets an impact. A positive impact pushes towards churn and a negative one pushes away from it. The largest positive impacts for details a business can act on (support calls, payment delay, contract, spend, last interaction, usage) become the suggested actions.
- **In the report:** the average size of each detail's contribution over 4,000 holdout customers shows what drives each model overall. Support calls, payment delay and total spend lead for all three.

![Feature contributions](reports/figures/feature_contributions.png)

## Prediction app

Enter a customer's details to get a prediction, the factors behind it and suggested retention actions.

![High-risk customer](docs/images/app/1_high_risk.png)

For medium-risk customers, the app says the prediction is less certain and shows how often similar scores turned out to be right:

![Medium-risk customer](docs/images/app/2_medium_risk.png)

You can also upload a CSV of up to 200,000 customers, see the highest-risk ones first and download all the results:

![Scoring a file](docs/images/app/3_batch.png)

## Run it

Requires Python 3.12. The commands are for Windows PowerShell.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

streamlit run app/streamlit_app.py     # the trained models are included
```

To rebuild everything:

```powershell
python scripts/1_prepare_data.py       # validate and clean the data
python scripts/2_train.py              # tune, cross-validate and select (about 15 minutes)
python scripts/3_evaluate.py           # score the holdout and create the charts
pytest                                 # run the tests
```

The tests need `data/processed/customers.csv`, so run step 1 first.

To open the dashboard, run `1_prepare_data.py`, then open `powerbi/ChurnAnalysis.pbip` in Power BI Desktop. If the project is in a different folder, change the `ProjectFolder` parameter under **Transform data > Edit parameters**. Then select **Refresh**. To use the page buttons at the top of the report in Power BI Desktop, hold `Ctrl` and click.

## Project layout

```
CustomerChurnPrediction/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   │   ├── customer_churn_data.csv
│   │   └── LICENSE.txt
│   └── processed/                  (created by step 1, not in git)
│       └── customers.csv
├── docs/images/
│   ├── app/
│   └── dashboard/
├── models/
│   ├── catboost.joblib
│   ├── lightgbm.joblib
│   ├── xgboost.joblib
│   └── metadata.json
├── powerbi/
│   ├── ChurnAnalysis.pbip
│   ├── ChurnAnalysis.Report/
│   └── ChurnAnalysis.SemanticModel/
├── reports/
│   ├── MODEL_COMPARISON.md
│   ├── cross_validation.csv
│   ├── model_metrics.csv
│   ├── feature_importance.csv
│   └── figures/
├── scripts/
│   ├── 1_prepare_data.py
│   ├── 2_train.py
│   └── 3_evaluate.py
├── src/churn/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── models.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   └── test_system.py
├── .streamlit/config.toml
├── requirements.txt
└── README.md
```

### What each part does

**Shared code: `src/churn/`**

All logic lives here, so the scripts, the app and the tests use the same code.

| File | Role |
|---|---|
| [config.py](src/churn/config.py) | Single source of truth: file paths, column names, allowed value ranges and categories, random seed, holdout size, number of folds and the 90% high-risk line |
| [data.py](src/churn/data.py) | Loads the raw and processed data, validates every column (`clean_features`) and makes the stratified 80/20 holdout split |
| [models.py](src/churn/models.py) | One interface for the three models: building and fitting them, churn probabilities, the shared Optuna search space, and per-feature contributions for explanations |
| [evaluate.py](src/churn/evaluate.py) | Metrics, the cut-off choice (balanced accuracy), risk levels and the model selection rule |
| [predict.py](src/churn/predict.py) | `ChurnPredictor`: loads the selected model and its cut-off, scores customers, explains one customer and maps the main drivers to retention actions |

**Pipeline: `scripts/`**

Run in order; each step reads what the previous one wrote.

| File | Role | Writes |
|---|---|---|
| [1_prepare_data.py](scripts/1_prepare_data.py) | Validates and cleans the raw CSV | `data/processed/customers.csv` |
| [2_train.py](scripts/2_train.py) | Tunes each model with Optuna, cross-validates it, picks its cut-off, retrains it on all training data and selects the winner | `models/*.joblib`, `models/metadata.json`, `reports/cross_validation.csv` |
| [3_evaluate.py](scripts/3_evaluate.py) | Scores all models on the holdout and draws the charts | `reports/model_metrics.csv`, `reports/feature_importance.csv`, `reports/figures/*.png`, `reports/MODEL_COMPARISON.md` |

**App: `app/` and `.streamlit/`**

| File | Role |
|---|---|
| [streamlit_app.py](app/streamlit_app.py) | Two tabs: *Predict one customer* (form, risk level, driver chart, suggested actions) and *Score a file* (CSV upload, summary, downloadable results) |
| [.streamlit/config.toml](.streamlit/config.toml) | App colour theme; turns off usage statistics |

**Data: `data/`**

| Path | Role |
|---|---|
| [raw/customer_churn_data.csv](data/raw/customer_churn_data.csv) | The original dataset (505,206 customers) |
| [raw/LICENSE.txt](data/raw/LICENSE.txt) | The dataset's GPL 2 licence |
| `processed/customers.csv` | Cleaned data used by training and by Power BI; created by step 1 and not stored in git |

**Trained models: `models/`**

| File | Role |
|---|---|
| `catboost.joblib`, `lightgbm.joblib`, `xgboost.joblib` | The three tuned models, each retrained on the full 80% training set |
| [metadata.json](models/metadata.json) | The selected model and why, the feature list, each model's tuned settings, cut-off and churn rate per risk level, the seed and library versions. The app reads this to know which model to load |

**Results: `reports/`**

| File | Role |
|---|---|
| [MODEL_COMPARISON.md](reports/MODEL_COMPARISON.md) | Full write-up: cross-validation, holdout scores and all charts |
| [cross_validation.csv](reports/cross_validation.csv) | Cross-validation scores, cut-offs and timings used to choose the model |
| [model_metrics.csv](reports/model_metrics.csv) | Holdout metrics for each model; also loaded by the Power BI *Model results* page |
| [feature_importance.csv](reports/feature_importance.csv) | Each detail's share of the total contribution, per model and on average |
| `figures/` | ROC and precision-recall curves, confusion matrices, calibration, metric comparison and feature contributions |

**Dashboard: `powerbi/`**

Saved as a Power BI project (PBIP), so every page and measure is plain text that git can track.

| Path | Role |
|---|---|
| [ChurnAnalysis.pbip](powerbi/ChurnAnalysis.pbip) | Open this in Power BI Desktop |
| `ChurnAnalysis.SemanticModel/` | Data model: the *Customers* table (from `customers.csv`), the *Model Results* table (from `model_metrics.csv`), the *Risk Drivers* helper table, DAX measures and the `ProjectFolder` parameter |
| `ChurnAnalysis.Report/` | The six report pages, their visuals and the colour theme |

**Tests and docs**

| Path | Role |
|---|---|
| [tests/test_system.py](tests/test_system.py) | 14 tests (17 cases): no leakage of ID or target, input validation, the 80/20 split, the selection and cut-off rules, risk levels on unseen data, reproducing the reported holdout metrics, explanations and an end-to-end run of the app |
| `docs/images/` | Screenshots of the dashboard and the app used in this README |
| [requirements.txt](requirements.txt) | Exact package versions |

## Limitations

- The errors are not spread evenly. Most records follow clear rules and are predicted almost perfectly. About one in eight follows a different pattern, and there the model predicts churn for nearly everyone and is right only about half the time. Nothing in the data identifies these customers in advance, so check the model on current customers before real use.
- In the middle of the range, scores understate the risk: customers scored around 50% churned about 85% of the time. Use the risk levels rather than reading the score as an exact probability.
- The sharp cut-offs, such as churn jumping right after age 50, suggest the data is synthetic.
- The data has no dates, so the project cannot show churn over time or test the model on later customers.
- The explanations show patterns the model learned. They do not prove what causes churn.
- Age and gender affect predictions. Check this for fairness before using the scores to treat customers differently.
