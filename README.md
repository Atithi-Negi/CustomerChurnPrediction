# Customer Churn Analysis and Prediction

An end-to-end churn project on 505,206 customers: a Power BI analysis, a comparison of three gradient-boosting models, and an app that predicts whether a customer will churn and shows why.

**Tools:** Power BI (DAX, Power Query), Python, XGBoost, LightGBM, CatBoost, Optuna, SHAP, Streamlit

![Power BI overview](docs/images/dashboard/1_overview.png)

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

**Change from the original:** in December 2026 the files published on Kaggle were combined into this single CSV. All customer records were kept.

## Model comparison

The data is split at random into 80% for training and 20% for the final test (the holdout), with the same churn rate in both. Scores on the holdout:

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
- All models share the same features, folds and number of tuning trials.
- The holdout was not used for tuning, choosing the cut-off or selecting the model.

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

To open the dashboard, run `1_prepare_data.py`, then open `powerbi/ChurnAnalysis.pbip` in Power BI Desktop. If the project is in a different folder, change the `ProjectFolder` parameter under **Transform data > Edit parameters**. Then select **Refresh**. To use the page buttons at the top of the report in Power BI Desktop, hold `Ctrl` and click.

## Project structure

```
app/                 Streamlit prediction app
data/
  raw/               the dataset and its licence
  processed/         cleaned data, created by step 1 (not in git)
docs/images/         dashboard and app screenshots
models/              trained models and their settings
powerbi/             Power BI project (open ChurnAnalysis.pbip)
reports/             metrics, charts and model comparison
scripts/             the three pipeline steps
src/churn/           shared code for data, models, evaluation and prediction
tests/               automated tests
```

## Limitations

- The errors are not spread evenly. Most records follow clear rules and are predicted almost perfectly. About one in eight follows a different pattern, and there the model predicts churn for nearly everyone and is right only about half the time. Nothing in the data identifies these customers in advance, so check the model on current customers before real use.
- In the middle of the range, scores understate the risk: customers scored around 50% churned about 85% of the time. Use the risk levels rather than reading the score as an exact probability.
- The sharp cut-offs, such as churn jumping right after age 50, suggest the data is synthetic.
- The data has no dates, so the project cannot show churn over time or test the model on later customers.
- The explanations show patterns the model learned. They do not prove what causes churn.
- Age and gender affect predictions. Check this for fairness before using the scores to treat customers differently.
