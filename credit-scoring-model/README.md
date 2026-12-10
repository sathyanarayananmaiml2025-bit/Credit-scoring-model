# 💳 Credit Scoring Model

A complete machine-learning project that predicts whether a loan applicant is **creditworthy**, with a Streamlit web app for interactive predictions and model comparison.

Built for the **CodeAlpha Machine Learning Internship**.

## Features

- Data cleaning (duplicates, impossible values, missing-value imputation)
- Feature engineering (loan-to-income, interest burden, age group, ratios, log income)
- Three models: **Logistic Regression**, **Decision Tree**, **Random Forest**
- Metrics: **Accuracy, Precision, Recall, F1-score, ROC-AUC**
- Charts: metric comparison, ROC curves, confusion matrices, feature importance
- Streamlit app: prediction form, risk gauge, estimated score, side-by-side model results
- Input validation and error handling throughout, plus automated tests

## Project structure

```
credit-scoring-model/
├── app.py                  # Streamlit web interface
├── run_all.py              # One command: generate data + train models
├── requirements.txt
├── README.md
├── .gitignore
├── .streamlit/config.toml  # App theme
├── data/                   # credit_risk_dataset.csv goes here
├── models/                 # Saved models (.joblib) - created by training
├── reports/
│   ├── metrics.json        # Saved evaluation report
│   └── figures/            # PNG charts
├── src/
│   ├── config.py           # Paths, column names, settings
│   ├── data_generator.py   # Synthetic dataset (same schema as the Kaggle one)
│   ├── preprocessing.py    # Load, clean, engineer features, preprocessor
│   ├── train.py            # Train + evaluate + save everything
│   ├── evaluate.py         # Metrics and plotting functions
│   └── predict.py          # Validation and prediction logic
├── tests/test_pipeline.py  # 15 automated tests
└── docs/                   # VS Code, GitHub, screenshots, LinkedIn script
```

## Dataset

The project uses the schema of the Kaggle **Credit Risk Dataset**. Two options:

**Option A - Real dataset (recommended for submission)**
1. Go to https://www.kaggle.com/datasets/laotse/credit-risk-dataset (free Kaggle account needed)
2. Click **Download** and unzip
3. Put `credit_risk_dataset.csv` in the `data/` folder

**Option B - Synthetic dataset (works offline, no account)**
```bash
python -m src.data_generator
```
This creates a realistic dataset with the identical columns, including missing values and outliers. Use it to test quickly, and state clearly in your report if you used synthetic data.

Columns: `person_age, person_income, person_home_ownership, person_emp_length, loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, loan_percent_income, cb_person_default_on_file, cb_person_cred_hist_length`. Target `loan_status`: 1 = default, 0 = repaid.

## Quick start

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Prepare data (if missing) and train all models
python run_all.py

# 4. Launch the app
streamlit run app.py
```

The app opens at http://localhost:8501. If you skip step 3, the app offers a **Train models now** button.

Run the tests:
```bash
python -m unittest discover -s tests -v
```

## Methodology

1. **Cleaning** - drop duplicates, ages outside 18-100, employment length above 60 years, non-positive income or loan amounts.
2. **Imputation** - median for numeric, most-frequent for categorical columns (inside the pipeline, so no test-set leakage).
3. **Feature engineering** - `log_income`, `loan_to_income`, `interest_burden`, `emp_to_age_ratio`, `cred_hist_to_age_ratio`, `income_per_emp_year`, `age_group`.
4. **Encoding / scaling** - StandardScaler for numbers, One-Hot encoding for categories.
5. **Split** - 80/20 stratified train/test split.
6. **Imbalance** - `class_weight="balanced"` on all three models.
7. **Decision rule** - probability of default >= 0.50 means *Not Creditworthy*.
8. **Best model** - chosen by highest ROC-AUC on the test set.

## Example results (synthetic dataset, 32,000 rows)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.766 | 0.379 | 0.671 | 0.485 | 0.807 |
| Decision Tree | 0.783 | 0.397 | 0.633 | 0.488 | 0.799 |
| Random Forest | 0.781 | 0.397 | 0.648 | 0.492 | 0.802 |

These numbers come from synthetic data. **Your numbers will differ on the real Kaggle dataset - always report the values your own run prints.**

Why precision looks low: with a ~16% default rate and balanced class weights, the models deliberately favour catching defaulters (recall) over avoiding false alarms. In lending, missing a defaulter usually costs more than rejecting a good applicant.

## Troubleshooting

| Problem | Fix |
|---|---|
| `streamlit: command not found` | Activate the virtual environment, or run `python -m streamlit run app.py` |
| `Dataset not found` | Do Option A or B in the Dataset section |
| `Model file ... not found` | Run `python run_all.py` or click **Train models now** in the app |
| `ModuleNotFoundError: src` | Run commands from the project root folder |
| Port 8501 busy | `streamlit run app.py --server.port 8502` |

## Disclaimer

Educational project. Not for real lending decisions.

## License

MIT - free to use for learning.
