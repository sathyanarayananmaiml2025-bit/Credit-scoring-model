"""Central configuration: paths, column names and model settings."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DATA_PATH = DATA_DIR / "credit_risk_dataset.csv"
METRICS_PATH = REPORTS_DIR / "metrics.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_FILES = {
    "Logistic Regression": MODELS_DIR / "logistic_regression.joblib",
    "Decision Tree": MODELS_DIR / "decision_tree.joblib",
    "Random Forest": MODELS_DIR / "random_forest.joblib",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Target: 1 = defaulted (NOT creditworthy), 0 = repaid (creditworthy)
TARGET = "loan_status"

RAW_NUMERIC = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
RAW_CATEGORICAL = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
REQUIRED_COLUMNS = RAW_NUMERIC + RAW_CATEGORICAL + [TARGET]

ENGINEERED_NUMERIC = [
    "log_income",
    "loan_to_income",
    "interest_burden",
    "emp_to_age_ratio",
    "cred_hist_to_age_ratio",
    "income_per_emp_year",
]
ENGINEERED_CATEGORICAL = ["age_group"]

NUMERIC_FEATURES = RAW_NUMERIC + ENGINEERED_NUMERIC
CATEGORICAL_FEATURES = RAW_CATEGORICAL + ENGINEERED_CATEGORICAL

HOME_OWNERSHIP = ["RENT", "OWN", "MORTGAGE", "OTHER"]
LOAN_INTENTS = [
    "PERSONAL", "EDUCATION", "MEDICAL", "VENTURE",
    "HOMEIMPROVEMENT", "DEBTCONSOLIDATION",
]
LOAN_GRADES = ["A", "B", "C", "D", "E", "F", "G"]
DEFAULT_ON_FILE = ["N", "Y"]

# Probability of default at or above this threshold => "Not creditworthy"
DECISION_THRESHOLD = 0.50
