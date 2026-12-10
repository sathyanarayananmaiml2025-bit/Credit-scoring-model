"""Load trained models, validate applicant input and make predictions."""
import json
from typing import Dict, List, Tuple

import joblib
import pandas as pd

from src import config
from src.preprocessing import engineer_features


class ModelNotFoundError(Exception):
    """Raised when trained model files are missing."""


class InputValidationError(ValueError):
    """Raised when applicant details are invalid."""


def models_available() -> bool:
    """True when all model files and the metrics report exist."""
    return all(p.exists() for p in config.MODEL_FILES.values()) and config.METRICS_PATH.exists()


def load_model(name: str):
    """Load one trained pipeline by display name."""
    if name not in config.MODEL_FILES:
        raise ModelNotFoundError(f"Unknown model '{name}'. Choose from {list(config.MODEL_FILES)}.")
    path = config.MODEL_FILES[name]
    if not path.exists():
        raise ModelNotFoundError(
            f"Model file '{path.name}' not found. Run `python -m src.train` first."
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise ModelNotFoundError(f"Model file '{path.name}' is corrupted: {exc}") from exc


def load_metrics() -> dict:
    """Load the saved evaluation report."""
    if not config.METRICS_PATH.exists():
        raise ModelNotFoundError("metrics.json not found. Run `python -m src.train` first.")
    try:
        with open(config.METRICS_PATH, encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError) as exc:
        raise ModelNotFoundError(f"Could not read metrics.json: {exc}") from exc


def validate_applicant(data: Dict) -> Dict:
    """Validate and normalise raw applicant input. Returns a clean dict."""
    errors: List[str] = []
    clean: Dict = {}

    def num(key: str, label: str, lo: float, hi: float, integer: bool = False):
        try:
            value = float(data[key])
        except (KeyError, TypeError, ValueError):
            errors.append(f"{label} must be a number.")
            return
        if value != value:  # NaN
            errors.append(f"{label} must be a number.")
            return
        if not lo <= value <= hi:
            errors.append(f"{label} must be between {lo:g} and {hi:g}.")
            return
        clean[key] = int(value) if integer else value

    num("person_age", "Age", 18, 100, integer=True)
    num("person_income", "Annual income", 1000, 10_000_000)
    num("person_emp_length", "Employment length (years)", 0, 60)
    num("loan_amnt", "Loan amount", 100, 5_000_000)
    num("loan_int_rate", "Interest rate (%)", 1, 40)
    num("cb_person_cred_hist_length", "Credit history length (years)", 0, 80, integer=True)

    choices = {
        "person_home_ownership": ("Home ownership", config.HOME_OWNERSHIP),
        "loan_intent": ("Loan purpose", config.LOAN_INTENTS),
        "loan_grade": ("Loan grade", config.LOAN_GRADES),
        "cb_person_default_on_file": ("Previous default", config.DEFAULT_ON_FILE),
    }
    for key, (label, options) in choices.items():
        if data.get(key) not in options:
            errors.append(f"{label} must be one of {options}.")
        else:
            clean[key] = data[key]

    if not errors:
        if clean["person_emp_length"] > clean["person_age"] - 14:
            errors.append("Employment length is not realistic for the given age.")
        if clean["cb_person_cred_hist_length"] > clean["person_age"] - 14:
            errors.append("Credit history length is not realistic for the given age.")
    if errors:
        raise InputValidationError("\n".join(errors))

    clean["loan_percent_income"] = round(clean["loan_amnt"] / clean["person_income"], 4)
    return clean


def risk_band(prob_default: float) -> str:
    """Human-friendly risk label."""
    if prob_default < 0.15:
        return "Low risk"
    if prob_default < 0.30:
        return "Moderate risk"
    if prob_default < config.DECISION_THRESHOLD:
        return "Elevated risk"
    return "High risk"


def credit_score(prob_default: float) -> int:
    """Map probability of default linearly to a 300-850 FICO-style score."""
    return int(round(850 - prob_default * 550))


def predict_applicant(applicant: Dict, model_name: str = "Random Forest") -> Dict:
    """Predict creditworthiness for one applicant.

    Returns a dict with probability of default, decision, risk band and score.
    """
    clean = validate_applicant(applicant)
    pipeline = load_model(model_name)
    frame = engineer_features(pd.DataFrame([clean]))
    frame = frame[config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES]
    prob_default = float(pipeline.predict_proba(frame)[0, 1])
    creditworthy = prob_default < config.DECISION_THRESHOLD
    return {
        "model": model_name,
        "prob_default": prob_default,
        "prob_creditworthy": 1 - prob_default,
        "creditworthy": bool(creditworthy),
        "decision": "Creditworthy" if creditworthy else "Not Creditworthy",
        "risk_band": risk_band(prob_default),
        "credit_score": credit_score(prob_default),
        "loan_percent_income": clean["loan_percent_income"],
    }


def predict_all_models(applicant: Dict) -> pd.DataFrame:
    """Run the applicant through every model for side-by-side comparison."""
    rows = []
    for name in config.MODEL_FILES:
        r = predict_applicant(applicant, name)
        rows.append({
            "Model": name,
            "Probability of default": r["prob_default"],
            "Decision": r["decision"],
            "Risk band": r["risk_band"],
        })
    return pd.DataFrame(rows).set_index("Model")


def explain_factors(applicant: Dict) -> List[Tuple[str, str]]:
    """Plain-language rule-based observations about the applicant (not model internals)."""
    clean = validate_applicant(applicant)
    notes: List[Tuple[str, str]] = []
    lpi = clean["loan_percent_income"]
    if lpi > 0.35:
        notes.append(("warn", f"Loan is {lpi:.0%} of annual income - a heavy repayment burden."))
    elif lpi <= 0.15:
        notes.append(("good", f"Loan is only {lpi:.0%} of annual income - comfortably affordable."))
    if clean["cb_person_default_on_file"] == "Y":
        notes.append(("warn", "A previous default is on file, a strong negative signal."))
    else:
        notes.append(("good", "No previous default on file."))
    if clean["loan_int_rate"] >= 15:
        notes.append(("warn", f"High interest rate ({clean['loan_int_rate']:.1f}%) suggests lender-assessed risk."))
    if clean["person_emp_length"] >= 5:
        notes.append(("good", f"Stable employment ({clean['person_emp_length']:.0f} years)."))
    elif clean["person_emp_length"] < 1:
        notes.append(("warn", "Very short employment history."))
    if clean["cb_person_cred_hist_length"] >= 8:
        notes.append(("good", f"Long credit history ({clean['cb_person_cred_hist_length']} years)."))
    elif clean["cb_person_cred_hist_length"] <= 2:
        notes.append(("warn", "Short credit history gives lenders little evidence."))
    if clean["person_home_ownership"] == "RENT":
        notes.append(("info", "Renting is statistically associated with slightly higher default rates."))
    return notes
