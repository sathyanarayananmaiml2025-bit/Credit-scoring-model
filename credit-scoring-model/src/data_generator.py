"""Generate a realistic synthetic credit-risk dataset.

The schema is IDENTICAL to the public Kaggle "Credit Risk Dataset"
(laotse/credit-risk-dataset), so you can drop the real CSV into
``data/credit_risk_dataset.csv`` and the whole project works unchanged.

Usage:
    python -m src.data_generator            # 32,000 rows
    python -m src.data_generator --rows 50000
"""
import argparse

import numpy as np
import pandas as pd

from src import config

GRADE_BASE_RATE = {"A": 7.5, "B": 10.5, "C": 13.0, "D": 15.5, "E": 17.5, "F": 19.0, "G": 21.0}


def generate_dataset(n_rows: int = 32000, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Create a synthetic dataset where default risk depends on realistic drivers."""
    if n_rows < 100:
        raise ValueError("n_rows must be at least 100.")
    rng = np.random.default_rng(seed)

    age = np.clip(rng.gamma(shape=9.0, scale=3.0, size=n_rows) + 18, 20, 70).astype(int)
    income = np.clip(rng.lognormal(mean=11.0, sigma=0.5, size=n_rows), 9000, 400000).round(0)
    emp_length = np.clip(rng.gamma(2.0, 3.0, n_rows), 0, age - 18).round(0)
    home = rng.choice(config.HOME_OWNERSHIP, n_rows, p=[0.50, 0.08, 0.40, 0.02])
    intent = rng.choice(config.LOAN_INTENTS, n_rows)
    cred_hist = np.clip(rng.gamma(2.5, 3.0, n_rows), 2, age - 17).round(0)
    prior_default = rng.choice(["N", "Y"], n_rows, p=[0.82, 0.18])

    loan_pct = np.clip(rng.beta(2.0, 8.0, n_rows) * 0.6 + 0.01, 0.01, 0.65)
    loan_amnt = np.clip(income * loan_pct, 500, 35000).round(-2)
    loan_pct = np.round(loan_amnt / income, 2)

    # Latent riskiness drives the grade, the interest rate and the default flag.
    risk = (
        1.6 * (prior_default == "Y")
        + 3.5 * loan_pct
        - 0.9 * np.log(income / 50000)
        - 0.05 * emp_length
        - 0.02 * cred_hist
        + 0.6 * (home == "RENT")
        - 0.5 * (home == "OWN")
        + 0.4 * (intent == "DEBTCONSOLIDATION")
        + 0.3 * (intent == "MEDICAL")
        + rng.normal(0, 0.6, n_rows)
    )
    grade_idx = np.clip(np.digitize(risk, np.quantile(risk, [0.30, 0.55, 0.75, 0.88, 0.95, 0.985])), 0, 6)
    grade = np.array(config.LOAN_GRADES)[grade_idx]
    int_rate = np.array([GRADE_BASE_RATE[g] for g in grade]) + rng.normal(0, 1.2, n_rows)
    int_rate = np.clip(int_rate, 5.4, 23.0).round(2)

    logit = -2.2 + 1.1 * (risk - risk.mean()) + 0.05 * (int_rate - 11)
    prob_default = 1 / (1 + np.exp(-logit))
    status = (rng.random(n_rows) < prob_default).astype(int)

    df = pd.DataFrame({
        "person_age": age,
        "person_income": income.astype(int),
        "person_home_ownership": home,
        "person_emp_length": emp_length,
        "loan_intent": intent,
        "loan_grade": grade,
        "loan_amnt": loan_amnt.astype(int),
        "loan_int_rate": int_rate,
        "loan_status": status,
        "loan_percent_income": loan_pct,
        "cb_person_default_on_file": prior_default,
        "cb_person_cred_hist_length": cred_hist.astype(int),
    })

    # Inject real-world messiness: missing values and a few impossible outliers.
    miss_emp = rng.random(n_rows) < 0.03
    miss_rate = rng.random(n_rows) < 0.10
    df.loc[miss_emp, "person_emp_length"] = np.nan
    df.loc[miss_rate, "loan_int_rate"] = np.nan
    bad = rng.choice(n_rows, size=5, replace=False)
    df.loc[bad[:3], "person_age"] = [144, 123, 150]
    df.loc[bad[3:], "person_emp_length"] = [123, 110]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic credit-risk dataset.")
    parser.add_argument("--rows", type=int, default=32000, help="Number of rows (default 32000)")
    parser.add_argument("--output", type=str, default=str(config.DATA_PATH), help="Output CSV path")
    args = parser.parse_args()

    df = generate_dataset(args.rows)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Saved {len(df):,} rows to {args.output}")
    print(f"Default rate: {df[config.TARGET].mean():.1%}")


if __name__ == "__main__":
    main()
