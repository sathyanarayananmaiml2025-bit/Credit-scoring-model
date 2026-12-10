"""Automated tests. Run with:  python -m unittest discover -s tests -v   (or: pytest)"""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src import config
from src.data_generator import generate_dataset
from src.evaluate import compute_metrics
from src.predict import (
    InputValidationError, ModelNotFoundError, credit_score, load_model,
    predict_applicant, risk_band, validate_applicant,
)
from src.preprocessing import DataError, clean_data, engineer_features, load_data

GOOD = dict(
    person_age=42, person_income=95000, person_emp_length=12, loan_amnt=8000,
    loan_int_rate=8.5, cb_person_cred_hist_length=15, person_home_ownership="MORTGAGE",
    loan_intent="HOMEIMPROVEMENT", loan_grade="A", cb_person_default_on_file="N",
)
RISKY = dict(
    GOOD, person_age=24, person_income=22000, person_emp_length=0, loan_amnt=15000,
    loan_int_rate=19.5, cb_person_cred_hist_length=2, person_home_ownership="RENT",
    loan_intent="DEBTCONSOLIDATION", loan_grade="F", cb_person_default_on_file="Y",
)


class TestData(unittest.TestCase):
    def test_generator_schema_and_size(self):
        df = generate_dataset(500)
        self.assertEqual(len(df), 500)
        for col in config.REQUIRED_COLUMNS:
            self.assertIn(col, df.columns)

    def test_generator_rejects_tiny_size(self):
        with self.assertRaises(ValueError):
            generate_dataset(10)

    def test_load_missing_file(self):
        with self.assertRaises(DataError):
            load_data(Path("does_not_exist.csv"))

    def test_load_missing_columns(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.csv"
            pd.DataFrame({"a": [1, 2]}).to_csv(p, index=False)
            with self.assertRaises(DataError):
                load_data(p)

    def test_clean_removes_outliers(self):
        df = generate_dataset(2000)
        cleaned = clean_data(df)
        self.assertTrue((cleaned["person_age"] <= 100).all())
        self.assertTrue((cleaned["person_emp_length"].dropna() <= 60).all())

    def test_engineered_features_exist(self):
        out = engineer_features(clean_data(generate_dataset(500)))
        for col in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES:
            self.assertIn(col, out.columns)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        m = compute_metrics([0, 1, 0, 1], [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
        for value in m.values():
            self.assertAlmostEqual(value, 1.0)


class TestValidation(unittest.TestCase):
    def test_valid_input(self):
        clean = validate_applicant(GOOD)
        self.assertAlmostEqual(clean["loan_percent_income"], 8000 / 95000, places=3)

    def test_invalid_numbers_and_categories(self):
        with self.assertRaises(InputValidationError):
            validate_applicant(dict(GOOD, person_age="abc"))
        with self.assertRaises(InputValidationError):
            validate_applicant(dict(GOOD, loan_grade="Z"))
        with self.assertRaises(InputValidationError):
            validate_applicant(dict(GOOD, person_income=-5))

    def test_missing_field(self):
        data = dict(GOOD)
        del data["loan_amnt"]
        with self.assertRaises(InputValidationError):
            validate_applicant(data)

    def test_unrealistic_employment(self):
        with self.assertRaises(InputValidationError):
            validate_applicant(dict(GOOD, person_age=20, person_emp_length=25))

    def test_bands_and_score(self):
        self.assertEqual(risk_band(0.05), "Low risk")
        self.assertEqual(risk_band(0.9), "High risk")
        self.assertEqual(credit_score(0.0), 850)
        self.assertEqual(credit_score(1.0), 300)


@unittest.skipUnless(all(p.exists() for p in config.MODEL_FILES.values()),
                     "Train models first: python -m src.train")
class TestPrediction(unittest.TestCase):
    def test_all_models_predict(self):
        for name in config.MODEL_FILES:
            r = predict_applicant(GOOD, name)
            self.assertTrue(0.0 <= r["prob_default"] <= 1.0)
            self.assertIn(r["decision"], ("Creditworthy", "Not Creditworthy"))

    def test_risky_applicant_scores_worse(self):
        good = predict_applicant(GOOD, "Random Forest")["prob_default"]
        risky = predict_applicant(RISKY, "Random Forest")["prob_default"]
        self.assertGreater(risky, good)

    def test_unknown_model(self):
        with self.assertRaises(ModelNotFoundError):
            load_model("Neural Network")


if __name__ == "__main__":
    unittest.main()
