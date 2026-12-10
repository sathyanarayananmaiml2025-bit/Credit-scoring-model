"""Credit Scoring Model - Streamlit web application.

Run with:  streamlit run app.py
"""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src import config
from src import evaluate as ev
from src.data_generator import generate_dataset
from src.predict import (
    InputValidationError, ModelNotFoundError, explain_factors, load_metrics,
    models_available, predict_all_models, predict_applicant,
)
from src.preprocessing import DataError, clean_data, engineer_features, load_data

st.set_page_config(page_title="Credit Scoring Model", page_icon="💳", layout="wide")


# ---------------------------------------------------------------- helpers
def train_models_with_progress() -> None:
    """Generate a dataset if needed, then train all models from inside the app."""
    from src.train import train_and_evaluate

    with st.spinner("Preparing dataset and training models (about 10-30 seconds)..."):
        if not config.DATA_PATH.exists():
            config.DATA_DIR.mkdir(parents=True, exist_ok=True)
            generate_dataset().to_csv(config.DATA_PATH, index=False)
        train_and_evaluate()
    st.cache_data.clear()
    st.success("Training complete! Reloading...")
    st.rerun()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    return load_metrics()


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return engineer_features(clean_data(load_data()))


def show_fig(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def ensure_models_or_stop() -> None:
    """Show a friendly recovery screen if models have not been trained yet."""
    if models_available():
        return
    st.warning("Trained models were not found. Train them now to use the app.")
    st.caption("This uses `data/credit_risk_dataset.csv` if present, otherwise creates a synthetic dataset.")
    if st.button("Train models now", type="primary"):
        try:
            train_models_with_progress()
        except DataError as exc:
            st.error(f"Dataset problem: {exc}")
        except Exception as exc:
            st.error(f"Training failed: {type(exc).__name__}: {exc}")
    st.stop()


# ------------------------------------------------------------------ pages
def page_predict() -> None:
    st.header("Credit Worthiness Prediction")
    st.write("Enter the applicant's financial details to estimate the probability of default.")

    with st.form("applicant_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35, step=1)
            income = st.number_input("Annual income ($)", min_value=1000, max_value=10_000_000, value=60000, step=1000)
            emp = st.number_input("Employment length (years)", min_value=0.0, max_value=60.0, value=5.0, step=1.0)
            hist = st.number_input("Credit history length (years)", min_value=0, max_value=80, value=8, step=1)
        with c2:
            loan = st.number_input("Loan amount ($)", min_value=100, max_value=5_000_000, value=10000, step=500)
            rate = st.number_input("Interest rate (%)", min_value=1.0, max_value=40.0, value=11.0, step=0.1)
            grade = st.selectbox("Loan grade (A = best, G = worst)", config.LOAN_GRADES, index=1)
        with c3:
            home = st.selectbox("Home ownership", config.HOME_OWNERSHIP)
            intent = st.selectbox("Loan purpose", config.LOAN_INTENTS)
            default_flag = st.selectbox("Previous default on file?", config.DEFAULT_ON_FILE,
                                        format_func=lambda x: "Yes" if x == "Y" else "No")
        model_name = st.selectbox("Model used for prediction", list(config.MODEL_FILES), index=2)
        submitted = st.form_submit_button("Predict creditworthiness", type="primary")

    if not submitted:
        st.info("Fill in the form and press **Predict creditworthiness**.")
        return

    applicant = {
        "person_age": age, "person_income": income, "person_emp_length": emp,
        "loan_amnt": loan, "loan_int_rate": rate, "cb_person_cred_hist_length": hist,
        "person_home_ownership": home, "loan_intent": intent, "loan_grade": grade,
        "cb_person_default_on_file": default_flag,
    }
    try:
        result = predict_applicant(applicant, model_name)
        comparison = predict_all_models(applicant)
        notes = explain_factors(applicant)
    except InputValidationError as exc:
        st.error("Please correct the following:")
        for line in str(exc).splitlines():
            st.write(f"- {line}")
        return
    except ModelNotFoundError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"Unexpected error while predicting: {type(exc).__name__}: {exc}")
        return

    st.divider()
    st.subheader("Result")
    if result["creditworthy"]:
        st.success(f"### ✅ {result['decision']}")
    else:
        st.error(f"### ❌ {result['decision']}")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Probability of default", f"{result['prob_default']:.1%}")
    m2.metric("Probability of repayment", f"{result['prob_creditworthy']:.1%}")
    m3.metric("Estimated credit score", result["credit_score"])
    m4.metric("Risk band", result["risk_band"])
    show_fig(ev.plot_probability_gauge(result["prob_default"]))

    left, right = st.columns(2)
    with left:
        st.subheader("Key observations")
        icons = {"good": "🟢", "warn": "🔴", "info": "🔵"}
        for kind, text in notes:
            st.write(f"{icons.get(kind, '•')} {text}")
    with right:
        st.subheader("All models side by side")
        shown = comparison.copy()
        shown["Probability of default"] = shown["Probability of default"].map("{:.1%}".format)
        st.dataframe(shown)
    st.caption("Educational project. Predictions are not real financial advice.")


def page_performance() -> None:
    st.header("Model Performance")
    try:
        report = get_metrics()
    except ModelNotFoundError as exc:
        st.error(str(exc))
        return

    metrics_df = pd.DataFrame(report["metrics"]).T
    metrics_df.index.name = "Model"
    st.success(f"Best model by ROC-AUC: **{report['best_model']}**")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training rows", f"{report['train_rows']:,}")
    c2.metric("Test rows", f"{report['test_rows']:,}")
    c3.metric("Default rate", f"{report['default_rate']:.1%}")

    st.subheader("Metrics table")
    st.dataframe(metrics_df.style.format("{:.4f}").highlight_max(axis=0, color="#b7e4c7"))

    tab1, tab2, tab3, tab4 = st.tabs(["Comparison", "ROC curves", "Confusion matrices", "Feature importance"])
    with tab1:
        show_fig(ev.plot_metric_comparison(metrics_df))
    with tab2:
        show_fig(ev.plot_roc_curves(report["roc"]))
    with tab3:
        cols = st.columns(3)
        for col, (name, cm) in zip(cols, report["confusion"].items()):
            with col:
                show_fig(ev.plot_confusion_matrix(cm, name))
    with tab4:
        choice = st.selectbox("Model", list(report["importance"]), key="imp_model")
        show_fig(ev.plot_feature_importance(pd.Series(report["importance"][choice]), f"Top Features - {choice}"))


def page_insights() -> None:
    st.header("Dataset Insights")
    try:
        df = get_dataset()
    except DataError as exc:
        st.error(str(exc))
        return
    c1, c2, c3 = st.columns(3)
    c1.metric("Applicants", f"{len(df):,}")
    c2.metric("Default rate", f"{df[config.TARGET].mean():.1%}")
    c3.metric("Median income", f"${df['person_income'].median():,.0f}")

    with st.expander("Preview data", expanded=False):
        st.dataframe(df.head(50))
    a, b = st.columns(2)
    with a:
        show_fig(ev.plot_class_distribution(df))
    with b:
        show_fig(ev.plot_default_rate_by(df, st.selectbox(
            "Default rate by", ["loan_grade", "loan_intent", "person_home_ownership",
                                "cb_person_default_on_file", "age_group"])))
    show_fig(ev.plot_correlation_heatmap(df))


def page_about() -> None:
    st.header("About this project")
    st.markdown(
        """
**Credit Scoring Model** - CodeAlpha Machine Learning Internship project.

**Pipeline**
1. Load and validate the credit-risk dataset
2. Clean outliers and duplicates, impute missing values
3. Engineer features (loan-to-income, interest burden, age group, ...)
4. Train Logistic Regression, Decision Tree and Random Forest
5. Evaluate with Accuracy, Precision, Recall, F1-score and ROC-AUC
6. Serve predictions through this Streamlit app

**Target:** `loan_status` (1 = default, 0 = repaid). An applicant is flagged
*Not Creditworthy* when the predicted default probability is 50% or higher.
        """
    )


# ------------------------------------------------------------------- main
def main() -> None:
    st.title("💳 Credit Scoring Model")
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", ["Predict", "Model Performance", "Dataset Insights", "About"])
    if page != "About":
        ensure_models_or_stop()
    {"Predict": page_predict, "Model Performance": page_performance,
     "Dataset Insights": page_insights, "About": page_about}[page]()


main()
