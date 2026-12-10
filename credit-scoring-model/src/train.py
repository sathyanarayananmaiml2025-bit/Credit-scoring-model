"""Train, evaluate and compare Logistic Regression, Decision Tree and Random Forest.

Usage:
    python -m src.train
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src import evaluate as ev
from src.preprocessing import DataError, build_preprocessor, prepare_dataset


def get_models() -> dict:
    """The three required classifiers. class_weight='balanced' handles imbalance."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=30, class_weight="balanced",
            random_state=config.RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=12, min_samples_leaf=5, class_weight="balanced",
            n_jobs=-1, random_state=config.RANDOM_STATE,
        ),
    }


def get_feature_names(pipeline: Pipeline) -> list:
    """Feature names after preprocessing (numeric + one-hot columns)."""
    return list(pipeline.named_steps["prep"].get_feature_names_out())


def get_importance(name: str, pipeline: Pipeline) -> pd.Series:
    """Coefficient magnitude (LR) or impurity importance (trees)."""
    model = pipeline.named_steps["model"]
    names = [n.split("__", 1)[1] for n in get_feature_names(pipeline)]
    if name == "Logistic Regression":
        values = np.abs(model.coef_[0])
    else:
        values = model.feature_importances_
    return pd.Series(values, index=names)


def train_and_evaluate() -> pd.DataFrame:
    """Full training run. Saves models, metrics.json and all figures."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, full = prepare_dataset()
    print(f"Train: {X_train.shape}  Test: {X_test.shape}  Default rate: {y_train.mean():.1%}")

    results, roc_data, confusion, importance = {}, {}, {}, {}
    for name, estimator in get_models().items():
        start = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= config.DECISION_THRESHOLD).astype(int)

        results[name] = ev.compute_metrics(y_test, pred, proba)
        roc_data[name] = ev.roc_points(y_test, proba)
        confusion[name] = ev.confusion_as_list(y_test, pred)
        importance[name] = get_importance(name, pipe)

        joblib.dump(pipe, config.MODEL_FILES[name])
        print(f"  trained {name:<20} AUC={results[name]['ROC-AUC']:.4f}  ({time.time() - start:.1f}s)")

    metrics_df = pd.DataFrame(results).T
    metrics_df.index.name = "Model"
    best_name = metrics_df["ROC-AUC"].idxmax()
    joblib.dump(joblib.load(config.MODEL_FILES[best_name]), config.BEST_MODEL_PATH)

    payload = {
        "best_model": best_name,
        "metrics": results,
        "roc": roc_data,
        "confusion": confusion,
        "importance": {k: v.sort_values(ascending=False).head(15).to_dict() for k, v in importance.items()},
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "default_rate": float(full[config.TARGET].mean()),
    }
    with open(config.METRICS_PATH, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    # ---- figures -----------------------------------------------------
    ev.save_figure(ev.plot_metric_comparison(metrics_df), "model_comparison.png")
    ev.save_figure(ev.plot_roc_curves(roc_data), "roc_curves.png")
    for name, cm in confusion.items():
        ev.save_figure(ev.plot_confusion_matrix(cm, name), f"confusion_{name.lower().replace(' ', '_')}.png")
        ev.save_figure(
            ev.plot_feature_importance(importance[name], f"Top Features - {name}"),
            f"importance_{name.lower().replace(' ', '_')}.png",
        )
    ev.save_figure(ev.plot_class_distribution(full), "class_distribution.png")
    ev.save_figure(ev.plot_correlation_heatmap(full), "correlation_heatmap.png")

    print("\n=== MODEL COMPARISON ===")
    print(metrics_df.round(4).to_string())
    print(f"\nBest model (by ROC-AUC): {best_name}")
    print(f"Saved models -> {config.MODELS_DIR}\nSaved report -> {config.METRICS_PATH}\nSaved charts -> {config.FIGURES_DIR}")
    return metrics_df


def main() -> int:
    try:
        train_and_evaluate()
        return 0
    except DataError as exc:
        print(f"[DATA ERROR] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # last-resort guard so the CLI never prints a raw traceback
        print(f"[TRAINING ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
