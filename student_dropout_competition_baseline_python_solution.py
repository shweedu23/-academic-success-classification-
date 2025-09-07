"""
Student Dropout Prediction — Enhanced Baseline with XAI
------------------------------------------------------

This script trains multiple models for student dropout prediction and integrates
Explainable AI (XAI) techniques to understand feature importance and model decisions.

Workflow:
1. Load train, test, and sample_submission data.
2. Preprocess numeric and categorical features.
3. Evaluate multiple models (LogReg, RF, HGB, XGB, LGBM) using StratifiedKFold.
4. Select best model by macro-F1 score.
5. Retrain best model on full training set.
6. Predict for test set and save submission.csv.
7. Explain model predictions with:
   - Global feature importance (tree-based models)
   - Permutation importance (model-agnostic)
   - SHAP values (global + local explanations)
   - Local explanations for specific student IDs via command-line argument

Usage:
    python script.py --student_ids 12345 67890

Dependencies:
    pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib

"""

from __future__ import annotations
import os
import sys
import argparse
import warnings
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

# External gradient boosting
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------
# Global constants
# ---------------------------------------------------------
SEED = 42
N_SPLITS = 5


# ---------------------------------------------------------
# Model wrapper class
# ---------------------------------------------------------
class ModelSpec:
    def __init__(self, name: str, estimator: object):
        self.name = name
        self.estimator = estimator


# ---------------------------------------------------------
# Data loading
# ---------------------------------------------------------
def load_data() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and sample_submission CSV files."""
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    sub = pd.read_csv("sample_submission.csv")
    if "Target" not in train.columns:
        raise ValueError("train.csv must contain a 'Target' column")
    return train, test, sub


# ---------------------------------------------------------
# Feature/target split
# ---------------------------------------------------------
def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into features (X) and target (y)."""
    return df.drop(columns=["Target"]), df["Target"].astype(str)


# ---------------------------------------------------------
# Feature type detection
# ---------------------------------------------------------
def detect_column_types(X: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """Detect numeric and categorical columns."""
    categorical_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    categorical_cols += [c for c in X.columns if X[c].dtype == "bool"]
    categorical_cols = sorted(list(set(categorical_cols)))
    numeric_cols = [c for c in X.columns if c not in categorical_cols and c != "id"]
    return numeric_cols, categorical_cols


# ---------------------------------------------------------
# Preprocessor builder
# ---------------------------------------------------------
def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Build preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------
# Candidate models
# ---------------------------------------------------------
def get_model_candidates() -> List[ModelSpec]:
    """Return list of candidate models."""
    return [
        ModelSpec(
            "LogReg",
            LogisticRegression(max_iter=5000, random_state=SEED),
        ),
        ModelSpec(
            "RF",
            RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED),
        ),
        ModelSpec(
            "HGB",
            HistGradientBoostingClassifier(max_iter=300, random_state=SEED),
        ),
        ModelSpec(
            "XGB",
            XGBClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="mlogloss",
                use_label_encoder=False,
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
        ModelSpec(
            "LGBM",
            LGBMClassifier(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=-1,
                subsample=0.8,
                colsample_bytree=0.8,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=-1,
            ),
        ),
    ]


# ---------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------
def evaluate_models(preprocessor: ColumnTransformer, X: pd.DataFrame, y: pd.Series) -> Tuple[ModelSpec, pd.DataFrame]:
    """Cross-validate candidate models and return best one."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    results = []

    for spec in get_model_candidates():
        pipe = Pipeline(steps=[("pre", preprocessor), ("clf", spec.estimator)])
        cv = cross_validate(
            pipe,
            X,
            y,
            cv=skf,
            scoring={"f1_macro": "f1_macro", "accuracy": "accuracy"},
            n_jobs=-1,
        )
        results.append(
            {
                "model": spec.name,
                "f1_macro_mean": np.mean(cv["test_f1_macro"]),
                "accuracy_mean": np.mean(cv["test_accuracy"]),
            }
        )

    res_df = pd.DataFrame(results).sort_values(by="f1_macro_mean", ascending=False).reset_index(drop=True)
    best_name = res_df.loc[0, "model"]
    best_spec = [m for m in get_model_candidates() if m.name == best_name][0]
    return best_spec, res_df


# ---------------------------------------------------------
# Model training and prediction
# ---------------------------------------------------------
def fit_and_predict(best_spec: ModelSpec, preprocessor: ColumnTransformer, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame):
    """Fit pipeline with best model and predict test set."""
    pipe = Pipeline(steps=[("pre", preprocessor), ("clf", best_spec.estimator)])
    pipe.fit(X, y)
    preds = pipe.predict(X_test)
    return pipe, preds


# ---------------------------------------------------------
# Explainability
# ---------------------------------------------------------
def explain_model(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, model_name: str, student_ids: Optional[List[int]] = None):
    """Explain model globally and locally with permutation importance and SHAP."""
    print("\n--- Explainability Report ---")

    # Global: Permutation importance (model-agnostic)
    print("Computing permutation importance...")
    perm = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=5, random_state=SEED)
    sorted_idx = perm.importances_mean.argsort()[::-1][:15]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(sorted_idx)), perm.importances_mean[sorted_idx])
    plt.xticks(range(len(sorted_idx)), [X.columns[i] for i in sorted_idx], rotation=90)
    plt.title(f"Top-15 Permutation Importance ({model_name})")
    plt.tight_layout()
    plt.savefig("permutation_importance.png")
    plt.close()

    # Global & Local: SHAP values (tree-based models only)
    if model_name in ["RF", "HGB", "XGB", "LGBM"]:
        print("Computing SHAP values...")
        try:
            clf = pipe.named_steps["clf"]
            explainer = shap.TreeExplainer(clf)
            X_transformed = pipe.named_steps["pre"].transform(X)
            shap_values = explainer.shap_values(X_transformed)

            # Global summary plot
            shap.summary_plot(shap_values, X_transformed, show=False)
            plt.title(f"SHAP Summary ({model_name})")
            plt.savefig("shap_summary.png")
            plt.close()

            # Local explanations for chosen student IDs
            if student_ids is not None and "id" in X.columns:
                for sid in student_ids:
                    if sid in X["id"].values:
                        idx = X[X["id"] == sid].index[0]
                        shap.force_plot(
                            explainer.expected_value[0],
                            shap_values[0][idx],
                            matplotlib=True,
                            show=False
                        )
                        plt.title(f"Local SHAP Explanation (Student ID {sid})")
                        plt.savefig(f"shap_local_{sid}.png")
                        plt.close()
                        print(f"Saved shap_local_{sid}.png for student {sid}")
                    else:
                        print(f"[WARN] Student ID {sid} not found in training data.")
            else:
                # Default: first 3 samples
                for i in range(3):
                    shap.force_plot(
                        explainer.expected_value[0],
                        shap_values[0][i],
                        matplotlib=True,
                        show=False
                    )
                    plt.title(f"Local SHAP Explanation (Sample {i})")
                    plt.savefig(f"shap_local_{i}.png")
                    plt.close()

        except Exception as e:
            print("[WARN] SHAP explanation failed:", e)


# ---------------------------------------------------------
# Submission creation
# ---------------------------------------------------------
def make_submission(preds: np.ndarray, sub_template: pd.DataFrame) -> pd.DataFrame:
    """Prepare submission dataframe in required format."""
    submission = sub_template.copy()
    submission["Target"] = preds
    return submission


# ---------------------------------------------------------
# Main entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Student Dropout Prediction with Explainable AI")
    parser.add_argument("--student_ids", type=int, nargs="*", default=None, help="Optional student IDs for local SHAP explanation")
    args = parser.parse_args()

    try:
        # Load data
        train, test, sub_template = load_data()
        X_train, y_train = split_features_target(train)

        # Preprocess
        num_cols, cat_cols = detect_column_types(X_train)
        pre = build_preprocessor(num_cols, cat_cols)

        # Encode target labels as integers
        le = LabelEncoder()
        y_train = le.fit_transform(y_train)

        # Evaluate models
        best_spec, cv_table = evaluate_models(pre, X_train, y_train)
        print("Cross-validation results:")
        print(cv_table)
        print(f"\nBest model: {best_spec.name}")

        # Train best model and predict
        pipe, preds = fit_and_predict(best_spec, pre, X_train, y_train, test)

        # Explainability (student IDs if provided)
        explain_model(pipe, X_train, y_train, best_spec.name, student_ids=args.student_ids)

        # Save predictions
        submission = make_submission(preds, sub_template)
        submission.to_csv("submission.csv", index=False)
        print("Saved submission.csv with predictions.")
        print("Generated permutation_importance.png, shap_summary.png, and shap_local explanations.")

    except Exception as e:
        print("[ERROR]", e)
        sys.exit(1)
