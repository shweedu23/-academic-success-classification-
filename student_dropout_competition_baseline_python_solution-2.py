# Student Dropout Prediction — Enhanced Baseline with XAI
# ------------------------------------------------------
# This notebook trains multiple models for student dropout prediction and integrates
# Explainable AI (XAI) techniques to understand feature importance and model decisions.
# It also includes basic Exploratory Data Analysis (EDA).
#
# Dependencies:
# pip install pandas numpy scikit-learn xgboost lightgbm shap matplotlib seaborn

# %% [markdown]
# ## 1. Imports and Setup

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

warnings.filterwarnings("ignore", category=FutureWarning)

SEED = 42
N_SPLITS = 5

# %% [markdown]
# ## 2. Helper Classes and Functions

class ModelSpec:
    def __init__(self, name: str, estimator: object):
        self.name = name
        self.estimator = estimator

# Data loading
def load_data():
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")
    sub = pd.read_csv("sample_submission.csv")
    if "Target" not in train.columns:
        raise ValueError("train.csv must contain a 'Target' column")
    return train, test, sub

# Feature/target split
def split_features_target(df):
    return df.drop(columns=["Target"]), df["Target"].astype(str)

# Detect numeric/categorical columns
def detect_column_types(X):
    categorical_cols = [c for c in X.columns if X[c].dtype == "object" or str(X[c].dtype).startswith("category")]
    categorical_cols += [c for c in X.columns if X[c].dtype == "bool"]
    categorical_cols = sorted(list(set(categorical_cols)))
    numeric_cols = [c for c in X.columns if c not in categorical_cols and c != "id"]
    return numeric_cols, categorical_cols

# Preprocessor
def build_preprocessor(num_cols, cat_cols):
    numeric_pipeline = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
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

# Candidate models
def get_model_candidates():
    return [
        ModelSpec("LogReg", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        ModelSpec("RF", RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED)),
        ModelSpec("HGB", HistGradientBoostingClassifier(max_iter=300, random_state=SEED)),
        ModelSpec("XGB", XGBClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            use_label_encoder=False,
            random_state=SEED,
            n_jobs=-1,
        )),
        ModelSpec("LGBM", LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        )),
    ]

# %% [markdown]
# ## 3. Exploratory Data Analysis (EDA)

# EDA function
def run_eda(train):
    print("\n--- EDA: Basic Info ---")
    print(train.info())
    print("\n--- EDA: Missing Values ---")
    print(train.isnull().sum().sort_values(ascending=False).head(10))

    # Target distribution
    plt.figure(figsize=(6,4))
    sns.countplot(x="Target", data=train, palette="viridis")
    plt.title("Target Class Distribution")
    plt.tight_layout()
    plt.savefig("eda_target_distribution.png")
    plt.close()

    # Numeric feature summary
    num_cols = train.select_dtypes(include=["int64", "float64"]).columns
    if len(num_cols) > 0:
        train[num_cols].hist(figsize=(12, 8), bins=20)
        plt.suptitle("Numeric Feature Distributions")
        plt.tight_layout()
        plt.savefig("eda_numeric_distributions.png")
        plt.close()

        # Correlation heatmap
        corr = train[num_cols].corr()
        plt.figure(figsize=(10,8))
        sns.heatmap(corr, cmap="coolwarm", center=0, annot=False)
        plt.title("Correlation Heatmap of Numeric Features")
        plt.tight_layout()
        plt.savefig("eda_correlation_heatmap.png")
        plt.close()

# %% [markdown]
# ## 4. Model Evaluation

def evaluate_models(preprocessor, X, y):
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
        results.append({
            "model": spec.name,
            "f1_macro_mean": np.mean(cv["test_f1_macro"]),
            "accuracy_mean": np.mean(cv["test_accuracy"]),
        })
    res_df = pd.DataFrame(results).sort_values(by="f1_macro_mean", ascending=False).reset_index(drop=True)
    best_name = res_df.loc[0, "model"]
    best_spec = [m for m in get_model_candidates() if m.name == best_name][0]
    return best_spec, res_df

# %% [markdown]
# ## 5. Model Training & Prediction

def fit_and_predict(best_spec, preprocessor, X, y, X_test):
    pipe = Pipeline(steps=[("pre", preprocessor), ("clf", best_spec.estimator)])
    pipe.fit(X, y)
    preds = pipe.predict(X_test)
    return pipe, preds

# %% [markdown]
# ## 6. Explainability

def explain_model(pipe, X, y, model_name, student_ids=None):
    print("\n--- Explainability Report ---")

    # Global: Permutation importance
    perm = permutation_importance(pipe, X, y, scoring="f1_macro", n_repeats=5, random_state=SEED)
    sorted_idx = perm.importances_mean.argsort()[::-1][:15]
    plt.figure(figsize=(8, 5))
    plt.bar(range(len(sorted_idx)), perm.importances_mean[sorted_idx])
    plt.xticks(range(len(sorted_idx)), [X.columns[i] for i in sorted_idx], rotation=90)
    plt.title(f"Top-15 Permutation Importance ({model_name})")
    plt.tight_layout()
    plt.savefig("permutation_importance.png")
    plt.close()

    if model_name in ["RF", "HGB", "XGB", "LGBM"]:
        clf = pipe.named_steps["clf"]
        explainer = shap.TreeExplainer(clf)
        X_transformed = pipe.named_steps["pre"].transform(X)
        shap_values = explainer.shap_values(X_transformed)

        # Global SHAP summary
        shap.summary_plot(shap_values, X_transformed, show=False)
        plt.title(f"SHAP Summary ({model_name})")
        plt.savefig("shap_summary.png")
        plt.close()

        # Local SHAP for provided student IDs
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

# %% [markdown]
# ## 7. Submission Creation

def make_submission(preds, sub_template):
    submission = sub_template.copy()
    submission["Target"] = preds
    return submission

# %% [markdown]
# ## 8. Run Workflow

# Load data
train, test, sub_template = load_data()
X_train, y_train = split_features_target(train)

# Run EDA
run_eda(train)

# Preprocess
num_cols, cat_cols = detect_column_types(X_train)
pre = build_preprocessor(num_cols, cat_cols)

# Evaluate models
best_spec, cv_table = evaluate_models(pre, X_train, y_train)
print("Cross-validation results:")
print(cv_table)
print(f"\nBest model: {best_spec.name}")

# Train and predict
pipe, preds = fit_and_predict(best_spec, pre, X_train, y_train, test)

# Explainability (example IDs)
student_ids = [12345, 67890]
explain_model(pipe, X_train, y_train, best_spec.name, student_ids=student_ids)

# Save predictions
submission = make_submission(preds, sub_template)
submission.to_csv("submission.csv", index=False)
print("Saved submission.csv with predictions.")
