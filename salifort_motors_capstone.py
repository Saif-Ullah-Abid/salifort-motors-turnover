"""
Salifort Motors — Employee Turnover Prediction
Google Advanced Data Analytics Capstone Project

Pipeline:
1. Data loading, cleaning, and duplicate removal
2. Exploratory Data Analysis (saves plots to figures/)
3. Feature engineering & preprocessing
4. Model training & hyperparameter tuning:
   - Logistic Regression (baseline)
   - Decision Tree
   - Random Forest
   - XGBoost
5. Model comparison, confusion matrix, and feature importance
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
DATA_PATH = os.path.join("data", "HR_capstone_dataset.csv")
FIG_DIR = "figures"
RANDOM_STATE = 42

os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="muted")
pd.set_option("display.max_columns", None)


# ---------------------------------------------------------------------------
# 1. Load & Clean Data
# ---------------------------------------------------------------------------
def load_and_clean_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"Raw shape: {df.shape}")
    print(f"Missing values:\n{df.isna().sum()}\n")

    # Standardize column names to snake_case and fix typo in original dataset
    df = df.rename(
        columns={
            "average_montly_hours": "average_monthly_hours",
            "time_spend_company": "tenure",
            "Work_accident": "work_accident",
            "Department": "department",
        }
    )

    duplicates = df.duplicated().sum()
    print(f"Duplicate rows found: {duplicates}")
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    print(f"Cleaned shape: {df.shape}\n")

    # Class balance check
    print("Target ('left') distribution:")
    print(df["left"].value_counts(normalize=True).round(4))
    print()

    return df


# ---------------------------------------------------------------------------
# 2. Exploratory Data Analysis
# ---------------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> None:
    # 2a. Boxplot: Average monthly hours by number of projects & turnover
    plt.figure(figsize=(10, 5))
    sns.boxplot(
        data=df,
        x="average_monthly_hours",
        y="number_project",
        hue="left",
        orient="h",
    )
    plt.title("Monthly Hours vs. Number of Projects (by Turnover)")
    plt.xlabel("Average Monthly Hours")
    plt.ylabel("Number of Projects")
    plt.legend(title="Left (1=Yes, 0=No)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "hours_vs_projects.png"), dpi=150)
    plt.close()

    # 2b. Scatterplot: Satisfaction vs. Average Monthly Hours
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="average_monthly_hours",
        y="satisfaction_level",
        hue="left",
        alpha=0.4,
    )
    plt.axvline(x=166.67, color="red", linestyle="--", label="166.67 hrs/mo (~40h/wk)")
    plt.title("Satisfaction Level vs. Average Monthly Hours")
    plt.xlabel("Average Monthly Hours")
    plt.ylabel("Satisfaction Level")
    plt.legend(title="Left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "satisfaction_vs_hours.png"), dpi=150)
    plt.close()

    # 2c. Turnover rate by department
    dept_turnover = (
        df.groupby("department")["left"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=dept_turnover, x="department", y="left")
    plt.title("Turnover Rate by Department")
    plt.xlabel("Department")
    plt.ylabel("Turnover Rate")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "turnover_by_department.png"), dpi=150)
    plt.close()

    # 2d. Turnover count by salary level
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="salary", hue="left", order=["low", "medium", "high"])
    plt.title("Employee Count by Salary Level & Turnover")
    plt.xlabel("Salary Level")
    plt.ylabel("Count")
    plt.legend(title="Left (1=Yes, 0=No)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "turnover_by_salary.png"), dpi=150)
    plt.close()

    # 2e. Correlation heatmap
    plt.figure(figsize=(10, 7))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Correlation Heatmap (Numeric Features)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    print(f"Saved EDA visualizations to '{FIG_DIR}/'\n")


# ---------------------------------------------------------------------------
# 3. Feature Engineering & Encoding
# ---------------------------------------------------------------------------
def preprocess_data(df: pd.DataFrame):
    df_enc = df.copy()

    # Ordinal encode salary
    salary_map = {"low": 0, "medium": 1, "high": 2}
    df_enc["salary"] = df_enc["salary"].map(salary_map)

    # One-hot encode department
    df_enc = pd.get_dummies(df_enc, columns=["department"], drop_first=False, dtype=int)

    # Binary feature: overworked (> 175 hrs/month)
    df_enc["overworked"] = (df_enc["average_monthly_hours"] > 175).astype(int)

    X = df_enc.drop(columns=["left"])
    y = df_enc["left"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4. Model Training & Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "F1": round(f1_score(y_test, y_pred), 4),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
    }


def train_and_evaluate(X_train, X_test, y_train, y_test):
    results = []
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    # --- 4a. Logistic Regression (scaled features, baseline) ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    log_reg = LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)
    log_reg.fit(X_train_scaled, y_train)
    results.append(evaluate_model("Logistic Regression", log_reg, X_test_scaled, y_test))

    # --- 4b. Decision Tree (GridSearchCV) ---
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt_params = {
        "max_depth": [4, 6, 8, None],
        "min_samples_leaf": [2, 5, 10],
        "min_samples_split": [2, 4, 6],
    }
    dt_cv = GridSearchCV(dt, dt_params, scoring=scoring, cv=4, refit="roc_auc", n_jobs=-1)
    dt_cv.fit(X_train, y_train)
    results.append(evaluate_model("Decision Tree", dt_cv.best_estimator_, X_test, y_test))

    # --- 4c. Random Forest (GridSearchCV) ---
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    rf_params = {
        "max_depth": [5, 10, None],
        "max_features": ["sqrt", "log2"],
        "min_samples_leaf": [1, 2, 4],
        "n_estimators": [200, 300],
    }
    rf_cv = GridSearchCV(rf, rf_params, scoring=scoring, cv=4, refit="roc_auc", n_jobs=-1)
    rf_cv.fit(X_train, y_train)
    best_rf = rf_cv.best_estimator_
    results.append(evaluate_model("Random Forest", best_rf, X_test, y_test))

    # --- 4d. XGBoost (GridSearchCV) ---
    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )
    xgb_params = {
        "max_depth": [4, 6, 8],
        "min_child_weight": [1, 3, 5],
        "learning_rate": [0.1, 0.2],
        "n_estimators": [150, 250],
    }
    xgb_cv = GridSearchCV(xgb, xgb_params, scoring=scoring, cv=4, refit="roc_auc", n_jobs=-1)
    xgb_cv.fit(X_train, y_train)
    best_xgb = xgb_cv.best_estimator_
    results.append(evaluate_model("XGBoost", best_xgb, X_test, y_test))

    # Print comparison table
    results_df = pd.DataFrame(results).sort_values(by="ROC-AUC", ascending=False)
    print("=== Test Set Model Comparison ===")
    print(results_df.to_string(index=False))
    print()

    # Best model diagnostics
    best_name = results_df.iloc[0]["Model"]
    best_model = best_xgb if best_name == "XGBoost" else best_rf
    print(f"=== Detailed Report: {best_name} ===")
    print(classification_report(y_test, best_model.predict(X_test)))

    # Confusion Matrix
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Stayed (0)", "Left (1)"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "confusion_matrix_best.png"), dpi=150)
    plt.close()

    # Feature Importances
    importances = pd.Series(best_model.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=True).tail(10)

    plt.figure(figsize=(8, 6))
    top_features.plot(kind="barh")
    plt.title(f"Top 10 Feature Importances — {best_name}")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "feature_importance.png"), dpi=150)
    plt.close()

    print(f"Saved evaluation plots to '{FIG_DIR}/'")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    dataframe = load_and_clean_data(DATA_PATH)
    run_eda(dataframe)
    X_tr, X_te, y_tr, y_te = preprocess_data(dataframe)
    train_and_evaluate(X_tr, X_te, y_tr, y_te)
