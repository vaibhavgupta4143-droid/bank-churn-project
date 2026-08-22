# =============================================
# Import Libraries
# =============================================

import pandas as pd
import mysql.connector
import joblib
import mlflow
import mlflow.sklearn
import optuna

from pathlib import Path
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# =============================================
# Evaluation Function
# =============================================

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "Recall_Churn": recall_score(y_test, y_pred),
        "Precision_Churn": precision_score(y_test, y_pred),
        "F1_Churn": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_prob)
    }

# =============================================
# Connect to MySQL
# =============================================

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root123",
    database="BankChurn",
    port=3306
)

# =============================================
# Load Data
# =============================================

query = """
SELECT
    d.CustomerId,
    d.Gender,
    d.Age,
    d.Salary,
    l.Geography,
    d.Churned,
    a.Tenure,
    a.Balance,
    a.NumProducts,
    a.HasCreditCard,
    a.IsActive
FROM demographic d
JOIN account a
    ON d.CustomerId = a.CustomerId
JOIN location l
    ON d.LocationId = l.LocationId;
"""

cursor = conn.cursor(dictionary=True)
cursor.execute(query)
df = pd.DataFrame(cursor.fetchall())
cursor.close()
conn.close()

print("Dataset Shape:", df.shape)

# =============================================
# Preprocessing
# =============================================

df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
df["Geography"] = LabelEncoder().fit_transform(df["Geography"])

df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
df["Balance"] = pd.to_numeric(df["Balance"], errors="coerce")

int_cols = [
    "Age",
    "Tenure",
    "NumProducts",
    "HasCreditCard",
    "IsActive",
    "Churned"
]

for col in int_cols:
    df[col] = df[col].astype(int)

X = df.drop(["CustomerId", "Churned"], axis=1)
y = df["Churned"]

# =============================================
# Train-Test Split
# =============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=200,
    stratify=y
)

# =============================================
# MLflow Configuration
# =============================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

TRACKING_DIR = BASE_DIR / "mlflow_tracking"
TRACKING_DIR.mkdir(parents=True, exist_ok=True)

db_path = TRACKING_DIR / "mlflow.db"

mlflow.set_tracking_uri(f"sqlite:///{db_path.as_posix()}")
mlflow.set_experiment("Bank Churn Prediction")

# =============================================
# Optuna Objective Function
# =============================================

def objective(trial):

    params = {
        "C": trial.suggest_float("C", 0.001, 100, log=True),
        "penalty": trial.suggest_categorical("penalty", ["l2"]),
        "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"])
    }

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            **params,
            random_state=200,
            max_iter=1000
        ))
    ])

    score = cross_val_score(
        model,
        X_train,
        y_train,
        scoring="f1",
        cv=5,
        n_jobs=-1
    ).mean()

    return score

# =============================================
# MLflow Run
# =============================================

with mlflow.start_run(run_name="Logistic Regression"):

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=25)

    best_params = study.best_params

    best_model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            **best_params,
            random_state=200,
            max_iter=1000
        ))
    ])

    best_model.fit(X_train, y_train)

    metrics = evaluate_model(
        best_model,
        X_test,
        y_test
    )

    # Log Parameters
    mlflow.log_params(best_params)

    # Log Best CV Score
    mlflow.log_metric(
        "best_cv_score",
        study.best_value
    )

    # Log Test Metrics
    for metric_name, metric_value in metrics.items():
        mlflow.log_metric(
            metric_name,
            metric_value
        )

    # Log Model (using pickle to avoid skops issues)
    mlflow.sklearn.log_model(
        sk_model=best_model,
        artifact_path="model",
        serialization_format="pickle"
    )

    # Save Model
    MODEL_DIR = BASE_DIR / "models"
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_DIR / "logistic_regression.pkl"
    )

# =============================================
# Final Output
# =============================================

print("=" * 60)
print("Training Completed Successfully (Logistic Regression)")
print("=" * 60)

print("\nBest Parameters:")
print(study.best_params)

print("\nBest CV Score:")
print(study.best_value)

print("\nTest Metrics:")
print(metrics)