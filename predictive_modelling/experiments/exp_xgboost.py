# =============================================
# Import Libraries
# =============================================

import pandas as pd
import mysql.connector
import joblib
import mlflow
import mlflow.xgboost
import optuna
import xgboost as xgb

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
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

# Encode categorical columns
df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
df["Geography"] = LabelEncoder().fit_transform(df["Geography"])

# Convert MySQL DECIMAL columns to float
df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
df["Balance"] = pd.to_numeric(df["Balance"], errors="coerce")

# Convert integer columns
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

# Features and Target
X = df.drop(["CustomerId", "Churned"], axis=1)
y = df["Churned"]

# Train-Test Split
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
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.01,
            0.3,
            log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.6,
            1.0
        )
    }

    model = xgb.XGBClassifier(
        **params,
        random_state=200,
        eval_metric="logloss"
    )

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

with mlflow.start_run(run_name="XGBoost"):

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=25)

    best_params = study.best_params

    best_model = xgb.XGBClassifier(
        **best_params,
        random_state=200,
        eval_metric="logloss"
    )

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

    # Log Model
    mlflow.xgboost.log_model(
        xgb_model=best_model.get_booster(),
        artifact_path="model"
    )

    # Save Model
    MODEL_DIR = BASE_DIR / "models"
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_DIR / "xgboost.pkl"
    )

# =============================================
# Final Output
# =============================================

print("=" * 60)
print("Training Completed Successfully (XGBoost)")
print("=" * 60)

print("\nBest Parameters:")
print(study.best_params)

print("\nBest CV Score:")
print(study.best_value)

print("\nTest Metrics:")
print(metrics)