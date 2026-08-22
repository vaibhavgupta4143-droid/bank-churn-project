from pathlib import Path
import pandas as pd
import mysql.connector


# ============================================================
# Project Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

DEMOGRAPHIC_PATH = PROCESSED_DIR / "demographic.csv"
LOCATION_PATH = PROCESSED_DIR / "location.csv"
ACCOUNT_PATH = PROCESSED_DIR / "account.csv"


# ============================================================
# Load CSV Files
# ============================================================

demographic_df = pd.read_csv(DEMOGRAPHIC_PATH)
location_df = pd.read_csv(LOCATION_PATH)
account_df = pd.read_csv(ACCOUNT_PATH)


print("CSV files loaded successfully.")


# ============================================================
# MySQL Connection
# ============================================================

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root123",
    database="BankChurn",
    port=3306
)

cursor = conn.cursor()

print("MySQL connected successfully.")


# ============================================================
# Insert Location Data
# ============================================================

location_query = """
INSERT INTO location (
    LocationId,
    Geography
)
VALUES (%s, %s)
"""

for _, row in location_df.iterrows():

    cursor.execute(
        location_query,
        (
            int(row["LocationId"]),
            row["Geography"]
        )
    )

print("Location data inserted successfully.")


# ============================================================
# Insert Demographic Data
# ============================================================

demographic_query = """
INSERT INTO demographic (
    CustomerId,
    Gender,
    Age,
    Salary,
    LocationId,
    Churned
)
VALUES (%s, %s, %s, %s, %s, %s)
"""

for _, row in demographic_df.iterrows():

    cursor.execute(
        demographic_query,
        (
            int(row["CustomerId"]),
            row["Gender"],
            int(row["Age"]),
            float(row["Salary"]),
            int(row["LocationId"]),
            int(row["Churned"])
        )
    )

print("Demographic data inserted successfully.")


# ============================================================
# Insert Account Data
# ============================================================

account_query = """
INSERT INTO account (
    CustomerId,
    Tenure,
    Balance,
    NumProducts,
    HasCreditCard,
    IsActive
)
VALUES (%s, %s, %s, %s, %s, %s)
"""

for _, row in account_df.iterrows():

    cursor.execute(
        account_query,
        (
            int(row["CustomerId"]),
            int(row["Tenure"]),
            float(row["Balance"]),
            int(row["NumProducts"]),
            int(row["HasCreditCard"]),
            int(row["IsActive"])
        )
    )

print("Account data inserted successfully.")


# ============================================================
# Commit Changes
# ============================================================

conn.commit()

print("All data inserted successfully into BankChurn database.")


# ============================================================
# Close Connection
# ============================================================

cursor.close()
conn.close()

print("MySQL connection closed.")