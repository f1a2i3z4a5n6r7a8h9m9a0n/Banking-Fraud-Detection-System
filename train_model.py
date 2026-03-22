import os
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    log_loss,
    classification_report
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

DATA_PATH = "company_bankruptcy.csv"
MODEL_PATH = "models/bankruptcy_model.pkl"
TARGET_COL = "Bankrupt?"

df = pd.read_csv(DATA_PATH)

# Strip whitespace from column names
df.columns = df.columns.str.strip()

# Keep numeric columns only
df = df.select_dtypes(include=["number"])

if TARGET_COL not in df.columns:
    raise ValueError(f"Target column '{TARGET_COL}' not found in dataset.")

X = df.drop(columns=[TARGET_COL])
y = df[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=3000))
])

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("ROC-AUC:", round(roc_auc_score(y_test, y_proba), 4))
print("Log Loss:", round(log_loss(y_test, y_proba), 4))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

os.makedirs("models", exist_ok=True)

artifact = {
    "model": model,
    "feature_names": list(X.columns),
    "target_name": TARGET_COL,
    "model_version": "1.0.0"
}

with open(MODEL_PATH, "wb") as f:
    pickle.dump(artifact, f)

print(f"\nModel saved to {MODEL_PATH}")
print(f"Number of features: {len(X.columns)}")
print("\nFeature names:")
print(X.columns.tolist())