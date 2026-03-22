import json
import pandas as pd
import os

DATA_PATH = "company_bankruptcy.csv"
OUT_PATH = "sample_payload.json"

df = pd.read_csv(DATA_PATH)
df.columns = df.columns.str.strip()

target = "Bankrupt?"
num = df.select_dtypes(include=["number"])
X = num.drop(columns=[target])

payload = {
    "features": X.iloc[0].to_dict()
}

with open(OUT_PATH, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"Saved to {OUT_PATH}")