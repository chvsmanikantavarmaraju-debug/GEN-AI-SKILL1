"""After filling reviewed_label in sweep_raw.csv, show agreement and counts."""
from pathlib import Path

import pandas as pd
from evalkit import LABELS

DATA_FILE = Path(__file__).resolve().with_name("sweep_raw.csv")
df = pd.read_csv(DATA_FILE, encoding="utf-8-sig")
df["reviewed_label"] = df["reviewed_label"].astype("string").fillna("")
df["label"] = df["label"].astype("string").fillna("")

df["final"] = df["reviewed_label"].where(df["reviewed_label"] != "", df["label"])
changed = df["final"] != df["label"]
print(f"Labels changed by the reviewer: {changed.sum()} of {len(df)}  (agreement {1 - changed.mean():.0%})\n")
print(pd.crosstab(df["setting"], df["final"]).reindex(columns=LABELS, fill_value=0).to_string())
