"""Tests a trained model on a DIFFERENT dataset to check generalisation.

The CSV needs two columns: `text` and `label` (0 = REAL, 1 = FAKE).
Usage: python src/cross_eval.py --csv path/to/other.csv --model roberta
A big drop in F1 versus the ISOT test set means the model learned dataset quirks.
"""
import argparse
import json

import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import REPORTS_DIR
from inference import predict_proba
from preprocess import clean_text

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", default="roberta")
    ap.add_argument("--limit", type=int, default=2000)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["text", "label"])
    if len(df) > args.limit:
        df = df.sample(args.limit, random_state=42)
    texts = df["text"].map(clean_text).tolist()
    y = df["label"].astype(int).values
    preds = predict_proba(texts, args.model).argmax(1)

    p, r, f1, _ = precision_recall_fscore_support(y, preds, average="binary", pos_label=1)
    result = {"dataset": args.csv, "model": args.model, "n": int(len(y)),
              "accuracy": float(accuracy_score(y, preds)),
              "precision": float(p), "recall": float(r), "f1": float(f1)}
    print(result)
    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / f"cross_eval_{args.model}.json", "w") as f:
        json.dump(result, f, indent=2)
