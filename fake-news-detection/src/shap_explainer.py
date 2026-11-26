"""SHAP explanation: which words pushed the model toward FAKE or REAL.

Usage: python src/shap_explainer.py --model roberta --text "article text"
Without --text it explains the first article of the test split.
"""
import argparse

import shap
import torch
from transformers import pipeline

from config import MAX_LEN, MODELS_DIR, REPORTS_DIR
from dataset import load_dataset


def explain(text, key="roberta"):
    path = str(MODELS_DIR / key)
    pipe = pipeline("text-classification", model=path, tokenizer=path, top_k=None,
                    truncation=True, max_length=MAX_LEN,
                    device=0 if torch.cuda.is_available() else -1)
    explainer = shap.Explainer(pipe)
    values = explainer([text[:1500]])  # truncate for speed
    return shap.plots.text(values[:, :, "FAKE"], display=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta")
    ap.add_argument("--text", default=None)
    args = ap.parse_args()
    text = args.text or load_dataset()[2]["text"].iloc[0]
    html = explain(text, args.model)
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"shap_{args.model}.html"
    out.write_text(html, encoding="utf-8")
    print(f"Saved {out} (open it in a browser)")
