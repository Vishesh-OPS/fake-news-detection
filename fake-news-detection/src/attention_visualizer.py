"""Plots which tokens the [CLS] position attends to in the last layer.

Note: attention is a hint about what the model looks at, not a proof of why it decided.
Use SHAP / Captum for attribution.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import MAX_LEN, MODELS_DIR, REPORTS_DIR
from dataset import load_dataset


def attention_scores(text, key="roberta"):
    path = str(MODELS_DIR / key)
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, attn_implementation="eager", output_attentions=True).eval()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN)
    with torch.no_grad():
        out = model(**enc)
    cls_row = out.attentions[-1][0].mean(dim=0)[0]  # last layer, mean over heads, CLS row
    tokens = tokenizer.convert_ids_to_tokens(enc["input_ids"][0])
    return [(t.replace("\u0120", "").replace("##", ""), float(s))
            for t, s in zip(tokens, cls_row) if t not in tokenizer.all_special_tokens]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta")
    ap.add_argument("--text", default=None)
    args = ap.parse_args()
    text = args.text or load_dataset()[2]["text"].iloc[0]
    top = sorted(attention_scores(text, args.model), key=lambda x: x[1], reverse=True)[:15]

    REPORTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([t for t, _ in top][::-1], [s for _, s in top][::-1], color="#337ab7")
    ax.set_title(f"[CLS] attention, last layer ({args.model})")
    fig.tight_layout()
    out = REPORTS_DIR / f"attention_{args.model}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
