"""Integrated Gradients (Captum): attribution score per token for the FAKE class."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from captum.attr import LayerIntegratedGradients

from config import MAX_LEN, REPORTS_DIR
from dataset import load_dataset
from inference import DEVICE, load_model


def _clean(tok):
    return tok.replace("\u0120", "").replace("##", "")


def explain(text, key="roberta", target=1, n_steps=30):
    """Returns a list of (token, score). Positive score = pushes toward `target` class."""
    tokenizer, model = load_model(key)
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=MAX_LEN).to(DEVICE)
    ids, mask = enc["input_ids"], enc["attention_mask"]

    def forward(input_ids, attention_mask):
        return torch.softmax(model(input_ids=input_ids, attention_mask=attention_mask).logits, -1)

    baseline = torch.full_like(ids, tokenizer.pad_token_id)
    baseline[:, 0] = ids[:, 0]
    baseline[:, -1] = ids[:, -1]

    lig = LayerIntegratedGradients(forward, model.get_input_embeddings())
    attrs = lig.attribute(inputs=ids, baselines=baseline, additional_forward_args=(mask,),
                          target=target, n_steps=n_steps, internal_batch_size=10)
    scores = attrs.sum(dim=-1).squeeze(0)
    scores = (scores / scores.norm()).detach().cpu().tolist()
    tokens = tokenizer.convert_ids_to_tokens(ids[0].cpu())
    return [(_clean(t), s) for t, s in zip(tokens, scores)
            if t not in tokenizer.all_special_tokens]


def top_tokens(pairs, k=15):
    return sorted(pairs, key=lambda x: abs(x[1]), reverse=True)[:k]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="roberta")
    ap.add_argument("--text", default=None)
    args = ap.parse_args()
    text = args.text or load_dataset()[2]["text"].iloc[0]
    top = top_tokens(explain(text, args.model))
    for tok, score in top:
        print(f"{tok:>20s}  {score:+.3f}")

    REPORTS_DIR.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([t for t, _ in top][::-1], [s for _, s in top][::-1],
            color=["#d9534f" if s > 0 else "#5cb85c" for _, s in top][::-1])
    ax.set_title(f"Integrated Gradients ({args.model}): red = toward FAKE, green = toward REAL")
    fig.tight_layout()
    out = REPORTS_DIR / f"captum_{args.model}.png"
    fig.savefig(out, dpi=150)
    print(f"Saved {out}")
