import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import LABELS, MAX_LEN, MODELS_DIR
from preprocess import clean_text

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_cache = {}


def load_model(key):
    """Returns (tokenizer, model) for 'bert' or 'roberta', cached after first load."""
    if key not in _cache:
        path = MODELS_DIR / key
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run train_{key}.py first.")
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSequenceClassification.from_pretrained(str(path))
        _cache[key] = (tokenizer, model.to(DEVICE).eval())
    return _cache[key]


@torch.no_grad()
def predict_proba(texts, key="roberta", batch_size=16):
    tokenizer, model = load_model(key)
    chunks = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                        padding=True, return_tensors="pt").to(DEVICE)
        chunks.append(torch.softmax(model(**enc).logits, dim=-1).cpu().numpy())
    return np.concatenate(chunks)


def predict(text, key="roberta"):
    probs = predict_proba([clean_text(text)], key)[0]
    idx = int(probs.argmax())
    return {
        "label": LABELS[idx],
        "confidence": float(probs[idx]),
        "probabilities": {LABELS[i]: float(probs[i]) for i in range(2)},
        "model": key,
    }


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "Scientists confirm the moon is made of cheese, officials say."
    print(predict(text))
