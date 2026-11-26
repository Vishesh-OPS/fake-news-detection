"""Evaluates every trained model on the held-out test split."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from config import MODEL_NAMES, MODELS_DIR, REPORTS_DIR
from dataset import load_dataset
from inference import predict_proba


def main():
    _, _, test = load_dataset()
    REPORTS_DIR.mkdir(exist_ok=True)
    texts, y = test["text"].tolist(), test["label"].values
    results = {}

    for key in MODEL_NAMES:
        if not (MODELS_DIR / key).exists():
            print(f"Skipping {key}: not trained yet")
            continue
        preds = predict_proba(texts, key).argmax(1)
        p, r, f1, _ = precision_recall_fscore_support(y, preds, average="binary", pos_label=1)
        results[key] = {
            "accuracy": float(accuracy_score(y, preds)),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f1),
            "test_size": int(len(y)),
        }
        print(f"\n=== {key} ===")
        print(classification_report(y, preds, target_names=["REAL", "FAKE"], digits=4))

        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(confusion_matrix(y, preds),
                               display_labels=["REAL", "FAKE"]).plot(ax=ax, cmap="Blues")
        ax.set_title(f"{key} confusion matrix")
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / f"{key}_confusion_matrix.png", dpi=150)
        plt.close(fig)

    with open(REPORTS_DIR / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved reports/results.json")


if __name__ == "__main__":
    main()
