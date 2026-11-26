"""Classical baselines on the SAME train/test split as the transformers.

TF-IDF + Logistic Regression / Naive Bayes / Linear SVM. Gives a fair comparison:
does fine-tuning BERT/RoBERTa actually beat a simple, fast baseline?
"""
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             precision_recall_fscore_support)
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from config import REPORTS_DIR
from dataset import load_dataset


def main():
    train, _, test = load_dataset()
    vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2),
                          stop_words="english", sublinear_tf=True)
    X_train = vec.fit_transform(train["text"])
    X_test = vec.transform(test["text"])
    y_train, y_test = train["label"].values, test["label"].values

    models = {
        "tfidf_logreg": LogisticRegression(max_iter=1000),
        "tfidf_naive_bayes": MultinomialNB(),
        "tfidf_linear_svm": LinearSVC(),
    }
    results = {}
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        preds = clf.predict(X_test)
        p, r, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary", pos_label=1)
        results[name] = {"accuracy": float(accuracy_score(y_test, preds)),
                         "precision": float(p), "recall": float(r), "f1": float(f1),
                         "test_size": int(len(y_test))}
        print(f"\n=== {name} ===")
        print(classification_report(y_test, preds, target_names=["REAL", "FAKE"], digits=4))

    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / "baseline_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved reports/baseline_results.json")


if __name__ == "__main__":
    main()
