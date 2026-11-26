"""Builds data/news.csv from the ISOT Fake and Real News dataset (Fake.csv + True.csv).

Cleaning matters here: real ISOT articles start with "CITY (Reuters) -", which lets a
model cheat by spotting the agency name. We strip it so the model must learn content.
"""
import re

import pandas as pd

from config import DATA_PATH, RAW_DIR

_REUTERS = re.compile(r"^.{0,120}?\(Reuters\)\s*-\s*", re.S)
_URL = re.compile(r"http\S+|www\.\S+")
_WS = re.compile(r"\s+")


def clean_text(text) -> str:
    text = str(text)
    text = _REUTERS.sub("", text)
    text = _URL.sub(" ", text)
    return _WS.sub(" ", text).strip()


def build_dataset():
    true_df = pd.read_csv(RAW_DIR / "True.csv")
    fake_df = pd.read_csv(RAW_DIR / "Fake.csv")
    true_df["label"] = 0  # REAL
    fake_df["label"] = 1  # FAKE
    df = pd.concat([true_df, fake_df], ignore_index=True)

    title = df["title"].fillna("").map(clean_text)
    body = df["text"].fillna("").map(clean_text)
    df["text"] = title + ". " + body

    before = len(df)
    df = df[df["text"].str.len() > 50]
    df = df.drop_duplicates(subset="text")
    print(f"Removed {before - len(df)} empty/duplicate rows")

    # 'subject' and 'date' are dropped on purpose: they leak the label.
    df = df[["text", "label"]].sample(frac=1, random_state=42).reset_index(drop=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"Saved {len(df)} articles to {DATA_PATH}")
    print(df["label"].value_counts().rename({0: "REAL", 1: "FAKE"}))


if __name__ == "__main__":
    build_dataset()
