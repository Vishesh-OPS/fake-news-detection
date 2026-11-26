import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from config import DATA_PATH, SAMPLE_SIZE, SEED


def load_dataset(path=DATA_PATH):
    """Stratified 80/10/10 split into train, validation and test."""
    df = pd.read_csv(path).dropna(subset=["text", "label"])
    if SAMPLE_SIZE and len(df) > SAMPLE_SIZE:
        df = df.sample(SAMPLE_SIZE, random_state=SEED)
    train, temp = train_test_split(
        df, test_size=0.2, random_state=SEED, stratify=df["label"]
    )
    val, test = train_test_split(
        temp, test_size=0.5, random_state=SEED, stratify=temp["label"]
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


class NewsDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_len):
        self.texts = df["text"].tolist()
        self.labels = df["label"].astype(int).tolist()
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        enc = self.tokenizer(self.texts[i], truncation=True, max_length=self.max_len)
        item = dict(enc)
        item["labels"] = self.labels[i]
        return item
