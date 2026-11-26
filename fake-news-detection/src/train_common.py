import json
import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)

from config import (BATCH_SIZE, EPOCHS, LABELS, LR, MAX_LEN, MODEL_NAMES,
                    MODELS_DIR, REPORTS_DIR, SEED)
from dataset import NewsDataset, load_dataset

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def run_eval(model, loader):
    model.eval()
    preds, gold, total_loss = [], [], 0.0
    for batch in loader:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        out = model(**batch)
        total_loss += out.loss.item()
        preds += out.logits.argmax(-1).cpu().tolist()
        gold += batch["labels"].cpu().tolist()
    return {
        "loss": total_loss / len(loader),
        "accuracy": accuracy_score(gold, preds),
        "f1": f1_score(gold, preds),
    }


def train(key):
    set_seed(SEED)
    name = MODEL_NAMES[key]
    print(f"Training {name} on {DEVICE}")

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name,
        num_labels=2,
        id2label=LABELS,
        label2id={v: k for k, v in LABELS.items()},
    ).to(DEVICE)

    train_df, val_df, _ = load_dataset()
    collate = DataCollatorWithPadding(tokenizer)
    train_loader = DataLoader(NewsDataset(train_df, tokenizer, MAX_LEN),
                              batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(NewsDataset(val_df, tokenizer, MAX_LEN),
                            batch_size=BATCH_SIZE * 2, shuffle=False, collate_fn=collate)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(0.1 * total_steps), total_steps
    )

    best_f1, history = -1.0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        running = 0.0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(DEVICE) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            running += loss.item()
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss {running / step:.4f}")

        metrics = run_eval(model, val_loader)
        metrics.update(epoch=epoch, train_loss=running / len(train_loader))
        history.append(metrics)
        print(f"Epoch {epoch} validation: {metrics}")

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            out_dir = MODELS_DIR / key
            out_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)
            print(f"Saved best model to {out_dir}")

    REPORTS_DIR.mkdir(exist_ok=True)
    with open(REPORTS_DIR / f"{key}_history.json", "w") as f:
        json.dump(history, f, indent=2)
