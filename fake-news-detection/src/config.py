from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"          # put Fake.csv and True.csv here
DATA_PATH = ROOT / "data" / "news.csv"   # created by preprocess.py
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

MODEL_NAMES = {
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
}

LABELS = {0: "REAL", 1: "FAKE"}

MAX_LEN = 256
BATCH_SIZE = 16
EPOCHS = 2
LR = 2e-5
SEED = 42

# Use None on a GPU (full dataset). On a CPU laptop use e.g. 4000 for a quick run.
SAMPLE_SIZE = None
