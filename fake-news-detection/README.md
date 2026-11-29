# Fake News Detection with BERT and RoBERTa

Fine-tunes two transformer models to classify news articles as REAL or FAKE, evaluates them on a
held-out test set, and explains predictions using SHAP, Captum (Integrated Gradients) and
attention visualisation. Includes a FastAPI endpoint and a Streamlit dashboard.

## Dataset
ISOT Fake and Real News Dataset (University of Victoria), available on Kaggle as
"Fake and Real News Dataset". It has about 44,000 articles: `True.csv` (real, from Reuters)
and `Fake.csv` (fake, from unreliable websites).

Preprocessing (`src/preprocess.py`):
- Title and body are merged into one text field.
- The "CITY (Reuters) -" prefix is removed, URLs and extra whitespace are cleaned.
- `subject` and `date` columns are dropped because they leak the label.
- Empty and duplicate articles are removed.
- Stratified 80/10/10 train/validation/test split with a fixed seed (42).

## Models
| Model | Base checkpoint |
|---|---|
| BERT | `bert-base-uncased` |
| RoBERTa | `roberta-base` |

Training (`src/train_common.py`): PyTorch loop, AdamW, learning rate 2e-5, linear warmup and decay,
max length 256, batch size 16, 2 epochs, best checkpoint chosen on validation F1.

## Results (test set)
Fill these in from `reports/results.json` after running `python src/evaluate.py`.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.9898| 0.9932| 0.9844| 0.9888|
| TF-IDF + Naive Bayes (baseline) |0.9606 |0.9535 | 0.9609|0.9572 |
| TF-IDF + Linear SVM (baseline) | 0.9951| 0.9961|0.9933 |0.9947 |
| BERT | | | | |
| RoBERTa | | | | |

Baselines come from `python src/baseline_tfidf.py` (`reports/baseline_results.json`) and use the
same split, so the comparison is fair.

Confusion matrices are saved in `reports/`.

**Limitation:** ISOT is known to be easy, and very high scores here do not guarantee the same
performance on news from other sources or time periods. Testing on a second dataset is future work.

## Generalisation check
`python src/cross_eval.py --csv other_dataset.csv --model roberta` evaluates a trained model on a
different dataset (CSV with `text` and `label`, 0 = REAL, 1 = FAKE). Record the result here:

| Model | Other dataset | F1 |
|---|---|---|
| RoBERTa | | |

## Explainability
- `shap_explainer.py`: SHAP word contributions, saved as an HTML file.
- `captum_explainer.py`: Integrated Gradients token attributions.
- `attention_visualizer.py`: last-layer [CLS] attention (a hint, not a proof of reasoning).

## Setup
```bash
pip install -r requirements.txt
# download Fake.csv and True.csv from Kaggle into data/raw/
python src/preprocess.py
python src/train_bert.py
python src/train_roberta.py
python src/baseline_tfidf.py
python src/evaluate.py
```
A ready-made Colab notebook is in `notebooks/colab_train.ipynb`.

A GPU is strongly recommended (Google Colab free tier works). On CPU, set `SAMPLE_SIZE = 4000`
in `src/config.py` for a quick run.

## Run
```bash
streamlit run src/app.py
uvicorn api:app --app-dir src --reload     # docs at http://127.0.0.1:8000/docs
python src/inference.py "your article text here"
python src/shap_explainer.py --model roberta
python src/captum_explainer.py --model roberta
python src/attention_visualizer.py --model roberta
```

## Project structure
```
src/   config, preprocess, baseline_tfidf, cross_eval, dataset, train_common, train_bert, train_roberta, evaluate,
       inference, shap_explainer, captum_explainer, attention_visualizer, api, app
reports/   metrics, confusion matrices, explanation outputs
```

## Tests
```bash
pip install pytest
pytest tests
```
