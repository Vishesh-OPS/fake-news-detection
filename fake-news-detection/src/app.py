"""Streamlit dashboard. Run: streamlit run src/app.py"""
import json

import pandas as pd
import streamlit as st

from config import MODEL_NAMES, MODELS_DIR, REPORTS_DIR
from inference import predict

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="wide")
st.title("📰 Fake News Detector")
st.caption("Fine-tuned BERT and RoBERTa with token-level explanations")

available = [k for k in MODEL_NAMES if (MODELS_DIR / k).exists()]
if not available:
    st.error("No trained models found. Run `python src/train_roberta.py` first.")
    st.stop()

with st.sidebar:
    model_key = st.selectbox("Model", available)
    explain_on = st.checkbox("Show Integrated Gradients explanation (slower)")
    results_file = REPORTS_DIR / "results.json"
    if results_file.exists():
        st.subheader("Test-set metrics")
        st.dataframe(pd.DataFrame(json.loads(results_file.read_text())).T.round(4))

text = st.text_area("Paste a news article", height=220)

if st.button("Analyse", type="primary"):
    if len(text.strip()) < 50:
        st.warning("Please paste a longer article (at least a few sentences).")
    else:
        result = predict(text, model_key)
        col1, col2 = st.columns(2)
        col1.metric("Prediction", result["label"])
        col2.metric("Confidence", f"{result['confidence']:.1%}")
        st.bar_chart(pd.Series(result["probabilities"]))

        if explain_on:
            from captum_explainer import explain, top_tokens
            with st.spinner("Computing attributions..."):
                top = top_tokens(explain(text, model_key))
            st.subheader("Most influential tokens")
            st.caption("Positive = pushes toward FAKE, negative = toward REAL")
            st.bar_chart(pd.DataFrame(top, columns=["token", "score"]).set_index("token"))

        st.info("This is a research prototype. It can be wrong, so verify important claims "
                "with trusted sources.")
