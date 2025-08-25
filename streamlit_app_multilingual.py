"""
streamlit_app_multilingual.py  (English-only, no emoji handling)
- Loads LSTM model and Keras tokenizer
- Single Comment + Batch CSV with Analyze buttons
- Keeps Probability + Flagged table
- Adds Positive/Mild/High toxic remark
- Robust to any array-length mismatches
"""
import os
import re
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences

DEFAULT_LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
VOCAB_SIZE = 20000
MAX_LEN = 150

st.set_page_config(page_title="Toxicity Detector (English, no emoji)", page_icon="🧪", layout="wide")

def clean_text(text: str) -> str:
    if text is None:
        return " "
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

@st.cache_resource(show_spinner=False)
def load_assets(model_dir="models"):
    model_path = os.path.join(model_dir, "toxicity_model.h5")
    tok_path = os.path.join(model_dir, "tokenizer.pkl")
    labels_path = os.path.join(model_dir, "labels.json")
    if not (os.path.exists(model_path) and os.path.exists(tok_path)):
        return None, None, DEFAULT_LABELS, f"Missing model/tokenizer in '{model_dir}'. Expected toxicity_model.h5 and tokenizer.pkl"
    try:
        model = tf.keras.models.load_model(model_path, compile=False)
        model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])
        with open(tok_path, "rb") as f:
            tokenizer = pickle.load(f)
        labels = DEFAULT_LABELS
        if os.path.exists(labels_path):
            with open(labels_path, "r", encoding="utf-8") as f:
                labels = json.load(f)
        return model, tokenizer, labels, None
    except Exception as e:
        return None, None, DEFAULT_LABELS, f"Error loading assets: {e}"

def tokenize_texts(tokenizer, texts):
    seqs = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")
    return X

def predict_texts(model, tokenizer, texts, threshold=0.5):
    cleaned = [clean_text(t) for t in texts]
    X = tokenize_texts(tokenizer, cleaned)
    probs = model.predict(X, verbose=0)
    flags = (probs >= threshold).astype(int)
    return probs, flags

def remark_from_flags(flags_row):
    s = int(np.sum(flags_row))
    if s == 0:
        return "🌟 Positive / Safe comment"
    elif s <= 2:
        return "⚠️ Mildly toxic elements detected"
    else:
        return "❌ Highly toxic comment"

def safe_table(labels, probs_row, flags_row):
    # Ensure arrays are same length; slice to min length
    n = min(len(labels), len(probs_row), len(flags_row))
    labs = labels[:n]
    probs = np.array(probs_row).reshape(-1)[:n]
    flgs = np.array(flags_row).reshape(-1)[:n]
    return pd.DataFrame({
        "Label": labs,
        "Probability": np.round(probs, 4),
        "Flagged": flgs.astype(int)
    })

def safe_concat(df_in, probs, flags, labels):
    # Align shapes and build output with prob_* and flag_* columns
    n_labels = min(len(labels), probs.shape[1] if probs.ndim == 2 else len(labels))
    use_labels = labels[:n_labels]
    probs = probs[:, :n_labels]
    flags = flags[:, :n_labels]

    probs_df = pd.DataFrame(probs, columns=[f"prob_{l}" for l in use_labels])
    flags_df = pd.DataFrame(flags, columns=[f"flag_{l}" for l in use_labels])
    out = pd.concat([df_in.reset_index(drop=True), probs_df, flags_df], axis=1)
    return out

def main():
    st.title("🧪 Comment Toxicity Detector (English-only)")

    model, tokenizer, labels, err = load_assets("models")
    if err:
        st.error(err)
        st.stop()

    tab1, tab2 = st.tabs(["Single Comment", "Batch CSV"])

    with tab1:
        st.subheader("🔎 Single Comment")
        text = st.text_area("Enter an English comment", value="You are awesome!", height=130)
        col1, col2 = st.columns(2)
        with col1:
            threshold = st.slider("Prediction threshold", 0.1, 0.9, 0.5, 0.05)
        with col2:
            st.caption("Model expects preprocessed English-only text.")
        if st.button("Analyze Comment", type="primary"):
            probs, flags = predict_texts(model, tokenizer, [text], threshold)
            df = safe_table(labels, probs[0], flags[0])
            st.write("**Probabilities & Flags**")
            st.dataframe(df, use_container_width=True)
            st.markdown(f"**Remark:** {remark_from_flags(flags[0])}")

    with tab2:
        st.subheader("🗂️ Batch CSV")
        st.caption("Upload a CSV with a column named **comment_text** or **text** (English).")
        file = st.file_uploader("Upload CSV", type=["csv"])
        threshold_b = st.slider("Prediction threshold (batch)", 0.1, 0.9, 0.5, 0.05)
        if file is not None and st.button("Analyze CSV", type="primary"):
            try:
                df_in = pd.read_csv(file)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                st.stop()
            text_col = "comment_text" if "comment_text" in df_in.columns else ("text" if "text" in df_in.columns else None)
            if text_col is None:
                st.error("CSV must have 'comment_text' or 'text' column.")
                st.stop()
            texts = df_in[text_col].astype(str).tolist()
            probs, flags = predict_texts(model, tokenizer, texts, threshold_b)
            out = safe_concat(df_in, probs, flags, labels)
            # Add remarks
            remarks = [remark_from_flags(r) for r in flags]
            out["Remark"] = remarks
            st.write("**Preview**")
            st.dataframe(out.head(20), use_container_width=True)
            st.download_button("📥 Download predictions as CSV", out.to_csv(index=False).encode("utf-8"), "toxicity_predictions_english.csv", "text/csv")

    st.caption("Place your trained files in ./models: toxicity_model.h5, tokenizer.pkl, labels.json")

if __name__ == "__main__":
    main()
