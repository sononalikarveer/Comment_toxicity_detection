"""
train_multilingual.py  (English-only version, no emoji handling)
- Trains a BiLSTM toxicity detector on the Jigsaw dataset format.
- Saves model and tokenizer into models/.
Usage:
  python train_multilingual.py --train_csv data/train.csv --epochs 3 --batch_size 128 --sample_n 20000
If --train_csv is omitted, defaults to data/train.csv.
"""
import os
import argparse
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout

LABELS = ["toxic", "severe_toxic", "obscene", "threat", "insult", "identity_hate"]
VOCAB_SIZE = 20000
MAX_LEN = 150
EMBED_DIM = 128

def clean_text_series(s: pd.Series) -> pd.Series:
    # English-only; strip non-letters and lowercase
    s = s.fillna(" ").str.lower().str.replace(r"[^a-z\s]", " ", regex=True)
    s = s.str.replace(r"\s+", " ", regex=True).str.strip()
    return s

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", type=str, default="C:/Downloads/eng_toxicity_app/eng_toxicity_app/data/train.csv")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--sample_n", type=int, default=20000, help="Sample size for quick training; set -1 to use all")
    parser.add_argument("--model_out", type=str, default="models")
    args = parser.parse_args()

    if not os.path.exists(args.train_csv):
        raise FileNotFoundError(f"Training CSV not found: {args.train_csv}")

    df = pd.read_csv(args.train_csv)
    text_col = "comment_text" if "comment_text" in df.columns else ("text" if "text" in df.columns else None)
    if text_col is None:
        raise ValueError("CSV must include a text column named 'comment_text' or 'text'.")
    for lab in LABELS:
        if lab not in df.columns:
            df[lab] = 0  # if missing, create a zero column to keep 6-label shape

    if args.sample_n not in (-1, None) and len(df) > args.sample_n:
        df = df.sample(n=args.sample_n, random_state=42)

    df[text_col] = clean_text_series(df[text_col])

    tokenizer = Tokenizer(num_words=VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(df[text_col].tolist())
    seqs = tokenizer.texts_to_sequences(df[text_col].tolist())
    X = pad_sequences(seqs, maxlen=MAX_LEN, padding="post", truncating="post")

    y = df[LABELS].astype(float).values

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    model = Sequential([
        Embedding(input_dim=VOCAB_SIZE, output_dim=EMBED_DIM, input_length=MAX_LEN),
        Bidirectional(LSTM(64, return_sequences=True)),
        Bidirectional(LSTM(32)),
        Dropout(0.5),
        Dense(len(LABELS), activation="sigmoid")
    ])
    model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

    model.fit(
        X_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_data=(X_val, y_val),
        verbose=1
    )

    os.makedirs(args.model_out, exist_ok=True)
    model.save(os.path.join(args.model_out, "toxicity_model.h5"))
    with open(os.path.join(args.model_out, "tokenizer.pkl"), "wb") as f:
        pickle.dump(tokenizer, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Save labels for the app to read
    with open(os.path.join(args.model_out, "labels.json"), "w", encoding="utf-8") as f:
        import json
        json.dump(LABELS, f)

    print("✅ Training complete. Saved:")
    print(f"- {os.path.join(args.model_out, 'toxicity_model.h5')}")
    print(f"- {os.path.join(args.model_out, 'tokenizer.pkl')}")
    print(f"- {os.path.join(args.model_out, 'labels.json')}")

if __name__ == "__main__":
    main()