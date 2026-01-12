import argparse
import os
import json
import re
from typing import List, Tuple

import numpy as np
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return text


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def create_sequences(
    text: str,
    seq_length: int = 40,
    step: int = 3,
    num_words: int = 20000,
) -> Tuple[np.ndarray, np.ndarray, Tokenizer]:
    tokenizer = Tokenizer(num_words=num_words, oov_token="<OOV>")
    tokenizer.fit_on_texts([text])
    sequences = tokenizer.texts_to_sequences([text])[0]

    inputs = []
    targets = []
    for i in range(0, len(sequences) - seq_length, step):
        inputs.append(sequences[i : i + seq_length])
        targets.append(sequences[i + seq_length])

    X = np.array(inputs)
    y = np.array(targets)

    return X, y, tokenizer


def build_model(
    vocab_size: int,
    seq_length: int,
    embedding_dim: int = 128,
    lstm_units: int = 256,
    num_lstm_layers: int = 1,
) -> tf.keras.Model:
    model = Sequential()
    # `input_length` is deprecated in newer Keras, so we omit it
    model.add(Embedding(vocab_size, embedding_dim))

    for i in range(num_lstm_layers - 1):
        model.add(LSTM(lstm_units, return_sequences=True))

    model.add(LSTM(lstm_units))
    model.add(Dense(vocab_size, activation="softmax"))

    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer="adam",
        metrics=["accuracy"],
    )
    return model


def train(
    data_path: str = "data/shakespeare.txt",
    seq_length: int = 40,
    step: int = 3,
    num_words: int = 20000,
    embedding_dim: int = 128,
    lstm_units: int = 256,
    num_lstm_layers: int = 1,
    batch_size: int = 128,
    epochs: int = 30,
    model_dir: str = "models",
) -> None:
    os.makedirs(model_dir, exist_ok=True)

    raw_text = load_text(data_path)
    cleaned = clean_text(raw_text)

    X, y, tokenizer = create_sequences(
        cleaned,
        seq_length=seq_length,
        step=step,
        num_words=num_words,
    )

    vocab_size = min(num_words, len(tokenizer.word_index) + 1)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.1, random_state=42
    )

    model = build_model(
        vocab_size=vocab_size,
        seq_length=seq_length,
        embedding_dim=embedding_dim,
        lstm_units=lstm_units,
        num_lstm_layers=num_lstm_layers,
    )

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
        ),
        ModelCheckpoint(
            filepath=os.path.join(model_dir, "lstm_text_gen.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        batch_size=batch_size,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Save tokenizer and config
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
    with open(tokenizer_path, "w", encoding="utf-8") as f:
        f.write(tokenizer.to_json())

    config = {
        "seq_length": seq_length,
        "num_words": num_words,
        "embedding_dim": embedding_dim,
        "lstm_units": lstm_units,
        "num_lstm_layers": num_lstm_layers,
    }
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def load_tokenizer(tokenizer_path: str) -> Tokenizer:
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    tokenizer = Tokenizer.from_json(data)
    return tokenizer


def sample_with_temperature(preds: np.ndarray, temperature: float = 1.0) -> int:
    preds = np.asarray(preds).astype("float64")
    preds = np.log(preds + 1e-8) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_text(
    model_dir: str,
    seed_text: str,
    gen_length: int = 200,
    temperature: float = 1.0,
) -> str:
    model_path = os.path.join(model_dir, "lstm_text_gen.keras")
    tokenizer_path = os.path.join(model_dir, "tokenizer.json")
    config_path = os.path.join(model_dir, "config.json")

    if not (os.path.exists(model_path) and os.path.exists(tokenizer_path) and os.path.exists(config_path)):
        raise FileNotFoundError(
            "Model, tokenizer, or config not found. Please train the model first."
        )

    model = load_model(model_path)
    tokenizer = load_tokenizer(tokenizer_path)
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    seq_length = config["seq_length"]

    cleaned_seed = clean_text(seed_text)
    seed_tokens = tokenizer.texts_to_sequences([cleaned_seed])[0]

    if len(seed_tokens) < seq_length:
        seed_tokens = [0] * (seq_length - len(seed_tokens)) + seed_tokens
    else:
        seed_tokens = seed_tokens[-seq_length:]

    generated_tokens: List[int] = []
    current_sequence = np.array(seed_tokens)

    for _ in range(gen_length):
        x_pred = current_sequence.reshape(1, -1)
        preds = model.predict(x_pred, verbose=0)[0]
        next_index = sample_with_temperature(preds, temperature)
        generated_tokens.append(next_index)

        current_sequence = np.append(current_sequence[1:], next_index)

    # Convert tokens back to words
    index_word = {v: k for k, v in tokenizer.word_index.items()}
    words = []
    for idx in generated_tokens:
        word = index_word.get(idx, "")
        if word:
            words.append(word)
    return " ".join(words)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LSTM Text Generation")
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "generate"],
        help="Mode: train or generate",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="data/shakespeare.txt",
        help="Path to training text file",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="models",
        help="Directory to save/load model and tokenizer",
    )
    parser.add_argument("--seq_length", type=int, default=40)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--num_words", type=int, default=20000)
    parser.add_argument("--embedding_dim", type=int, default=128)
    parser.add_argument("--lstm_units", type=int, default=256)
    parser.add_argument("--num_lstm_layers", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=30)

    # Generation specific
    parser.add_argument("--seed", type=str, default="to be or not to be")
    parser.add_argument("--gen_length", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=1.0)

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "train":
        train(
            data_path=args.data_path,
            seq_length=args.seq_length,
            step=args.step,
            num_words=args.num_words,
            embedding_dim=args.embedding_dim,
            lstm_units=args.lstm_units,
            num_lstm_layers=args.num_lstm_layers,
            batch_size=args.batch_size,
            epochs=args.epochs,
            model_dir=args.model_dir,
        )
    elif args.mode == "generate":
        text = generate_text(
            model_dir=args.model_dir,
            seed_text=args.seed,
            gen_length=args.gen_length,
            temperature=args.temperature,
        )
        print("Seed:", args.seed)
        print("Generated:")
        print(text)


if __name__ == "__main__":
    main()


