"""
Hinglish Hate Speech Classifier - Training Script
Model: fine-tuned multilingual BERT (bert-base-multilingual-cased)
No external AI APIs used - fully custom trained model
"""

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AdamW,
    get_linear_schedule_with_warmup
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score
import os
import json

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_NAME = "bert-base-multilingual-cased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 4
LEARNING_RATE = 2e-5
OUTPUT_DIR = "./saved_model"
LABELS = ["normal", "offensive", "hate"]   # 3-class classification
NUM_LABELS = len(LABELS)


# ── Dataset ───────────────────────────────────────────────────────────────────
class HinglishDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            "input_ids":      encoding["input_ids"].squeeze(),
            "attention_mask": encoding["attention_mask"].squeeze(),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ── Data loading ──────────────────────────────────────────────────────────────
def load_data():
    """
    Load from CSV with columns: text, label (0=normal, 1=offensive, 2=hate)

    Recommended public datasets to combine:
      1. HASOC 2019/2020 Hindi dataset  - hasocfire.github.io
      2. HatEval 2019 (English)         - competitions.codalab.org/competitions/19935
      3. Kaggle Hinglish Profanity       - kaggle.com/datasets/rmisra/hinglish-profanity-list
      4. IIT-B Hinglish dataset          - github.com/pmathur5k10/Hinglish-Offensive-Text-Classification

    Merge all into one CSV: data/train.csv
    """
    df = pd.read_csv("data/train.csv")
    df = df.dropna(subset=["text", "label"])
    df["text"] = df["text"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    print(f"Total samples: {len(df)}")
    print(f"Class distribution:\n{df['label'].value_counts()}")
    return df


# ── Training ──────────────────────────────────────────────────────────────────
def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df = load_data()

    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_LABELS
    )
    model.to(device)

    X_train, X_val, y_train, y_val = train_test_split(
        df["text"].values,
        df["label"].values,
        test_size=0.15,
        stratify=df["label"].values,
        random_state=42
    )

    train_dataset = HinglishDataset(X_train, y_train, tokenizer, MAX_LEN)
    val_dataset   = HinglishDataset(X_val,   y_val,   tokenizer, MAX_LEN)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE)

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )

    best_f1 = 0
    for epoch in range(EPOCHS):
        # ── train ──
        model.train()
        total_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["label"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            loss = outputs.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        # ── validate ──
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                input_ids      = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels         = batch["label"].to(device)
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        f1 = f1_score(all_labels, all_preds, average="macro")
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Val F1: {f1:.4f}")
        print(classification_report(all_labels, all_preds, target_names=LABELS))

        if f1 > best_f1:
            best_f1 = f1
            os.makedirs(OUTPUT_DIR, exist_ok=True)
            model.save_pretrained(OUTPUT_DIR)
            tokenizer.save_pretrained(OUTPUT_DIR)
            print(f"  Saved best model (F1={f1:.4f})")

    # Save label map
    with open(os.path.join(OUTPUT_DIR, "label_map.json"), "w") as f:
        json.dump({str(i): l for i, l in enumerate(LABELS)}, f)

    print(f"\nTraining complete. Best Val F1: {best_f1:.4f}")
    print(f"Model saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    train_model()
