"""
Hinglish Hate Speech — Dataset Merger
Merges 4 public datasets into one clean train.csv
Columns: text (str), label (int: 0=normal, 1=offensive, 2=hate)
"""

import pandas as pd
import numpy as np
import os
import re
import unicodedata
from sklearn.utils import resample

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_PATH = "model/data/train.csv"
os.makedirs("model/data", exist_ok=True)

all_dfs = []

# ─────────────────────────────────────────────────────────────────────────────
# DATASET 1: IIT-B Hinglish Offensive Text Classification
# Download: github.com/pmathur5k10/Hinglish-Offensive-Text-Classification
# File to use: Hinglish_Profanity_List.csv  OR  dataset.csv
# Their labels: "not-offensive" / "offensive"
# ─────────────────────────────────────────────────────────────────────────────
def load_iitb(path="raw_data/iitb_hinglish.csv"):
    if not os.path.exists(path):
        print(f"  [SKIP] IIT-B file not found at {path}")
        return None

    df = pd.read_csv(path)
    print(f"  IIT-B columns: {list(df.columns)}")

    # Try common column name variants
    text_col  = next((c for c in df.columns if "text"    in c.lower() or "tweet"   in c.lower() or "sentence" in c.lower()), df.columns[0])
    label_col = next((c for c in df.columns if "label"   in c.lower() or "class"   in c.lower() or "offensive" in c.lower()), df.columns[1])

    df = df[[text_col, label_col]].copy()
    df.columns = ["text", "raw_label"]

    # Map to 0/1/2
    label_map = {
        "not-offensive": 0, "non-offensive": 0, "normal": 0, "0": 0, 0: 0,
        "offensive":     1, "1": 1, 1: 1,
        "hate":          2, "hate-speech": 2, "2": 2, 2: 2,
    }
    df["label"] = df["raw_label"].map(lambda x: label_map.get(str(x).lower().strip(), None))
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    df = df[["text", "label"]]
    print(f"  IIT-B loaded: {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 2: HASOC 2019 Hindi / Hinglish
# Download: hasocfire.github.io/hasoc/2019/dataset.html
# File to use: hasoc2019_hi_train.tsv  (Hindi track)
# Their labels: HOF (hate/offensive), NOT (not offensive)
# Sub-labels:   HATE, OFFN, PRFN  (map HATE→2, OFFN/PRFN→1, NOT→0)
# ─────────────────────────────────────────────────────────────────────────────
def load_hasoc(path="raw_data/hasoc2019_hi_train.tsv"):
    if not os.path.exists(path):
        print(f"  [SKIP] HASOC file not found at {path}")
        return None

    df = pd.read_csv(path, sep="\t")
    print(f"  HASOC columns: {list(df.columns)}")

    # HASOC columns are typically: text_id, text, task_1, task_2, task_3
    text_col  = next((c for c in df.columns if "text" in c.lower() and "id" not in c.lower()), df.columns[1])
    task1_col = next((c for c in df.columns if "task_1" in c.lower() or "label" in c.lower()), None)
    task2_col = next((c for c in df.columns if "task_2" in c.lower()), None)

    df = df[[text_col] + ([task1_col] if task1_col else []) + ([task2_col] if task2_col else [])].copy()

    def hasoc_label(row):
        t1 = str(row.get(task1_col, "")).upper().strip() if task1_col else ""
        t2 = str(row.get(task2_col, "")).upper().strip() if task2_col else ""
        if t1 == "NOT":
            return 0
        if t2 == "HATE":
            return 2
        if t2 in ("OFFN", "PRFN"):
            return 1
        if t1 == "HOF":
            return 1   # fallback if no sub-label
        return None

    df["label"] = df.apply(hasoc_label, axis=1)
    df = df[["text" if "text" in df.columns else text_col, "label"]].copy()
    df.columns = ["text", "label"]
    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)
    print(f"  HASOC loaded: {len(df)} rows | {df['label'].value_counts().to_dict()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 3: Kaggle Hinglish Profanity List
# Download: kaggle.com/datasets/rmisra/hinglish-profanity-list
# File to use: hinglish_profanity_list.csv
# This is a WORD LIST not sentences — we use it to generate/augment samples
# ─────────────────────────────────────────────────────────────────────────────
def load_kaggle_profanity(path="raw_data/hinglish_profanity_list.csv"):
    if not os.path.exists(path):
        print(f"  [SKIP] Kaggle profanity file not found at {path}")
        return None

    df = pd.read_csv(path)
    print(f"  Kaggle Profanity columns: {list(df.columns)}")

    # This dataset has profane words — wrap them in neutral sentence templates
    word_col = df.columns[0]
    words = df[word_col].dropna().astype(str).str.strip().tolist()

    templates_offensive = [
        "tu ekdum {} hai",
        "yaar ye {} wali baat mat kar",
        "isko {} bol do phir dekhna",
        "arre {} kyun bol raha hai",
        "arey {} banda hai kya tu",
    ]
    templates_hate = [
        "sab {} log desh se bahar karo",
        "ye {} wale kabhi nahi sudhrenge",
        "inhe {} bolna chahiye tha",
        "unhe {} karke bhaga do",
    ]

    rows = []
    for word in words:
        for tmpl in templates_offensive:
            rows.append({"text": tmpl.format(word), "label": 1})
        for tmpl in templates_hate:
            rows.append({"text": tmpl.format(word), "label": 2})

    result = pd.DataFrame(rows)
    print(f"  Kaggle Profanity generated: {len(result)} augmented rows | {result['label'].value_counts().to_dict()}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# DATASET 4: HatEval 2019 — English hate speech (SemEval Task 5)
# Download: competitions.codalab.org/competitions/19935
# File to use: hateval2019_en_train.csv
# Their labels: 1 = hate, 0 = not hate
# ─────────────────────────────────────────────────────────────────────────────
def load_hateval(path="raw_data/hateval2019_en_train.csv"):
    if not os.path.exists(path):
        print(f"  [SKIP] HatEval file not found at {path}")
        return None

    df = pd.read_csv(path)
    print(f"  HatEval columns: {list(df.columns)}")

    # Davidson dataset columns
    text_col = "tweet"
    label_col = "class"

    df = df[[text_col, label_col]].copy()
    df.columns = ["text", "raw_label"]

    # Davidson mapping
    # 0 = hate speech
    # 1 = offensive
    # 2 = neither

    mapping = {
        0: 2,   # hate
        1: 1,   # offensive
        2: 0    # normal
    }

    df["label"] = df["raw_label"].map(mapping)

    df = df.dropna(subset=["label"])
    df["label"] = df["label"].astype(int)

    df = df[["text", "label"]]

    print(f"  HatEval loaded: {len(df)} rows | {df['label'].value_counts().to_dict()}")

    return df

# ─────────────────────────────────────────────────────────────────────────────
# Cleaning
# ─────────────────────────────────────────────────────────────────────────────
def clean_text(text):
    if not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)        # remove URLs
    text = re.sub(r"@\w+", "@user", text)               # anonymise @mentions
    text = re.sub(r"#(\w+)", r"\1", text)               # strip # from hashtags
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) < 5:                                   # too short to be useful
        return None
    return text


# ─────────────────────────────────────────────────────────────────────────────
# Balance classes so model doesn't ignore minority class
# ─────────────────────────────────────────────────────────────────────────────
def balance_classes(df, strategy="oversample"):
    counts = df["label"].value_counts()
    target = int(counts.max())

    balanced = []
    for label in df["label"].unique():
        subset = df[df["label"] == label]
        if len(subset) < target:
            subset = resample(subset, replace=True, n_samples=target, random_state=42)
        balanced.append(subset)

    result = pd.concat(balanced).sample(frac=1, random_state=42).reset_index(drop=True)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("\n=== Hinglish Hate Speech — Dataset Merger ===\n")
    print("Loading datasets...\n")

    loaders = [
        ("IIT-B Hinglish",       load_iitb),
        ("HASOC 2019",           load_hasoc),
        ("Kaggle Profanity",     load_kaggle_profanity),
        ("HatEval 2019",         load_hateval),
    ]

    for name, loader in loaders:
        print(f"[{name}]")
        try:
            df = loader()
            if df is not None and len(df) > 0:
                all_dfs.append(df)
        except Exception as e:
            print(f"  Error loading {name}: {e}")
        print()

    if not all_dfs:
        print("ERROR: No datasets loaded. Check your raw_data/ folder.")
        return

    # ── Merge ──────────────────────────────────────────────────────────────
    merged = pd.concat(all_dfs, ignore_index=True)
    print(f"After merge:       {len(merged):,} rows")

    # ── Clean ──────────────────────────────────────────────────────────────
    merged["text"] = merged["text"].apply(clean_text)
    merged = merged.dropna(subset=["text"])
    merged = merged.drop_duplicates(subset=["text"])
    print(f"After cleaning:    {len(merged):,} rows")
    print(f"Class distribution before balance:")
    for label, count in merged["label"].value_counts().sort_index().items():
        names = {0: "normal", 1: "offensive", 2: "hate"}
        print(f"  {label} ({names[label]}): {count:,}")

    # ── Balance ────────────────────────────────────────────────────────────
    balanced = balance_classes(merged)
    print(f"\nAfter balancing:   {len(balanced):,} rows")
    print(f"Class distribution after balance:")
    for label, count in balanced["label"].value_counts().sort_index().items():
        names = {0: "normal", 1: "offensive", 2: "hate"}
        print(f"  {label} ({names[label]}): {count:,}")

    # ── Save ───────────────────────────────────────────────────────────────
    balanced[["text", "label"]].to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"\nSaved to: {OUTPUT_PATH}")
    print(f"Total rows: {len(balanced):,}")

    # ── Preview ────────────────────────────────────────────────────────────
    print("\nSample rows:")
    print(balanced[["text", "label"]].sample(5, random_state=1).to_string(index=False))
    print("\nDone! Now run: python model/train.py")


if __name__ == "__main__":
    main()