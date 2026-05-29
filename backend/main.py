"""
Hinglish Hate Speech - FastAPI Backend
Loads ONNX model for fast CPU inference. No external AI APIs.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import onnxruntime as ort
import numpy as np
from transformers import BertTokenizer
import json
import os
import re
import unicodedata
from typing import List

app = FastAPI(title="Hinglish Hate Speech API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this to your extension ID in production
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

MODEL_DIR = os.getenv("MODEL_DIR", "./saved_model")
MAX_LEN   = 128

# ── Load model once at startup ─────────────────────────────────────────────────
print("Loading tokenizer...")
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)

print("Loading ONNX model...")
session = ort.InferenceSession(
    os.path.join(MODEL_DIR, "model.onnx"),
    providers=["CPUExecutionProvider"]
)

with open(os.path.join(MODEL_DIR, "label_map.json")) as f:
    label_map = json.load(f)   # {"0": "normal", "1": "offensive", "2": "hate"}

print("Model ready.")


# ── Text preprocessing ─────────────────────────────────────────────────────────
def preprocess(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"http\S+|www\.\S+", "", text)          # remove URLs
    text = re.sub(r"@\w+", "@user", text)                 # anonymise mentions
    text = re.sub(r"[^\w\s\u0900-\u097F!?,.]", " ", text) # keep Hindi + basic punct
    text = re.sub(r"\s+", " ", text).strip()
    return text


def predict_batch(texts: List[str]):
    clean = [preprocess(t) for t in texts]
    enc = tokenizer(
        clean,
        padding="max_length",
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="np"
    )
    logits = session.run(
        ["logits"],
        {
            "input_ids":      enc["input_ids"].astype(np.int64),
            "attention_mask": enc["attention_mask"].astype(np.int64)
        }
    )[0]

    probs     = softmax(logits)
    pred_idxs = np.argmax(probs, axis=1)

    results = []
    for i, idx in enumerate(pred_idxs):
        label = label_map[str(idx)]
        results.append({
            "label":      label,
            "confidence": round(float(probs[i][idx]), 4),
            "scores": {
                label_map[str(j)]: round(float(probs[i][j]), 4)
                for j in range(len(label_map))
            },
            "flagged": label in ("offensive", "hate")
        })
    return results


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


# ── Request / Response schemas ─────────────────────────────────────────────────
class PredictRequest(BaseModel):
    texts: List[str]

class MessageResult(BaseModel):
    label:      str
    confidence: float
    scores:     dict
    flagged:    bool

class PredictResponse(BaseModel):
    results: List[MessageResult]


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if not req.texts:
        raise HTTPException(status_code=400, detail="texts list is empty")
    if len(req.texts) > 50:
        raise HTTPException(status_code=400, detail="Max 50 texts per request")

    results = predict_batch(req.texts)
    return {"results": results}


@app.get("/health")
def health():
    return {"status": "ok", "model": "hinglish-bert-onnx"}


# ── Run locally ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
