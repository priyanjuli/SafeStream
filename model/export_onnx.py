"""
Export fine-tuned BERT to ONNX format for fast CPU inference.
Run this after train.py completes.
"""

import torch
import json
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_DIR  = "./saved_model"
ONNX_PATH  = "./saved_model/model.onnx"
MAX_LEN    = 128


def export_to_onnx():
    print("Loading model...")
    tokenizer = BertTokenizer.from_pretrained(MODEL_DIR)
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR)
    model.eval()

    dummy_input = tokenizer(
        "yaar tu bilkul bakwaas hai",
        return_tensors="pt",
        padding="max_length",
        max_length=MAX_LEN,
        truncation=True
    )

    print("Exporting to ONNX...")
    torch.onnx.export(
        model,
        (dummy_input["input_ids"], dummy_input["attention_mask"]),
        ONNX_PATH,
        input_names=["input_ids", "attention_mask"],
        output_names=["logits"],
        dynamic_axes={
            "input_ids":      {0: "batch_size"},
            "attention_mask": {0: "batch_size"},
            "logits":         {0: "batch_size"}
        },
        opset_version=14,
        do_constant_folding=True
    )
    print(f"ONNX model saved to {ONNX_PATH}")

    # Quick test
    import onnxruntime as ort
    import numpy as np

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    outputs = session.run(
        ["logits"],
        {
            "input_ids":      dummy_input["input_ids"].numpy(),
            "attention_mask": dummy_input["attention_mask"].numpy()
        }
    )
    logits = outputs[0]
    pred = int(np.argmax(logits, axis=1)[0])
    with open(f"{MODEL_DIR}/label_map.json") as f:
        label_map = json.load(f)
    print(f"Test prediction: '{label_map[str(pred)]}' — ONNX export successful!")


if __name__ == "__main__":
    export_to_onnx()
