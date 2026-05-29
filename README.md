# SafeStream — Real-time Hate Speech Moderator

A Chrome extension that detects hate speech and offensive language in Hinglish
(Hindi + English code-mixed text) across YouTube live chats in real-time.
Uses a custom fine-tuned multilingual BERT model — no external AI APIs.

---

## Project Structure

```
safestream/
├── model/
│   ├── train.py           # Fine-tune multilingual BERT
│   ├── export_onnx.py     # Export to ONNX for fast inference
│   └── requirements.txt
├── backend/
│   ├── main.py            # FastAPI server — loads ONNX, serves /predict
│   └── requirements.txt
└── extension/
    ├── manifest.json
    ├── content.js         # Observes chat DOM, batches, calls API
    ├── background.js      # Badge counter, stat reset on tab close
    └── popup/
        ├── popup.html
        └── popup.js
```

---

## Datasets Used

Four public datasets merged into one training corpus of **62,000+ samples**:

| Dataset | Source | Language | Labels |
|---|---|---|---|
| HASOC 2019 Hindi | hasocfire.github.io | Hindi / Hinglish | HOF / NOT + HATE / OFFN / PRFN |
| Davidson Hate Speech | github.com/t-davidson/hate-speech-and-offensive-language | English | hate / offensive / neither |
| Kaggle Code-Mixed Hinglish | kaggle.com/datasets/sharduldhekane/code-mixed-hinglish-hate-speech-detection-dataset | Hinglish | hate / offensive / normal |
| IIT-B Hinglish Offensive | github.com/pmathur5k10/Hinglish-Offensive-Text-Classification | Hinglish | offensive / not-offensive |

All datasets merged, cleaned, deduplicated, and class-balanced using the
`merge_datasets.py` script into `model/data/train.csv` with columns:
`text` (string), `label` (0=normal, 1=offensive, 2=hate)

---

## Step 1 — Prepare Dataset

```bash
# Download all 4 datasets and put them in raw_data/:
# raw_data/hasoc2019_hi_train.tsv
# raw_data/hateval2019_en_train.csv   (Davidson dataset)
# raw_data/hinglish_profanity_list.csv
# raw_data/iitb_hinglish.csv

pip install pandas scikit-learn
python merge_datasets.py
# Outputs: model/data/train.csv  (62,000+ balanced samples)
```

---

## Step 2 — Train the Model

Upload `model/data/train.csv` to Google Colab and run `train.py` there
(free T4 GPU — training takes ~30 minutes).

```bash
# On Google Colab:
pip install transformers datasets scikit-learn onnxruntime accelerate -q
python train.py
# Best model saved to ./saved_model/
```

Export to ONNX for fast CPU inference:
```bash
python export_onnx.py
# Creates saved_model/model.onnx
```

Download `saved_model/` back to your laptop when done.

---

## Step 3 — Run the Backend

```bash
cd backend
pip install fastapi uvicorn onnxruntime transformers numpy pydantic

# Copy your saved_model folder here
# saved_model/ should be inside backend/

python main.py
# Server runs at http://localhost:8000
# Test: curl http://localhost:8000/health  → {"status":"ok"}
```

---

## Step 4 — Load the Chrome Extension

1. Open Chrome → go to `chrome://extensions`
2. Enable **Developer mode** (top right toggle)
3. Click **Load unpacked**
4. Select the `extension/` folder
5. Pin SafeStream from the extensions bar

Open any YouTube live stream → chat messages will be blurred automatically.
Click any blurred message to reveal it.

---

## Supported Platforms

| Platform | Status |
|---|---|
| YouTube Live | ✅ Tested and working |
| Twitch | ⚠️ Code support added, not fully tested |
| Discord Web | ⚠️ Code support added, not fully tested |

---

## How It Works

```
YouTube Live Chat
        │
        ▼
  MutationObserver (content.js)
  watches YouTube's chat iframe for new message nodes
        │
        ├─── Keyword pre-filter (instant, no API call)
        │    Common Hinglish offensive words flagged immediately
        │
        └─── API batch (every 500ms, up to 30 messages)
                │
                ▼
        POST /predict → FastAPI backend (localhost:8000)
                │
                ▼
        ONNX Runtime runs mBERT inference
        (~50ms per batch, CPU only, no GPU needed)
                │
                ▼
        Results: normal / offensive / hate
                │
                ▼
        content.js applies action:
          blur → CSS filter:blur(6px), click to reveal
          flag → coloured badge appended to message
          hide → message element removed from DOM
                │
                ▼
        Stats saved to chrome.storage.sync
        Popup polls storage every 1 second → updates counters
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Model | bert-base-multilingual-cased (fine-tuned on 62K Hinglish samples) |
| Inference | ONNX Runtime (CPU, ~50ms/batch) |
| Backend | FastAPI + Uvicorn |
| Extension | Chrome Manifest V3 |
| Training | Google Colab (free T4 GPU) |
| Deployment | Railway / Render (free tier) |

---

## Contributing

PRs welcome — especially for:
- More Hinglish / regional language training data
- Firefox support (WebExtensions API)
- Support for more platforms (Twitch, Discord, Kick, Telegram Web)