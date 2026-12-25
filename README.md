# UPI Scam Message Detector

An explainable **Hinglish, Hindi (हिंदी), and English** scam/phishing message detector that predicts whether an SMS or WhatsApp message is **Safe**, **Suspicious** (*"Shak hai, dhyan se"*), or **Scam**, classifies the likely scam category (`kyc`, `lottery`, `job`, `loan`, `electricity`, `refund`, `otp`, `other`), highlights risky spans, and explains **why** using both ML feature contributions and transparent safety rules.

**Live Demo:** https://ujjwal-painuly.github.io/upi-scam-detector/ *(runs the exact exported TF-IDF + Logistic Regression model privately in your browser — messages never leave your device)*

---

## Architecture

```mermaid
flowchart LR
    U["User pastes message<br/>(Hinglish / Hindi / English)"] --> C["Shared Cleaner<br/>(src/clean.py)<br/>zero-width, 0TP→otp,<br/>&lt;URL&gt;, &lt;PHONE&gt;, &lt;AMOUNT&gt;"]
    C --> F["Features<br/>Word(1-2) + Char-WB(3-5) TF-IDF<br/>+ 20 Negation-Aware Signals<br/>(Aho-Corasick scan)"]
    F --> M["Logistic Regression<br/>Calibrated 3-Zone Score<br/>(val-tuned thresholds)"]
    M --> R["Rules Layer<br/>Collect-PIN, APK, Obfuscation,<br/>Negation-Attack Guard"]
    R --> E["Explainer<br/>Size-5 Min-Heap O(N log 5)<br/>+ Highlights + Advice<br/>(1930 / cybercrime.gov.in / Chakshu)"]
    E --> O["FastAPI Backend (/predict)<br/>& Static GitHub Pages UI"]
```

## Key Features

- **Multilingual & Code-Mixed**: Handles English, Romanized Hinglish (`"bijli aaj raat kat jayegi"`), and Hindi Devanagari script (`"कृपया अपना OTP किसी को न बताएं"`).
- **Negation-Aware & Hardened**: Legitimate bank alerts and warnings (*"OTP kisi ko mat batana"*, *"Do NOT share OTP"*) are **not** falsely flagged — while negation attacks (a phishing link with *"Do not share OTP"* appended) are still caught.
- **Adversarial Normalization (Level D)**: Strips zero-width Unicode (`U+200B`/`U+200C`), collapses repeated letters (`jaldiiii` → `jaldii`), and decodes obfuscations (`0TP`, `O T P`, `K.Y.C`, `P1N`, `U.P.I`).
- **Two-Stage Scam Type Classification**: Separates Scam vs Safe first, then classifies the scam type (`kyc`, `electricity`, `lottery`, `job`, `loan`, `refund`, `otp`, `other`) evaluated with **Macro F1**.
- **DSA in Production Code**:
  - **Aho-Corasick automaton** (`src/keywords.py`): Trie + BFS failure links for single-pass multi-pattern scanning in `O(N + M + Z)`.
  - **Fixed-size Min-Heap** (`src/explain.py` & `web/model_engine.js`): extracts top-5 contributing features in `O(N log 5)` without sorting the vocabulary.
- **Exact Python ↔ JavaScript Parity**: `src/export_web_model.py` exports exact weights to `web/model.json`, and `node tests/test_js_parity.mjs` asserts numerical parity against Python on every test fixture.
- **Phase 4 Ready (Transformer)**: Includes [`notebooks/muril_finetuning_colab.ipynb`](notebooks/muril_finetuning_colab.ipynb) and [`src/train_muril.py`](src/train_muril.py) to fine-tune `google/muril-base-cased` on the exact same split for fair comparison.

## Data Sources & Honest Notes

- **UCI SMS Spam Collection** (5,574 English SMS, CC BY 4.0) — fetched by `src/download_data.py`.
- **bolewara/hinglish-scam-text-dataset** (~3,787 English + 63 Hinglish rows, CC BY 4.0) — deduplicated against UCI before splitting.
- **`data/curated/indian_upi_messages.csv`** (340 **synthetic** Hinglish/Hindi/English Indian UPI messages, strictly tagged `is_synthetic=true`).
- **`data/curated/adversarial_cases.csv`** (24 standalone Level-D evaluation cases, **never trained on**).

See [`docs/DATA_NOTES.md`](docs/DATA_NOTES.md) for labeling rules, schema, citations, leakage prevention (`StratifiedGroupKFold` on `template_id`), and known limitations.

## Model Comparison (Held-Out Test Set)

> *Metrics table and plots are generated automatically by GitHub Actions (`.github/workflows/train-and-deploy.yml`) from the real dataset run — see [`docs/metrics/metrics.json`](docs/metrics/metrics.json) and [`docs/metrics/error_analysis.md`](docs/metrics/error_analysis.md).*

| Model | Precision | Recall | F1 | PR-AUC | Notes |
|---|---|---|---|---|---|
| Dummy (Always Safe) | *pending CI run* | *0.000* | *0.000* | — | Proves why accuracy alone misleads |
| Word TF-IDF + Naive Bayes | *pending CI run* | — | — | — | Fast probabilistic baseline |
| Word TF-IDF + Logistic Regression | *pending CI run* | — | — | — | Linear word baseline |
| Word+Char (3–5) TF-IDF + LR | *pending CI run* | — | — | — | Captures Hinglish spelling drift |
| Word+Char TF-IDF + Signals + LR | *pending CI run* | — | — | — | Primary ML model (pure ML) |
| Hybrid ML + Rules | *pending CI run* | — | — | — | Deployed decision layer |

## API Endpoints (FastAPI)

- `GET /health` — server health, model version, and validation-tuned thresholds.
- `POST /predict` — `{ "text": "..." }` → `{ label, zone, score, ml_score, rule_delta, scam_type, scam_type_confidence, reasons[], signals, highlights[], advice[], disclaimer }`.
- `POST /feedback` — opt-in masked feedback (`consent: true` required). PII is masked before acknowledgment; feedback is **never** used for blind auto-training.

## Run Locally

```bash
git clone https://github.com/ujjwal-painuly/upi-scam-detector.git
cd upi-scam-detector

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

# 1. Fetch public datasets & build leakage-free 70/15/15 splits
python -m src.download_data
python -m src.prepare_data

# 2. Train all models, generate metrics/plots & export web/model.json
python -m src.train
python -m src.export_web_model

# 3. Verify Python + JS parity & lint
ruff check src api tests
pytest -v
node tests/test_js_parity.mjs

# 4. Run FastAPI server (serves API + UI on http://localhost:8000)
uvicorn api.main:app --reload
```

Or run with Docker:

```bash
docker build -t upi-scam-detector .
docker run -p 8000:8000 upi-scam-detector
```

## Security & Privacy

- Raw user messages are **never logged** by FastAPI (`api/main.py`) and never leave the browser in the GitHub Pages live demo.
- Messages containing links are **never fetched or opened** by the server.
- Empty and oversized (`>2,000` characters) inputs are rejected cleanly.
- Sliding-window per-IP rate limiting (`429 Too Many Requests`) + strict security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- Feedback requires explicit opt-in consent, masks URLs/emails/phones/4–12 digit numbers, and never auto-trains.

## Emergency Reporting (India)

- **Money already lost?** Call **1930** immediately or file a complaint at https://cybercrime.gov.in/
- **Suspicious SMS/Call/WhatsApp?** Report on **Chakshu** — https://sancharsaathi.gov.in/sfc/
- Remember: **UPI PIN is only for sending money, never for receiving it.**

## License

MIT License — see [`LICENSE`](LICENSE).

## Interview Study Notes

See [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md) for worked TF-IDF / Precision-Recall math, DSA complexity proofs, and answers to the 8 system-design & ML interview questions.
