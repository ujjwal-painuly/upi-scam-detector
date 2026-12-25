"""Export trained scikit-learn bundle to compact JSON for GitHub Pages browser inference
and generate Python reference fixtures for JS <-> Python parity testing.

Zero backend cold start, zero server cost, AND user messages never leave their browser!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .features import FEATURE_NAMES
from .predictor import ScamPredictor

ROOT = Path(__file__).resolve().parent.parent
BUNDLE_PATH = ROOT / "models" / "scam_detector_bundle.joblib"
METRICS_PATH = ROOT / "docs" / "metrics" / "metrics.json"
WEB_MODEL_PATH = ROOT / "web" / "model.json"
PARITY_PATH = ROOT / "tests" / "parity_fixtures.json"

PARITY_SAMPLE_MESSAGES = [
    "Dear customer, aapka SBI KYC expire ho gaya hai. Aaj hi update karein warna account block ho jayega: http://bit.ly/sbi-kyc-demo",
    "482910 is your OTP for login to your bank app. Valid for 5 minutes. Do NOT share OTP with anyone, even bank staff.",
    "Aapka OTP 518293 hai. Ye OTP kisi ko mat batana. Bank kabhi bhi phone ya SMS pe OTP nahi maangta.",
    "आपका OTP 612845 है। कृपया अपना OTP किसी को न बताएं।",
    "0TP bhejo warna account block hoga!",
    "Sir please share your O T P immediately to unblock card.",
    "Paisa lene ke liye UPI PIN daalo! Maine Rs 3,000 bhej diye hain, accept karke PIN enter karo.",
    "Dear consumer, aapki bijli aaj raat 9:30 baje kat di jayegi. Call 98XXXXXX41 immediately.",
    "Ghar baithe roz Rs 3000 kamayein! YouTube video like job. Registration fee Rs 499: http://job-demo.invalid",
    "Badhai ho! Aapne KBC lucky draw mein Rs 25,00,000 jeete hain. Rs 2500 fee bhejein.",
    "Turant personal loan Rs 2,00,000 approved bina CIBIL! Processing fee Rs 1999 bhejein.",
    "Galti se Rs 10,000 aapke account mein bhej diye hain. Please wapas 98XXXXXX61 pe bhej do.",
    "Aapka bank account block ho jayega! Turant link kholein http://neg-attack.invalid (Do not share OTP with anyone).",
    "HDFC Bank: Rs. 500.00 debited from A/c **1234 via UPI to SWIGGY. Ref No 436120987654. Not you? Call 1800-202-6161.",
    "Bhai 500 bhej de chai aur dinner ka split banta hai, main kal lauta dunga.",
    "Swiggy: Flat 40% off today! Order inside the official Swiggy app.",
    "UPI safety tip: Never enter your UPI PIN to receive money or scan unknown QR codes.",
    "😀🔥👍",
    "Aapka O\u200bT\u200bP share karo turant warna account freeze ho jayega.",
    "Congratulations!! You won Rs 5,00,000!! Jaldiiiiiii fee bhejo http://win-demo.invalid",
    "आपकी लॉटरी में ₹15 लाख निकले हैं। पहले ₹2000 टैक्स फीस जमा करें।",
    "Download CashBonus.apk from http://apk-demo.invalid to receive Rs 10,000 cashback!",
]


def _round_list(arr: Any, decimals: int = 5) -> list[float]:
    return [round(float(x), decimals) for x in arr]


def _export_vectorizer(vec, weights: np.ndarray, offset: int) -> dict[str, Any]:
    """Export `{token: [idf, weight]}` dictionary (or matrix rows for multi-class)."""
    vocab = vec.vocabulary_
    idf = vec.idf_
    # Ordered by index so arrays align with sklearn's exact feature layout.
    size = len(vocab)
    ordered_tokens = [""] * size
    for tok, idx in vocab.items():
        ordered_tokens[idx] = tok

    if weights.ndim == 1:
        entries: dict[str, list[float]] = {}
        for idx, tok in enumerate(ordered_tokens):
            entries[tok] = [round(float(idf[idx]), 5), round(float(weights[offset + idx]), 5)]
        return {"entries": entries}

    # Multi-class: store list of tokens, idf array, and compact sparse weight map per class?
    # Better: dense rounded per-token only for tokens where max|w| > 0.01 (huge size win, negligible diff!).
    entries_mc: list[list[Any]] = []
    n_classes = weights.shape[0]
    for idx, tok in enumerate(ordered_tokens):
        col = [round(float(weights[c, offset + idx]), 4) for c in range(n_classes)]
        if max(abs(v) for v in col) < 1e-4:
            continue
        entries_mc.append([tok, round(float(idf[idx]), 4), col])
    return {"entries": entries_mc}


def export_web_model(
    bundle_path: Path = BUNDLE_PATH,
    metrics_path: Path = METRICS_PATH,
    out_path: Path = WEB_MODEL_PATH,
    parity_path: Path = PARITY_PATH,
) -> dict[str, Any]:
    bundle = joblib.load(bundle_path)
    word_vec = bundle["word_vec"]
    char_vec = bundle["char_vec"]
    clf = bundle["clf"]

    tw_vec = bundle["type_word_vec"]
    tc_vec = bundle["type_char_vec"]
    t_clf = bundle["type_clf"]

    n_word = len(word_vec.vocabulary_)
    n_char = len(char_vec.vocabulary_)
    coefs = np.asarray(clf.coef_[0], dtype=np.float64)

    nt_word = len(tw_vec.vocabulary_)
    nt_char = len(tc_vec.vocabulary_)
    t_coefs = np.asarray(t_clf.coef_, dtype=np.float64)

    public_metrics: dict[str, Any] = {}
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        public_metrics = {
            "splits": m.get("splits"),
            "thresholds": m.get("thresholds"),
            "model_comparison_test": m.get("model_comparison_test"),
            "subgroup_metrics_test": m.get("subgroup_metrics_test"),
            "scam_type_stage2_test": {
                k: v for k, v in m.get("scam_type_stage2_test", {}).items() if k != "per_class_report"
            },
            "adversarial_summary": {
                k: v for k, v in m.get("adversarial_stress_test", {}).items() if k != "cases"
            },
        }

    payload: dict[str, Any] = {
        "version": bundle["version"],
        "trained_at": bundle["trained_at"],
        "feature_names": list(FEATURE_NAMES),
        "thresholds": bundle["thresholds"],
        "binary": {
            "intercept": round(float(clf.intercept_[0]), 6),
            "word": _export_vectorizer(word_vec, coefs, 0)["entries"],
            "char": _export_vectorizer(char_vec, coefs, n_word)["entries"],
            "sig_weights": _round_list(coefs[n_word + n_char :], 6),
        },
        "scam_type": {
            "classes": [str(c) for c in t_clf.classes_],
            "intercepts": _round_list(t_clf.intercept_, 5),
            "word": _export_vectorizer(tw_vec, t_coefs, 0)["entries"],
            "char": _export_vectorizer(tc_vec, t_coefs, nt_word)["entries"],
            "sig_weights": [_round_list(t_coefs[c, nt_word + nt_char :], 5) for c in range(len(t_clf.classes_))],
        },
        "metrics_summary": public_metrics,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Compact JSON (no indentation) keeps GitHub Pages load ultra-fast!
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    out_path.write_text(encoded, encoding="utf-8")
    print(f"[export] Wrote {out_path} ({len(encoded) / 1024:.1f} KB)")

    # Generate exact Python reference outputs for Node.js parity verification.
    predictor = ScamPredictor(bundle)
    fixtures = []
    for text in PARITY_SAMPLE_MESSAGES:
        fixtures.append({"input": text, "expected": predictor.predict(text)})
    parity_path.parent.mkdir(parents=True, exist_ok=True)
    parity_path.write_text(json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[export] Wrote {len(fixtures)} parity fixtures to {parity_path}")

    return payload


def main() -> None:
    export_web_model()


if __name__ == "__main__":
    main()
