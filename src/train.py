"""Train, tune, evaluate, and compare all classical models on identical leakage-free splits.

Models benchmarked side-by-side:
1. DummyClassifier (always Safe)        -> proves why accuracy alone misleads
2. Word TF-IDF + MultinomialNB          -> classic fast probabilistic baseline
3. Word TF-IDF + Logistic Regression    -> explainable linear baseline
4. Word+Char (3-5) TF-IDF + LR          -> captures Hinglish spelling variations
5. Word+Char TF-IDF + Signals + LR      -> final hybrid ML model (primary)
6. Hybrid ML + Rules layer              -> final production decision score

Stage-2 model:
- Multi-class Scam Type classifier (`kyc`, `lottery`, `job`, `loan`, `electricity`,
  `refund`, `otp`, `other`) evaluated with Macro F1 so minority classes aren't hidden.

Important ML hygiene:
- Vectorizers are ALWAYS fit on `train` split ONLY.
- 3-zone thresholds (Safe / Suspicious / Scam) are tuned on `val` split ONLY.
- `test` split is evaluated ONCE at the end.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline

from .clean import clean_text
from .evaluate import (
    compute_binary_metrics,
    generate_error_analysis_md,
    save_confusion_matrix_plot,
    save_pr_curve_plot,
    tune_thresholds_on_val,
)
from .explain import apply_rules_layer, top_k_contributors
from .features import FEATURE_NAMES, extract_signals
from .pipeline_components import (
    CleanTextTransformer,
    SignalFeatureTransformer,
    char_wb_analyzer,
    word_tokenizer,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = ROOT / "data" / "processed" / "dataset.csv"
ADV_CSV = ROOT / "data" / "curated" / "adversarial_cases.csv"
MODELS_DIR = ROOT / "models"
METRICS_DIR = ROOT / "docs" / "metrics"


def _build_word_vectorizer(max_features: int = 4500, min_df: int = 2) -> TfidfVectorizer:
    return TfidfVectorizer(
        tokenizer=word_tokenizer,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
    )


def _build_char_vectorizer(max_features: int = 6500, min_df: int = 3) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer=char_wb_analyzer,
        lowercase=False,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=True,
        smooth_idf=True,
        norm="l2",
    )


def _apply_rules_batch(texts: list[str], ml_probs: np.ndarray) -> np.ndarray:
    adjusted = np.empty_like(ml_probs, dtype=np.float64)
    for idx, text in enumerate(texts):
        cleaned = clean_text(text)
        sig = extract_signals(cleaned)
        rule_adj = apply_rules_layer(cleaned, sig)
        adjusted[idx] = float(np.clip(ml_probs[idx] + rule_adj.delta, 0.0, 0.99))
    return adjusted


def _extract_top_weighted_words(
    word_vec: TfidfVectorizer,
    char_vec: TfidfVectorizer,
    clf: LogisticRegression,
    top_n: int = 15,
) -> dict[str, list[dict[str, Any]]]:
    names: list[str] = []
    names.extend([f"word:{t}" for t in word_vec.get_feature_names_out()])
    names.extend([f"char:{t}" for t in char_vec.get_feature_names_out()])
    names.extend([f"sig:{t}" for t in FEATURE_NAMES])
    coefs = clf.coef_[0]
    pairs = [(names[i], float(coefs[i])) for i in range(len(names))]
    top_scam = top_k_contributors(pairs, k=top_n, positive=True)
    top_safe = top_k_contributors(pairs, k=top_n, positive=False)
    return {
        "top_scam_features": [{"feature": f, "weight": round(w, 4)} for f, w in top_scam],
        "top_safe_features": [{"feature": f, "weight": round(w, 4)} for f, w in top_safe],
    }


def _evaluate_adversarial(
    adv_path: Path,
    predict_ml_fn,
    threshold: float,
) -> dict[str, Any]:
    if not adv_path.exists():
        return {"available": False}
    adv_df = pd.read_csv(adv_path)
    texts = adv_df["text"].astype(str).tolist()
    y_true = adv_df["expected_label"].astype(int).to_numpy()
    ml_probs = predict_ml_fn(texts)
    hybrid_probs = _apply_rules_batch(texts, ml_probs)

    results = []
    correct_ml = 0
    correct_hybrid = 0
    for i, row in enumerate(adv_df.itertuples(index=False)):
        p_ml = float(ml_probs[i])
        p_hy = float(hybrid_probs[i])
        pred_ml = int(p_ml >= threshold)
        pred_hy = int(p_hy >= threshold)
        correct_ml += int(pred_ml == row.expected_label)
        correct_hybrid += int(pred_hy == row.expected_label)
        results.append(
            {
                "id": row.id,
                "category": row.expected_category,
                "expected_label": int(row.expected_label),
                "ml_prob": round(p_ml, 4),
                "hybrid_prob": round(p_hy, 4),
                "ml_correct": pred_ml == int(row.expected_label),
                "hybrid_correct": pred_hy == int(row.expected_label),
                "note": row.note,
            }
        )
    return {
        "available": True,
        "total_cases": len(adv_df),
        "ml_passed": correct_ml,
        "hybrid_passed": correct_hybrid,
        "threshold_used": threshold,
        "cases": results,
    }


def train_all(
    data_csv: Path = DATA_CSV,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    if not data_csv.exists():
        raise FileNotFoundError(
            f"{data_csv} not found. Run `python -m src.prepare_data` first."
        )

    df = pd.read_csv(data_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    X_train_raw = train_df["text"].astype(str).tolist()
    y_train = train_df["label"].astype(int).to_numpy()
    X_val_raw = val_df["text"].astype(str).tolist()
    y_val = val_df["label"].astype(int).to_numpy()
    X_test_raw = test_df["text"].astype(str).tolist()
    y_test = test_df["label"].astype(int).to_numpy()

    print(
        f"[train] Split sizes -> train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )

    # 1. Dummy ("always safe") baseline — shows why accuracy alone is misleading.
    dummy_pipe = Pipeline([("clf", DummyClassifier(strategy="constant", constant=0))])
    dummy_pipe.fit(X_train_raw, y_train)
    dummy_test_probs = np.zeros(len(y_test), dtype=np.float64)

    # 2. Word TF-IDF + Multinomial Naive Bayes.
    nb_pipe = Pipeline(
        [
            ("clean", CleanTextTransformer()),
            ("tfidf", _build_word_vectorizer(max_features=4500, min_df=2)),
            ("clf", MultinomialNB(alpha=0.5)),
        ]
    )
    nb_pipe.fit(X_train_raw, y_train)
    nb_val_probs = nb_pipe.predict_proba(X_val_raw)[:, 1]
    nb_test_probs = nb_pipe.predict_proba(X_test_raw)[:, 1]

    # 3. Word TF-IDF + Logistic Regression (baseline linear model).
    word_lr_pipe = Pipeline(
        [
            ("clean", CleanTextTransformer()),
            ("tfidf", _build_word_vectorizer(max_features=4500, min_df=2)),
            ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    word_lr_pipe.fit(X_train_raw, y_train)
    word_lr_val_probs = word_lr_pipe.predict_proba(X_val_raw)[:, 1]
    word_lr_test_probs = word_lr_pipe.predict_proba(X_test_raw)[:, 1]

    # 4. Word + Char (3..5) TF-IDF + Logistic Regression.
    wc_lr_pipe = Pipeline(
        [
            ("clean", CleanTextTransformer()),
            (
                "features",
                FeatureUnion(
                    [
                        ("word", _build_word_vectorizer(max_features=4500, min_df=2)),
                        ("char", _build_char_vectorizer(max_features=6500, min_df=3)),
                    ]
                ),
            ),
            ("clf", LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)),
        ]
    )
    wc_lr_pipe.fit(X_train_raw, y_train)
    wc_lr_val_probs = wc_lr_pipe.predict_proba(X_val_raw)[:, 1]
    wc_lr_test_probs = wc_lr_pipe.predict_proba(X_test_raw)[:, 1]

    # 5. Primary Hybrid Model: Word TF-IDF + Char (3..5) TF-IDF + 20 Signals + Logistic Regression.
    # Fit vectorizers explicitly on TRAIN ONLY so exporting exact JSON weights is trivial.
    X_train_clean = [clean_text(t).cleaned for t in X_train_raw]
    X_val_clean = [clean_text(t).cleaned for t in X_val_raw]
    X_test_clean = [clean_text(t).cleaned for t in X_test_raw]

    word_vec = _build_word_vectorizer(max_features=4500, min_df=2)
    char_vec = _build_char_vectorizer(max_features=6500, min_df=3)
    sig_tf = SignalFeatureTransformer()

    Xw_tr = word_vec.fit_transform(X_train_clean)
    Xc_tr = char_vec.fit_transform(X_train_clean)
    Xs_tr = csr_matrix(sig_tf.fit_transform(X_train_raw))
    X_tr = hstack([Xw_tr, Xc_tr, Xs_tr], format="csr")

    Xw_va = word_vec.transform(X_val_clean)
    Xc_va = char_vec.transform(X_val_clean)
    Xs_va = csr_matrix(sig_tf.transform(X_val_raw))
    X_va = hstack([Xw_va, Xc_va, Xs_va], format="csr")

    Xw_te = word_vec.transform(X_test_clean)
    Xc_te = char_vec.transform(X_test_clean)
    Xs_te = csr_matrix(sig_tf.transform(X_test_raw))
    X_te = hstack([Xw_te, Xc_te, Xs_te], format="csr")

    primary_clf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
    primary_clf.fit(X_tr, y_train)

    primary_val_probs = primary_clf.predict_proba(X_va)[:, 1]
    primary_test_probs = primary_clf.predict_proba(X_te)[:, 1]

    # Validation-only threshold tuning for 3 zones.
    thresholds = tune_thresholds_on_val(y_val, primary_val_probs)
    scam_t = thresholds["scam_threshold"]
    susp_t = thresholds["suspicious_threshold"]
    print(f"[train] Tuned thresholds on VAL -> suspicious={susp_t}, scam={scam_t}")

    # Rules layer on top of primary ML probabilities (evaluated transparently side-by-side).
    hybrid_rules_val_probs = _apply_rules_batch(X_val_raw, primary_val_probs)
    hybrid_rules_test_probs = _apply_rules_batch(X_test_raw, primary_test_probs)

    # Compare all models on the held-out TEST split (evaluated ONCE!).
    # Note: NB / Word LR / WC LR use default 0.50 (or tuned on val if helpful — we tune each fairly on val).
    nb_t = tune_thresholds_on_val(y_val, nb_val_probs)["scam_threshold"]
    word_lr_t = tune_thresholds_on_val(y_val, word_lr_val_probs)["scam_threshold"]
    wc_lr_t = tune_thresholds_on_val(y_val, wc_lr_val_probs)["scam_threshold"]
    rules_t = tune_thresholds_on_val(y_val, hybrid_rules_val_probs)["scam_threshold"]

    comparison = {
        "dummy_always_safe": compute_binary_metrics(y_test, dummy_test_probs, threshold=0.5),
        "word_tfidf_nb": compute_binary_metrics(y_test, nb_test_probs, threshold=nb_t),
        "word_tfidf_lr": compute_binary_metrics(y_test, word_lr_test_probs, threshold=word_lr_t),
        "word_char_tfidf_lr": compute_binary_metrics(y_test, wc_lr_test_probs, threshold=wc_lr_t),
        "word_char_signals_lr": compute_binary_metrics(y_test, primary_test_probs, threshold=scam_t),
        "word_char_signals_lr_plus_rules": compute_binary_metrics(y_test, hybrid_rules_test_probs, threshold=scam_t),
        "word_char_signals_lr_plus_rules_val_tuned": compute_binary_metrics(y_test, hybrid_rules_test_probs, threshold=rules_t),
    }

    # Honest subgroup breakdown (real public SMS vs unseen-template curated Indian UPI).
    real_mask = (~test_df["is_synthetic"].astype(bool)).to_numpy()
    curated_mask = test_df["is_synthetic"].astype(bool).to_numpy()
    subgroup_metrics: dict[str, Any] = {}
    if real_mask.any() and len(np.unique(y_test[real_mask])) > 1:
        subgroup_metrics["real_public_only_ml"] = compute_binary_metrics(
            y_test[real_mask], primary_test_probs[real_mask], threshold=scam_t
        )
        subgroup_metrics["real_public_only_ml_plus_rules"] = compute_binary_metrics(
            y_test[real_mask], hybrid_rules_test_probs[real_mask], threshold=scam_t
        )
    if curated_mask.any() and len(np.unique(y_test[curated_mask])) > 1:
        subgroup_metrics["curated_indian_upi_ml"] = compute_binary_metrics(
            y_test[curated_mask], primary_test_probs[curated_mask], threshold=scam_t
        )
        subgroup_metrics["curated_indian_upi_ml_plus_rules"] = compute_binary_metrics(
            y_test[curated_mask], hybrid_rules_test_probs[curated_mask], threshold=scam_t
        )

    # Stage-2 Scam Type multi-class classifier (scam rows ONLY).
    # Evaluated with Macro F1 so small categories aren't masked by large ones.
    tr_scam = train_df[train_df["label"] == 1].reset_index(drop=True)
    va_scam = val_df[val_df["label"] == 1].reset_index(drop=True)
    te_scam = test_df[test_df["label"] == 1].reset_index(drop=True)

    type_word_vec = _build_word_vectorizer(max_features=2000, min_df=2)
    type_char_vec = _build_char_vectorizer(max_features=2500, min_df=3)
    Xtw_tr = type_word_vec.fit_transform([clean_text(t).cleaned for t in tr_scam["text"].astype(str)])
    Xtc_tr = type_char_vec.fit_transform([clean_text(t).cleaned for t in tr_scam["text"].astype(str)])
    Xts_tr = csr_matrix(sig_tf.transform(tr_scam["text"].astype(str).tolist()))
    Xt_tr = hstack([Xtw_tr, Xtc_tr, Xts_tr], format="csr")
    yt_tr = tr_scam["scam_type"].astype(str).to_numpy()

    type_clf = LogisticRegression(C=3.0, class_weight="balanced", max_iter=1000, random_state=42)
    type_clf.fit(Xt_tr, yt_tr)

    Xtw_te = type_word_vec.transform([clean_text(t).cleaned for t in te_scam["text"].astype(str)])
    Xtc_te = type_char_vec.transform([clean_text(t).cleaned for t in te_scam["text"].astype(str)])
    Xts_te = csr_matrix(sig_tf.transform(te_scam["text"].astype(str).tolist()))
    Xt_te = hstack([Xtw_te, Xtc_te, Xts_te], format="csr")
    yt_te = te_scam["scam_type"].astype(str).to_numpy()
    yt_pred = type_clf.predict(Xt_te)

    # Curated-only Stage-2 macro F1 (human-labeled types without weak public heuristics).
    curated_scam_mask = te_scam["is_synthetic"].astype(bool).to_numpy()
    scam_type_metrics: dict[str, Any] = {
        "classes": [str(c) for c in type_clf.classes_],
        "test_scam_support": int(len(te_scam)),
        "macro_f1_all_scam": round(float(f1_score(yt_te, yt_pred, average="macro", zero_division=0)), 4),
        "weighted_f1_all_scam": round(float(f1_score(yt_te, yt_pred, average="weighted", zero_division=0)), 4),
        "per_class_report": classification_report(yt_te, yt_pred, output_dict=True, zero_division=0),
    }
    if curated_scam_mask.any():
        scam_type_metrics["curated_scam_support"] = int(curated_scam_mask.sum())
        scam_type_metrics["macro_f1_curated_only"] = round(
            float(f1_score(yt_te[curated_scam_mask], yt_pred[curated_scam_mask], average="macro", zero_division=0)),
            4,
        )

    # Helper for adversarial test evaluation using the primary model.
    def _predict_ml_primary(texts: list[str]) -> np.ndarray:
        cleaned_list = [clean_text(t).cleaned for t in texts]
        mat = hstack(
            [
                word_vec.transform(cleaned_list),
                char_vec.transform(cleaned_list),
                csr_matrix(sig_tf.transform(texts)),
            ],
            format="csr",
        )
        return primary_clf.predict_proba(mat)[:, 1]

    adversarial_eval = _evaluate_adversarial(ADV_CSV, _predict_ml_primary, scam_t)

    # Save trained artifacts (gitignored binary bundle).
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "word_vec": word_vec,
        "char_vec": char_vec,
        "clf": primary_clf,
        "type_word_vec": type_word_vec,
        "type_char_vec": type_char_vec,
        "type_clf": type_clf,
        "thresholds": thresholds,
        "feature_names": list(FEATURE_NAMES),
    }
    bundle_path = models_dir / "scam_detector_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    print(f"[train] Saved model bundle to {bundle_path}")

    # Save metrics, plots, top weights, and error analysis under docs/metrics/ (committed!).
    metrics_dir.mkdir(parents=True, exist_ok=True)
    save_confusion_matrix_plot(
        y_test,
        (hybrid_rules_test_probs >= scam_t).astype(int),
        metrics_dir / "confusion_matrix.png",
        title="Test Confusion Matrix (Hybrid ML + Rules)",
    )
    save_confusion_matrix_plot(
        y_test,
        (primary_test_probs >= scam_t).astype(int),
        metrics_dir / "confusion_matrix_ml_only.png",
        title="Test Confusion Matrix (Pure ML: Word+Char TF-IDF + Signals + LR)",
    )
    save_pr_curve_plot(
        {
            "Word TF-IDF + NB": (y_test, nb_test_probs),
            "Word TF-IDF + LR": (y_test, word_lr_test_probs),
            "Word+Char TF-IDF + LR": (y_test, wc_lr_test_probs),
            "Word+Char+Signals + LR": (y_test, primary_test_probs),
            "Hybrid ML + Rules": (y_test, hybrid_rules_test_probs),
        },
        metrics_dir / "pr_curve.png",
    )

    top_features = _extract_top_weighted_words(word_vec, char_vec, primary_clf, top_n=20)
    (metrics_dir / "top_features.json").write_text(
        json.dumps(top_features, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    err_count = generate_error_analysis_md(
        test_df,
        primary_test_probs,
        scam_t,
        metrics_dir / "error_analysis.md",
        limit=20,
    )

    # Load dataset stats if available.
    stats_path = data_csv.parent / "dataset_stats.json"
    dataset_stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}

    summary = {
        "version": "1.0.0",
        "trained_at": bundle["trained_at"],
        "splits": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "val_scam": int(len(va_scam)),
            "test_scam": int(len(te_scam)),
        },
        "dataset_stats": dataset_stats,
        "thresholds": thresholds,
        "model_comparison_test": comparison,
        "subgroup_metrics_test": subgroup_metrics,
        "scam_type_stage2_test": scam_type_metrics,
        "adversarial_stress_test": adversarial_eval,
        "error_analysis_count": err_count,
    }
    (metrics_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[train] Saved metrics, plots, top features & error analysis to {metrics_dir}")
    print(
        f"[train] Pure ML test -> P={comparison['word_char_signals_lr']['precision']}, "
        f"R={comparison['word_char_signals_lr']['recall']}, "
        f"F1={comparison['word_char_signals_lr']['f1']}, "
        f"PR-AUC={comparison['word_char_signals_lr']['pr_auc']}"
    )
    print(
        f"[train] Hybrid+Rules test -> P={comparison['word_char_signals_lr_plus_rules']['precision']}, "
        f"R={comparison['word_char_signals_lr_plus_rules']['recall']}, "
        f"F1={comparison['word_char_signals_lr_plus_rules']['f1']}"
    )
    print(f"[train] Stage-2 Scam Type Macro F1 (all={scam_type_metrics['macro_f1_all_scam']}, curated={scam_type_metrics.get('macro_f1_curated_only')})")
    if adversarial_eval.get("available"):
        print(
            f"[train] Adversarial stress -> ML {adversarial_eval['ml_passed']}/{adversarial_eval['total_cases']}, "
            f"Hybrid {adversarial_eval['hybrid_passed']}/{adversarial_eval['total_cases']}"
        )
    return summary


def main() -> None:
    train_all()


if __name__ == "__main__":
    main()
