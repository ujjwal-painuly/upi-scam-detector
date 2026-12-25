"""Evaluation metrics, threshold tuning, plots, and error analysis helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def compute_binary_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute full binary evaluation metrics (never accuracy alone!)."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    pr_auc = float(average_precision_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(pr_auc, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "support": int(len(y_true)),
    }


def tune_thresholds_on_val(y_val: np.ndarray, probs_val: np.ndarray) -> dict[str, float]:
    """Tune 3-zone thresholds strictly on the validation set (never touch test!).

    - `scam_threshold`: maximizes F1 while preferring >= 0.90 recall when feasible.
    - `suspicious_threshold`: lower bound aiming for >= 0.96 recall so users get an
      amber "Shak hai, dhyan se" caution instead of a costly false negative.
    """
    candidates = np.linspace(0.25, 0.85, 121)
    best_scam_t = 0.5
    best_f1 = -1.0
    for t in candidates:
        preds = (probs_val >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1 + 1e-9:
            best_f1 = f1
            best_scam_t = float(t)

    # Suspicious zone: find highest threshold below scam_threshold giving recall >= 0.96.
    low_candidates = np.linspace(0.15, max(0.15, best_scam_t - 0.08), 80)
    suspicious_t = max(0.20, round(best_scam_t - 0.18, 2))
    for t in sorted(low_candidates, reverse=True):
        preds = (probs_val >= t).astype(int)
        rec = recall_score(y_val, preds, zero_division=0)
        if rec >= 0.96:
            suspicious_t = float(t)
            break

    suspicious_t = round(min(suspicious_t, best_scam_t - 0.08), 3)
    suspicious_t = max(0.15, suspicious_t)
    scam_t = round(best_scam_t, 3)

    return {
        "suspicious_threshold": suspicious_t,
        "scam_threshold": scam_t,
        "val_f1_at_scam_threshold": round(float(best_f1), 4),
    }


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    preds: np.ndarray,
    out_path: Path,
    title: str = "Test Confusion Matrix (Word+Char TF-IDF + Signals + LR)",
) -> None:
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5.6, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    im = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")

    classes = ["Safe (0)", "Scam (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Actual Label",
        xlabel="Predicted Label",
        title=title,
    )
    ax.title.set_color("#f8fafc")
    ax.xaxis.label.set_color("#e2e8f0")
    ax.yaxis.label.set_color("#e2e8f0")
    ax.tick_params(colors="#cbd5e1")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            label_tag = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[(i, j)]
            color = "#0f172a" if cm[i, j] > thresh else "#f8fafc"
            ax.text(
                j,
                i,
                f"{label_tag}\n{cm[i, j]}",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def save_pr_curve_plot(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_path: Path,
    title: str = "Precision-Recall Curves (Test Set)",
) -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.8), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    palette = ["#94a3b8", "#38bdf8", "#a78bfa", "#34d399", "#fbbf24"]
    for idx, (label, (y_true, probs)) in enumerate(curves.items()):
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(
            recall,
            precision,
            linewidth=2.1,
            color=palette[idx % len(palette)],
            label=f"{label} (PR-AUC={ap:.3f})",
        )

    ax.set_xlim(0.0, 1.01)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel("Recall (Scams Caught)", color="#e2e8f0")
    ax.set_ylabel("Precision (Scam Calls Correct)", color="#e2e8f0")
    ax.set_title(title, color="#f8fafc", pad=12)
    ax.tick_params(colors="#cbd5e1")
    ax.grid(True, linestyle="--", alpha=0.25, color="#94a3b8")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    legend = ax.legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155", fontsize=8.5)
    for text in legend.get_texts():
        text.set_color("#e2e8f0")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


def generate_error_analysis_md(
    df_test: pd.DataFrame,
    probs: np.ndarray,
    threshold: float,
    out_path: Path,
    limit: int = 20,
) -> int:
    """Write up to 20 misclassified test examples with auto-tagged diagnostic hints."""
    work = df_test.copy().reset_index(drop=True)
    work["prob"] = probs
    work["pred"] = (probs >= threshold).astype(int)
    errors = work[work["pred"] != work["label"]].copy()
    errors["confidence_gap"] = np.abs(errors["prob"] - threshold)
    errors = errors.sort_values(by="confidence_gap", ascending=False).head(limit)

    lines = [
        "# Error Analysis (Held-Out Test Set)",
        "",
        f"Threshold used: `{threshold:.3f}` | Showing `{len(errors)}` misclassified test examples (capped at `{limit}`).",
        "",
        "> Note: Review these manually to spot whether errors come from missing Hinglish data, label noise (e.g., promotional spam vs true scam), spelling drift, or missing conversation context.",
        "",
    ]

    if errors.empty:
        lines.append("Zero binary errors at this threshold on the held-out test split.")
    else:
        lines.append("| # | Error Type | Prob | Lang | Source | Likely Diagnostic Clue | Text (truncated) |")
        lines.append("|---|---|---|---|---|---|---|")
        for idx, row in enumerate(errors.itertuples(index=False), start=1):
            err_type = "FN (Scam missed)" if row.label == 1 else "FP (Safe flagged)"
            txt = str(row.text).replace("|", "\\|").replace("\n", " ")
            if len(txt) > 120:
                txt = txt[:117] + "..."
            clue = _diagnostic_clue(int(row.label), str(row.source), str(row.language), str(row.text))
            lines.append(
                f"| {idx} | {err_type} | {row.prob:.3f} | {row.language} | `{row.source}` | {clue} | {txt} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(errors)


def _diagnostic_clue(label: int, source: str, language: str, text: str) -> str:
    low = text.lower()
    if source == "uci_sms_spam" and label == 1 and any(w in low for w in ("ringtone", "txt", "tone", "music", "dating", "chat")):
        return "Old UK SMS spam ≠ UPI scam (domain mismatch)"
    if language == "hindi":
        return "Low Devanagari training volume"
    if language == "hinglish":
        return "Code-mixed phrasing / limited Hinglish data"
    if len(text) < 30:
        return "Very short message — needs context"
    return "Borderline phrasing / inspect manually"
