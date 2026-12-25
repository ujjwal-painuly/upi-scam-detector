"""Shared inference engine used by FastAPI, CLI, and parity fixture export.

Flow:
1. Validate input (reject empty / whitespace-only / overly long text).
2. Load model bundle once at startup.
3. Run shared `clean_text()` (identical to training).
4. Extract word TF-IDF, char_wb TF-IDF, and 20 domain signals.
5. Score with Logistic Regression -> apply transparent rules layer.
6. Build reasons via size-5 min-heap (`top_k_contributors`) + rule reasons.
7. Predict Stage-2 scam type (when Suspicious or Scam).
8. Attach highlight spans, safety advice (1930, cybercrime.gov.in, Chakshu), & disclaimer.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

from .clean import clean_text
from .explain import (
    DISCLAIMER,
    Reason,
    apply_rules_layer,
    extract_highlights,
    format_feature_name,
    get_advice,
    top_k_contributors,
)
from .features import FEATURE_NAMES, extract_signals, infer_scam_type_by_rules

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BUNDLE_PATH = ROOT / "models" / "scam_detector_bundle.joblib"
MAX_TEXT_LENGTH = 2000


class InputValidationError(ValueError):
    """Raised when user input is empty or exceeds safe character limit."""


class ScamPredictor:
    """Thread-safe inference wrapper loaded once at server startup."""

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.version: str = bundle["version"]
        self.trained_at: str = bundle["trained_at"]
        self.word_vec = bundle["word_vec"]
        self.char_vec = bundle["char_vec"]
        self.clf = bundle["clf"]
        self.type_word_vec = bundle["type_word_vec"]
        self.type_char_vec = bundle["type_char_vec"]
        self.type_clf = bundle["type_clf"]
        self.suspicious_threshold: float = float(bundle["thresholds"]["suspicious_threshold"])
        self.scam_threshold: float = float(bundle["thresholds"]["scam_threshold"])

        # Precompute feature names for O(N log 5) min-heap explainer lookups.
        self._word_names = [f"word:{t}" for t in self.word_vec.get_feature_names_out()]
        self._char_names = [f"char:{t}" for t in self.char_vec.get_feature_names_out()]
        self._sig_names = [f"sig:{t}" for t in FEATURE_NAMES]
        self._all_names = self._word_names + self._char_names + self._sig_names
        self._coefs = np.asarray(self.clf.coef_[0], dtype=np.float64)

    @classmethod
    def from_file(cls, path: Path = DEFAULT_BUNDLE_PATH) -> ScamPredictor:
        if not path.exists():
            raise FileNotFoundError(
                f"Model bundle missing at {path}. Run `python -m src.train` first."
            )
        return cls(joblib.load(path))

    def validate_text(self, text: Any) -> str:
        if text is None or not isinstance(text, str):
            raise InputValidationError("Please provide a valid message string.")
        stripped = text.strip()
        if not stripped:
            raise InputValidationError("Message cannot be empty. Paste an SMS or WhatsApp text to check.")
        if len(text) > MAX_TEXT_LENGTH:
            raise InputValidationError(
                f"Message is too long ({len(text)} characters). Maximum allowed is {MAX_TEXT_LENGTH} characters."
            )
        return text

    def predict(self, text: str) -> dict[str, Any]:
        raw = self.validate_text(text)
        cleaned = clean_text(raw)
        signals = extract_signals(cleaned)

        # Feature vector (matches training identically).
        xw = self.word_vec.transform([cleaned.cleaned])
        xc = self.char_vec.transform([cleaned.cleaned])
        xs = csr_matrix(np.asarray([signals.vector], dtype=np.float64))
        x_all = hstack([xw, xc, xs], format="csr")

        ml_prob = float(self.clf.predict_proba(x_all)[0, 1])

        # Compute exact per-feature linear contributions `x_i * w_i` for non-zero features only.
        contributions: list[tuple[str, float]] = []
        indices = x_all.indices
        values = x_all.data
        for idx, val in zip(indices, values):
            contrib = float(val * self._coefs[idx])
            if abs(contrib) > 1e-6:
                contributions.append((self._all_names[idx], contrib))

        # Apply transparent rules layer.
        rule_adj = apply_rules_layer(cleaned, signals)
        final_score = float(max(0.0, min(0.99, ml_prob + rule_adj.delta)))

        # 3-zone verdict calibrated on validation set.
        if final_score >= self.scam_threshold:
            zone = "scam"
            label = "Scam"
        elif final_score >= self.suspicious_threshold:
            zone = "suspicious"
            label = "Suspicious"
        else:
            zone = "safe"
            label = "Safe"

        # Stage-2 scam type classification when not Safe.
        scam_type = "none"
        scam_type_confidence = 0.0
        if zone != "safe":
            xt_w = self.type_word_vec.transform([cleaned.cleaned])
            xt_c = self.type_char_vec.transform([cleaned.cleaned])
            xt_all = hstack([xt_w, xt_c, xs], format="csr")
            t_probs = self.type_clf.predict_proba(xt_all)[0]
            best_idx = int(np.argmax(t_probs))
            ml_type = str(self.type_clf.classes_[best_idx])
            ml_type_conf = float(t_probs[best_idx])

            rule_type = infer_scam_type_by_rules(cleaned, signals)
            # Use rule tie-breaker only when it hits a strong specific cue and ML isn't super confident.
            if rule_type is not None and (ml_type == "other" or ml_type_conf < 0.48):
                scam_type = rule_type
                scam_type_confidence = round(max(ml_type_conf, 0.55), 4)
            else:
                scam_type = ml_type
                scam_type_confidence = round(ml_type_conf, 4)

        # Combine rule reasons + top-5 min-heap ML contributors (O(N log 5)).
        top_scam_ml = top_k_contributors(contributions, k=5, positive=True)
        top_safe_ml = top_k_contributors(contributions, k=3, positive=False)

        reasons: list[dict[str, Any]] = []
        for r in rule_adj.reasons:
            reasons.append(_reason_to_dict(r))

        if zone == "safe":
            for fname, impact in top_safe_ml:
                reasons.append(
                    {
                        "source": "model",
                        "direction": "safe",
                        "text": f"{format_feature_name(fname)} pushed score toward Safe",
                        "impact": round(impact, 4),
                    }
                )
        else:
            for fname, impact in top_scam_ml:
                reasons.append(
                    {
                        "source": "model",
                        "direction": "scam",
                        "text": f"{format_feature_name(fname)} pushed score toward Scam",
                        "impact": round(impact, 4),
                    }
                )

        if not reasons:
            reasons.append(
                {
                    "source": "model",
                    "direction": "safe" if zone == "safe" else "scam",
                    "text": "Short or low-signal text — not enough strong risk indicators found.",
                    "impact": 0.0,
                }
            )

        highlights = extract_highlights(cleaned, signals) if zone != "safe" else []

        return {
            "label": label,
            "zone": zone,
            "score": round(final_score, 4),
            "ml_score": round(ml_prob, 4),
            "rule_delta": round(rule_adj.delta, 4),
            "scam_type": scam_type,
            "scam_type_confidence": scam_type_confidence,
            "reasons": reasons[:8],
            "signals": {
                k: (round(v, 4) if isinstance(v, float) and not math.isclose(v, round(v)) else int(round(v)))
                for k, v in signals.flags.items()
            },
            "highlights": highlights,
            "advice": get_advice(zone),
            "disclaimer": DISCLAIMER,
            "thresholds": {
                "suspicious": self.suspicious_threshold,
                "scam": self.scam_threshold,
            },
        }


def _reason_to_dict(reason: Reason) -> dict[str, Any]:
    return {
        "source": reason.source,
        "direction": reason.direction,
        "text": reason.text,
        "impact": round(reason.impact, 4),
    }
