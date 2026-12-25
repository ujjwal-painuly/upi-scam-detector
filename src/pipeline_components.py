"""Reusable scikit-learn pipeline components (kept in a dedicated importable module
so `joblib.dump` / `joblib.load` always resolves cleanly across CLI, API, and tests).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .clean import clean_text, extract_char_wb_ngrams, tokenize_words
from .features import FEATURE_NAMES, extract_signals


def word_tokenizer(text: str) -> list[str]:
    """Module-level tokenizer (picklable) preserving `<URL>`, `<PHONE>`, `<AMOUNT>` & Devanagari."""
    return tokenize_words(text)


def char_wb_analyzer(text: str) -> list[str]:
    """Module-level `char_wb` (3..5) analyzer matching `web/model_engine.js` 1:1."""
    return extract_char_wb_ngrams(text, min_n=3, max_n=5)


class CleanTextTransformer(BaseEstimator, TransformerMixin):
    """Applies `clean_text()` inside an sklearn Pipeline so raw text works directly."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        return [clean_text(str(item)).cleaned for item in X]


class SignalFeatureTransformer(BaseEstimator, TransformerMixin):
    """Extracts the 20 bounded [0, 1] hand-crafted domain signals from raw message strings."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        rows = [extract_signals(clean_text(str(item))).vector for item in X]
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"sig:{name}" for name in FEATURE_NAMES])
