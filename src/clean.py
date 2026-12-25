"""Single source of truth for text cleaning and adversarial normalization.

Used identically across:
- dataset preparation (`src/prepare_data.py`)
- model training (`src/train.py`)
- inference & FastAPI (`src/predictor.py`, `api/main.py`)
- mirrored 1:1 in `web/model_engine.js` (verified by `tests/test_js_parity.mjs`)

Why one shared cleaner?
If training strips URLs into `<URL>` or collapses `0TP` -> `otp`, but the API
passes raw text straight into the vectorizer, tokens won't match the vocabulary
(training-serving skew) and recall silently collapses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Zero-width & bidi invisible characters commonly used to evade keyword filters.
ZERO_WIDTH_RE = re.compile(r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]")

# URL pattern: http(s)://..., www...., or well-known shorteners without scheme.
URL_RE = re.compile(
    r"(?:https?://|www\.)[^\s<>\"')]+|"
    r"\b(?:bit\.ly|tinyurl\.com|cutt\.ly|rb\.gy|is\.gd|t\.co|shorturl\.at|goo\.gl|tiny\.cc)/[^\s<>\"')]+",
    re.IGNORECASE,
)

SHORT_URL_HOSTS = (
    "bit.ly",
    "tinyurl.com",
    "cutt.ly",
    "rb.gy",
    "is.gd",
    "t.co",
    "shorturl.at",
    "goo.gl",
    "tiny.cc",
    "ow.ly",
    "rebrand.ly",
)

# Personal Indian mobile numbers (real 10-digit starting 6-9, optional +91/91/0)
# plus privacy-masked dataset placeholders like 98XXXXXX01.
# Deliberately does NOT match toll-free 1800 numbers or helpline 1930.
PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?91[\s\-]?)?(?:[6-9]\d{9}|[6-9]\d[xX\*]{6}\d{2})(?!\d)"
)

# Toll-free / official helpline patterns so we never confuse them with personal numbers.
TOLL_FREE_RE = re.compile(r"(?<!\d)(?:1800[\s\-]?\d{3}[\s\-]?\d{3,4}|1930)(?!\d)")

# Currency / amount patterns covering common Indian formats:
# Rs 500, Rs. 1,250.00, INR 5000, ₹500, ₹25,00,000, 500/-, $50,000
AMOUNT_RE = re.compile(
    r"(?:₹|\brs\.?\s*|\binr\s*|\$)\s*\d[\d,]*(?:\.\d{1,2})?(?:\s*(?:lakh|lac|cr|crore|k))?\b"
    r"|\b\d[\d,]*\s*/-",
    re.IGNORECASE,
)

# Adversarial obfuscations commonly seen in Indian scam SMS/WhatsApp messages.
OBFUSCATION_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b0\s*\.?\s*t\s*\.?\s*p\b", re.IGNORECASE), "otp"),
    (re.compile(r"\bo[\s._\-]+t[\s._\-]+p\b", re.IGNORECASE), "otp"),
    (re.compile(r"\bk[\s._\-]+y[\s._\-]+c\b", re.IGNORECASE), "kyc"),
    (re.compile(r"\bp[\s._\-]*[1i][\s._\-]*n\b", re.IGNORECASE), "pin"),
    (re.compile(r"\bu[\s._\-]+p[\s._\-]+i\b", re.IGNORECASE), "upi"),
    (re.compile(r"\bp[\s._\-]+a[\s._\-]+n\b", re.IGNORECASE), "pan"),
    (re.compile(r"\bc[\s._\-]+v[\s._\-]+v\b", re.IGNORECASE), "cvv"),
    (re.compile(r"\bm[\s._\-]+p[\s._\-]+i[\s._\-]+n\b", re.IGNORECASE), "mpin"),
]

# Collapse 3+ consecutive ASCII letters down to 2 ("jaldiiii" -> "jaldii", "freeeee" -> "free")
# keeping 2 chars so legitimate double letters ("call", "free", "account") remain intact.
REPEAT_LETTER_RE = re.compile(r"([a-z])\1{2,}")

# Collapse repeated whitespace.
WHITESPACE_RE = re.compile(r"\s+")

# Devanagari Unicode block check (Hindi script).
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Tokenizer shared with TfidfVectorizer & JS engine:
# Keeps atomic placeholder tokens (<URL>, <PHONE>, <AMOUNT>), ASCII words/digits,
# and full Devanagari words including matras (\u0900-\u097F).
TOKEN_RE = re.compile(r"<[A-Z]+>|[a-z0-9\u0900-\u097F]+")

# Match placeholder tokens only when checking char_wb safely.
PLACEHOLDER_TOKENS = ("<URL>", "<PHONE>", "<AMOUNT>")


@dataclass(frozen=True)
class CleanResult:
    """Cleaned text alongside pre-replacement inspection metadata."""

    original: str
    normalized: str
    cleaned: str
    urls: tuple[str, ...]
    has_short_url: bool
    phones: tuple[str, ...]
    amounts: tuple[str, ...]
    obfuscated_hits: tuple[str, ...]
    zero_width_count: int
    has_devanagari: bool
    exclamation_count: int
    caps_ratio: float


def _find_short_url(urls: list[str]) -> bool:
    for url in urls:
        lower = url.lower()
        for host in SHORT_URL_HOSTS:
            if f"://{host}" in lower or lower.startswith(f"www.{host}") or lower.startswith(f"{host}/"):
                return True
    return False


def _caps_ratio(text: str) -> float:
    letters = [ch for ch in text if "A" <= ch <= "Z" or "a" <= ch <= "z"]
    if len(letters) < 6:
        return 0.0
    upper = sum(1 for ch in letters if "A" <= ch <= "Z")
    return upper / len(letters)


def normalize_obfuscations(text: str) -> tuple[str, list[str]]:
    """Convert spaced, dotted, or leetspeak sensitive terms back to canonical tokens."""
    hits: list[str] = []
    updated = text
    for pattern, replacement in OBFUSCATION_RULES:
        if pattern.search(updated):
            # Guard: don't flag plain uppercase/lowercase "pin" when it's just normal "pin".
            if replacement == "pin":
                matches = pattern.findall(updated)
                suspicious = [m for m in matches if m.lower() != "pin"]
                if suspicious:
                    hits.append(replacement)
                    updated = pattern.sub(f" {replacement} ", updated)
            else:
                hits.append(replacement)
                updated = pattern.sub(f" {replacement} ", updated)
    return updated, sorted(set(hits))


def clean_text(text: str) -> CleanResult:
    """Clean a raw message while keeping original text and extracted signals.

    Steps:
    1. Strip invisible zero-width / bidi characters (record count).
    2. Compute punctuation/caps/script stats from the original message.
    3. Extract URLs, personal Indian phone numbers, and currency amounts.
    4. Replace URLs -> <URL>, phones -> <PHONE>, amounts -> <AMOUNT>.
       Privacy benefit: numbers are never memorized by the model.
    5. Lowercase ASCII characters (preserving placeholder tags <URL>/<PHONE>/<AMOUNT>).
    6. Normalize adversarial obfuscations (0TP, O T P, K.Y.C, P.I.N, U.P.I, ...).
    7. Collapse 3+ repeated letters ("jaldiiii" -> "jaldii").
    8. Collapse extra whitespace (emojis and `!` remain intact in `cleaned`).
    """
    original = "" if text is None else str(text)

    # 1. Remove zero-width / bidi obfuscation characters.
    zw_count = len(ZERO_WIDTH_RE.findall(original))
    no_zw = ZERO_WIDTH_RE.sub("", original)

    # 2. Original surface signals.
    exclamation_count = no_zw.count("!")
    caps_ratio = _caps_ratio(no_zw)
    has_devanagari = bool(DEVANAGARI_RE.search(no_zw))

    # 3. Extract raw entities before replacing them with placeholders.
    urls = URL_RE.findall(no_zw)
    has_short_url = _find_short_url(urls)
    phones = PHONE_RE.findall(no_zw)
    amounts = AMOUNT_RE.findall(no_zw)

    # 4. Normalize URLs/phones/amounts into privacy-safe placeholder tokens.
    replaced = URL_RE.sub(" __CF_URL__ ", no_zw)
    replaced = PHONE_RE.sub(" __CF_PHONE__ ", replaced)
    replaced = AMOUNT_RE.sub(" __CF_AMOUNT__ ", replaced)

    # 5. Lowercase copy.
    lowered = replaced.lower()

    # 6. Adversarial obfuscation normalization.
    deobf, obf_hits = normalize_obfuscations(lowered)

    # 7. Collapse elongated letters ("jaldiiii" -> "jaldii").
    collapsed = REPEAT_LETTER_RE.sub(r"\1\1", deobf)

    # Restore uppercase atomic placeholder tags so tokenizer preserves them cleanly.
    normalized = (
        collapsed.replace("__cf_url__", "<URL>")
        .replace("__cf_phone__", "<PHONE>")
        .replace("__cf_amount__", "<AMOUNT>")
    )

    # 8. Collapse whitespace.
    cleaned = WHITESPACE_RE.sub(" ", normalized).strip()

    return CleanResult(
        original=original,
        normalized=cleaned,
        cleaned=cleaned,
        urls=tuple(urls),
        has_short_url=has_short_url,
        phones=tuple(phones),
        amounts=tuple(amounts),
        obfuscated_hits=tuple(obf_hits),
        zero_width_count=zw_count,
        has_devanagari=has_devanagari,
        exclamation_count=exclamation_count,
        caps_ratio=caps_ratio,
    )


def tokenize_words(text: str) -> list[str]:
    """Word tokenizer compatible with English, Hinglish, Devanagari, and `<TOKEN>` tags."""
    return TOKEN_RE.findall(text)


def extract_char_wb_ngrams(text: str, min_n: int = 3, max_n: int = 5) -> list[str]:
    """Extract scikit-learn `char_wb` n-grams (padded per word token) identically in Python & JS.

    Hinglish spellings vary ("paisa", "paise", "pese"); overlapping 3..5 char slices
    like "pais", "aise", "pes" capture shared stems automatically.
    """
    ngrams: list[str] = []
    for word in text.split():
        if not word:
            continue
        padded = f" {word} "
        length = len(padded)
        for n in range(min_n, max_n + 1):
            if length < n:
                continue
            for i in range(length - n + 1):
                ngrams.append(padded[i : i + n])
    return ngrams


def normalize_for_dedup(text: str) -> str:
    """Strict canonical key used solely for exact duplicate detection."""
    res = clean_text(text)
    return WHITESPACE_RE.sub(" ", res.cleaned).strip()
