"""Hand-crafted domain signals for Indian UPI, bank, SMS, and Hinglish/Hindi scams.

This module intentionally separates:
1. Fast multi-pattern keyword scanning via `AhoCorasick`.
2. Context-aware negation checks so legitimate OTP warnings like
   "OTP kisi ko mat batana" or "Do NOT share OTP with anyone" are NOT
   misclassified as OTP-stealing requests.
3. Exact numeric vector ordering (`FEATURE_NAMES`) exported verbatim to
   `web/model.json` for 1:1 Python <-> JavaScript parity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .clean import CleanResult
from .keywords import build_keyword_automaton

# Fixed feature order shared by sklearn training, inference, and JS port.
FEATURE_NAMES: tuple[str, ...] = (
    "has_url",
    "short_url",
    "has_phone",
    "has_amount",
    "asks_secret",
    "secret_negated",
    "urgency_count_scaled",
    "apk_mention",
    "collect_pin_trick",
    "electricity_threat",
    "lottery_cue",
    "job_fee_cue",
    "loan_fee_cue",
    "refund_cue",
    "kyc_threat_cue",
    "threat_impersonation_cue",
    "obfuscated_flag",
    "exclamation_scaled",
    "caps_ratio",
    "has_devanagari",
)

KEYWORD_CATEGORIES: dict[str, list[str]] = {
    "urgency": [
        "urgent",
        "immediately",
        "turant",
        "abhi",
        "jaldi",
        "jaldii",
        "aaj hi",
        "aaj raat",
        "tonight",
        "within 1 hour",
        "within 24",
        "2 ghante",
        "1 ghante",
        "24 ghante",
        "30 minute",
        "final notice",
        "last chance",
        "antim",
        "तुरंत",
        "अभी",
        "आज रात",
        "चेतावनी",
        "अंतिम",
    ],
    "apk": [
        ".apk",
        "apk",
        "anydesk",
        "teamviewer",
        "quicksupport",
        "rustdesk",
        "app install",
        "install karein",
        "download our",
        "ऐप इंस्टॉल",
    ],
    "electricity": [
        "bijli",
        "electricity",
        "power supply",
        "power will be cut",
        "disconnected tonight",
        "disconnect ho jayega",
        "light kat",
        "kat di jayegi",
        "kat jayegi",
        "discom",
        "upcl",
        "bses",
        "msedcl",
        "cesc",
        "smart meter",
        "electricity meter",
        "बिजली",
        "कनेक्शन कट",
        "काट दी जाएगी",
    ],
    "lottery": [
        "lottery",
        "kbc",
        "lucky draw",
        "inaam",
        "bumper prize",
        "mega prize",
        "won rs",
        "you have won",
        "you won",
        "jeete hain",
        "jeet chuka",
        "scratch card",
        "लॉटरी",
        "इनाम",
        "लकी ड्रॉ",
        "करोड़पति",
        "जीते हैं",
    ],
    "job": [
        "work from home",
        "part time",
        "part-time",
        "ghar baithe",
        "daily income",
        "kamao",
        "kamayein",
        "kamai",
        "registration fee",
        "joining fee",
        "training fee",
        "prepaid task",
        "video like",
        "telegram task",
        "typing job",
        "घर बैठे",
        "पार्ट टाइम",
        "रजिस्ट्रेशन फीस",
        "आवेदन शुल्क",
    ],
    "loan": [
        "instant loan",
        "personal loan",
        "mudra loan",
        "loan approved",
        "pre-approved",
        "bina cibil",
        "no documents",
        "zero paperwork",
        "processing fee",
        "processing charge",
        "file charge",
        "insurance fee",
        "stamp duty",
        "पर्सनल लोन",
        "मुद्रा लोन",
        "तुरंत लोन",
        "प्रोसेसिंग फीस",
        "फाइल चार्ज",
    ],
    "refund": [
        "galti se",
        "accidentally",
        "by mistake",
        "wapas bhej",
        "return kar",
        "send it back",
        "lauta den",
        "refund pending",
        "pending refund",
        "refund alert",
        "tax refund",
        "double debit",
        "qr code scan",
        "qr scan",
        "scan karke",
        "गलती से",
        "रिफंड",
        "लौटा दें",
        "वापस भेज",
        "क्यूआर",
    ],
    "kyc": [
        "kyc",
        "re-kyc",
        "rekyc",
        "केवाईसी",
        "pan card",
        "pan update",
        "aadhaar",
        "aadhar",
        "account block",
        "account blocked",
        "account freeze",
        "account suspended",
        "khata band",
        "band ho jayega",
        "block ho jayega",
        "dormant",
        "deactivated",
        "deactivate",
        "ब्लॉक हो जाएगा",
        "सस्पेंड",
        "खाता बंद",
        "पैन कार्ड",
        "आधार",
    ],
    "threat_impersonation": [
        "digital arrest",
        "cbi",
        "police notice",
        "arrest warrant",
        "customs",
        "custom officer",
        "illegal parcel",
        "trai",
        "sim block",
        "challan",
        "echallan",
        "e-challan",
        "डिजिटल अरेस्ट",
        "गैर-कानूनी",
        "चालान",
        "पुलिस",
    ],
    "fee_hint": [
        "fee",
        "charge",
        "deposit",
        "advance",
        "शुल्क",
        "फीस",
        "जमा करें",
    ],
    "negation_warning": [
        "do not share",
        "don't share",
        "never share",
        "never disclose",
        "not share",
        "never ask",
        "never asks",
        "never enter",
        "never install",
        "never click",
        "do not trust",
        "do not respond",
        "kisi ko mat",
        "kisi ko na",
        "kisi ke saath share na",
        "kisi ke bhi saath share mat",
        "share mat",
        "share na kare",
        "mat batana",
        "mat batao",
        "mat dena",
        "na bataye",
        "na batayein",
        "nahi batana",
        "kabhi nahi maangta",
        "kabhi nahi lagta",
        "साझा न करें",
        "न बताएं",
        "मत बता",
        "नहीं मांगता",
        "सावधानी",
        "suraksha sujhav",
        "safety tip",
        "safety alert",
        "advisory",
        "reminder",
        "only with the delivery partner",
        "no urgency",
        "official branch",
        "official bank app",
        "cybercrime.gov.in",
    ],
}

# Build the automaton ONCE at module import time (O(M)).
_AUTOMATON = build_keyword_automaton(KEYWORD_CATEGORIES)

# Secret credential terms (English, Hinglish, Devanagari).
SECRET_TERM_RE = re.compile(
    r"\b(?:otp|pin|mpin|cvv|password)\b|ओटीपी|पिन|सीवीवी|पासवर्ड",
    re.IGNORECASE,
)

# Action verbs indicating someone is ASKING for a secret credential.
SECRET_REQUEST_RE = re.compile(
    r"\b(?:batao|bata do|bataiye|bata dein|bata dijiye|bhej|bhejo|bhejein|send|share|forward|"
    r"tell|give|provide|reply|enter|daalo|daal do|daalein|dalen|daalna|bharein|submit|verify|"
    r"de do|unlock|disclose)\b|"
    r"बताएं|बताइए|बता दीजिए|भेजें|डालें|साझा करें",
    re.IGNORECASE,
)

# Specific "enter PIN / scan QR to receive money" trap (UPI PIN is ONLY for sending money!).
COLLECT_PIN_RE = re.compile(
    r"(?:(?:receive|credit|refund|cashback|paisa\s+lene|paise\s+lene|paise\s+paane|पैसे\s+लेने|पैसे\s+पाने|पैसे\s+प्राप्त|रिफंड\s+लेने)"
    r".{0,80}(?:upi\s*pin|pin|पिन|collect\s+request|qr))"
    r"|(?:(?:collect\s+request|collect\s+notification|qr\s*(?:code|पे|पर|कोड)).{0,60}(?:pin|पिन|accept|daal|enter|डाल))"
    r"|(?:(?:pin|पिन)\s*(?:daal|enter|डाल).{0,50}(?:receive|credit|refund|cashback|lene|आ\s+जाएंगे))",
    re.IGNORECASE,
)

# Negation cues around "never enter PIN to receive money" so safety tips aren't flagged!
EDUCATIONAL_NEGATION_RE = re.compile(
    r"never\s+(?:enter|share|scan|click|install)|do\s+not\s+(?:share|enter|click|trust|respond)|"
    r"kabhi\s+nahi\s+(?:lagta|maangta)|mat\s+(?:dena|batana|karna|daalo)|"
    r"कदापि\s+न|कभी\s+नहीं|साझा\s+न\s+करें|न\s+करें|न\s+बताएं",
    re.IGNORECASE,
)

# Scam-type lexical rules used alongside Stage-2 classifier for explainability & fallbacks.
SCAM_TYPE_PATTERNS: dict[str, list[str]] = {
    "kyc": ["kyc", "re-kyc", "pan", "aadhaar", "aadhar", "dormant", "yono", "netbanking", "केवाईसी", "पैन", "आधार"],
    "lottery": ["lottery", "kbc", "lucky draw", "inaam", "prize", "won", "jeete", "scratch card", "लॉटरी", "इनाम", "करोड़पति"],
    "job": ["job", "work from home", "part time", "part-time", "ghar baithe", "salary", "hiring", "telegram", "task", "typing", "घर बैठे", "नौकरी", "जॉब"],
    "loan": ["loan", "mudra", "cibil", "disburse", "sanction", "emi", "credit limit", "लोन", "ब्याज"],
    "electricity": ["bijli", "electricity", "power", "meter", "upcl", "bses", "msedcl", "discom", "light kat", "gas bill", "बिजली"],
    "refund": ["refund", "galti se", "accidentally", "by mistake", "wapas", "lauta", "cashback", "return kar", "double debit", "गलती से", "रिफंड", "लौटा"],
    "otp": ["otp", "pin", "mpin", "cvv", "6 digit", "6-digit", "4 digit", "4-digit", "verification code", "sms code", "ओटीपी", "पिन", "सीवीवी"],
}


@dataclass(frozen=True)
class SignalSummary:
    """Structured extracted signals for ML vector, rules, and explanation UI."""

    vector: tuple[float, ...]
    flags: dict[str, float]
    matched_categories: dict[str, tuple[str, ...]]
    matched_keywords: tuple[str, ...]
    has_official_toll_free_only: bool


def _is_negated_secret_context(text: str) -> bool:
    return bool(EDUCATIONAL_NEGATION_RE.search(text)) or any(
        w in text.lower()
        for w in (
            "kisi ko mat",
            "kisi ko na",
            "kisi ke saath share na",
            "share na kare",
            "share mat",
            "mat batana",
            "na batayein",
            "na bataye",
            "nahi batana",
            "don't share",
            "do not share",
            "never share",
            "never disclose",
            "साझा न करें",
            "न बताएं",
            "मत बता",
        )
    )


def _check_secret_intent(cleaned_text: str) -> tuple[bool, bool]:
    """Return `(asks_secret, secret_negated)` by inspecting local clause windows."""
    # Split into sentence-like clauses so a warning appended at the end
    # ("Click link! (Do not share OTP)") cannot mask an active request elsewhere.
    clauses = re.split(r"[.!?\n;|()।]+", cleaned_text)
    asks_secret = False
    has_negated_warning = False

    for clause in clauses:
        if not SECRET_TERM_RE.search(clause):
            continue
        if _is_negated_secret_context(clause):
            has_negated_warning = True
            continue
        # Only count as asking if a request/action cue appears in the same clause
        # OR the clause is a short imperative like "0tp bhejo" / "share otp".
        if SECRET_REQUEST_RE.search(clause):
            asks_secret = True

    return asks_secret, has_negated_warning


def extract_signals(cleaned: CleanResult) -> SignalSummary:
    """Extract numeric vector + rich signal metadata from a `CleanResult`."""
    text = cleaned.cleaned
    lower = text.lower()

    # Fast single-pass Aho-Corasick scan over all curated keywords.
    ac_matches = _AUTOMATON.search(lower)
    cat_hits: dict[str, set[str]] = {k: set() for k in KEYWORD_CATEGORIES}
    for m in ac_matches:
        cat_hits[m.category].add(m.pattern)

    has_url = 1.0 if cleaned.urls else 0.0
    short_url = 1.0 if cleaned.has_short_url else 0.0
    has_phone = 1.0 if cleaned.phones else 0.0
    has_amount = 1.0 if cleaned.amounts else 0.0

    # Check if text contains ONLY toll-free/helpline numbers (1800/1930) and no personal phone.
    has_official_toll_free_only = bool(
        not cleaned.phones and re.search(r"(?<!\d)(?:1800[\s\-]?\d{3}[\s\-]?\d{3,4}|1930)(?!\d)", cleaned.original)
    )

    asks_secret_bool, secret_negated_bool = _check_secret_intent(text)

    # Global educational tip guard for collect-request PIN trick:
    # "Never enter UPI PIN to receive money" is SAFE education, not a scam!
    raw_collect_hit = bool(COLLECT_PIN_RE.search(text))
    global_warning_only = bool(
        cat_hits["negation_warning"]
        and not has_url
        and not has_phone
        and not cat_hits["apk"]
        and not asks_secret_bool
        and _is_negated_secret_context(text)
    )
    collect_pin_trick = 1.0 if (raw_collect_hit and not global_warning_only) else 0.0

    # If a message explicitly says "Never click SMS links / never share OTP / call 1930",
    # count secret_negated = 1.
    if not secret_negated_bool and cat_hits["negation_warning"] and SECRET_TERM_RE.search(text):
        secret_negated_bool = True

    urgency_count = len(cat_hits["urgency"])
    urgency_count_scaled = min(urgency_count / 3.0, 1.0)

    apk_mention = 1.0 if cat_hits["apk"] else 0.0
    electricity_threat = 1.0 if (cat_hits["electricity"] and (cat_hits["urgency"] or has_phone or has_url or apk_mention)) else 0.0
    lottery_cue = 1.0 if (cat_hits["lottery"] and (cat_hits["fee_hint"] or has_amount or has_url or has_phone)) else 0.0
    job_fee_cue = 1.0 if (cat_hits["job"] and (cat_hits["fee_hint"] or has_url or has_phone or has_amount)) else 0.0
    loan_fee_cue = 1.0 if (cat_hits["loan"] and (cat_hits["fee_hint"] or has_url or has_phone or apk_mention)) else 0.0
    refund_cue = 1.0 if (cat_hits["refund"] and (has_phone or has_url or asks_secret_bool or collect_pin_trick or has_amount)) else 0.0
    kyc_threat_cue = 1.0 if (cat_hits["kyc"] and (cat_hits["urgency"] or has_url or has_phone or apk_mention)) else 0.0
    threat_impersonation_cue = 1.0 if cat_hits["threat_impersonation"] else 0.0

    obfuscated_flag = 1.0 if (cleaned.obfuscated_hits or cleaned.zero_width_count > 0) else 0.0
    exclamation_scaled = min(cleaned.exclamation_count / 3.0, 1.0)
    caps_ratio = float(cleaned.caps_ratio)
    has_devanagari = 1.0 if cleaned.has_devanagari else 0.0

    # Extra defense against negation attacks:
    # Even if `secret_negated` is present, if a phishing link + threat/fee/APK/phone exists,
    # it's still risky — rules layer handles that explicitly!
    flags: dict[str, float] = {
        "has_url": has_url,
        "short_url": short_url,
        "has_phone": has_phone,
        "has_amount": has_amount,
        "asks_secret": 1.0 if asks_secret_bool else 0.0,
        "secret_negated": 1.0 if secret_negated_bool else 0.0,
        "urgency_count_scaled": round(urgency_count_scaled, 4),
        "apk_mention": apk_mention,
        "collect_pin_trick": collect_pin_trick,
        "electricity_threat": electricity_threat,
        "lottery_cue": lottery_cue,
        "job_fee_cue": job_fee_cue,
        "loan_fee_cue": loan_fee_cue,
        "refund_cue": refund_cue,
        "kyc_threat_cue": kyc_threat_cue,
        "threat_impersonation_cue": threat_impersonation_cue,
        "obfuscated_flag": obfuscated_flag,
        "exclamation_scaled": round(exclamation_scaled, 4),
        "caps_ratio": round(caps_ratio, 4),
        "has_devanagari": has_devanagari,
    }

    vector = tuple(float(flags[name]) for name in FEATURE_NAMES)
    matched_categories = {k: tuple(sorted(v)) for k, v in cat_hits.items() if v}

    # Collect unique human-readable matched keywords (excluding negation_warning so UI highlights stay focused on risk).
    all_risk_kws: set[str] = set()
    for cat, words in cat_hits.items():
        if cat != "negation_warning":
            all_risk_kws.update(words)

    return SignalSummary(
        vector=vector,
        flags=flags,
        matched_categories=matched_categories,
        matched_keywords=tuple(sorted(all_risk_kws)),
        has_official_toll_free_only=has_official_toll_free_only,
    )


def infer_scam_type_by_rules(cleaned: CleanResult, signals: SignalSummary) -> str | None:
    """Deterministic fallback/tie-breaker for scam category."""
    flags = signals.flags
    if flags["electricity_threat"]:
        return "electricity"
    if flags["collect_pin_trick"]:
        return "otp" if "refund" not in signals.matched_categories else "refund"
    if flags["kyc_threat_cue"] and "kyc" in signals.matched_categories:
        return "kyc"
    if flags["job_fee_cue"]:
        return "job"
    if flags["loan_fee_cue"]:
        return "loan"
    if flags["lottery_cue"]:
        return "lottery"
    if flags["refund_cue"]:
        return "refund"
    if flags["asks_secret"]:
        return "otp"
    if flags["threat_impersonation_cue"] or flags["apk_mention"]:
        return "other"

    lower = cleaned.cleaned.lower()
    best_type: str | None = None
    best_score = 0
    for scam_type, terms in SCAM_TYPE_PATTERNS.items():
        score = sum(1 for t in terms if t in lower)
        if score > best_score:
            best_score = score
            best_type = scam_type
    return best_type
