"""Explainability, rules adjustment, min-heap top contributors, and safety advice.

DSA Connection:
To find the top K=5 contributing features from N active features, we use a
fixed-size min-heap (`heapq`) in O(N log K) time instead of sorting all N
features in O(N log N).
"""

from __future__ import annotations

import heapq
import re
from dataclasses import dataclass

from .clean import CleanResult
from .features import SignalSummary

# Friendly labels for hand-crafted features in the UI explanation.
FEATURE_LABELS: dict[str, str] = {
    "has_url": "Contains an external link",
    "short_url": "Contains a shortened/hidden link",
    "has_phone": "Contains a personal mobile number",
    "has_amount": "Mentions a money amount",
    "asks_secret": "Asks to share/enter OTP, PIN, CVV, or password",
    "secret_negated": "Contains a safety warning NOT to share OTP/PIN",
    "urgency_count_scaled": "Uses urgency/deadline pressure",
    "apk_mention": "Mentions APK or remote-control app (AnyDesk/etc.)",
    "collect_pin_trick": "Asks to enter PIN or scan QR to receive money",
    "electricity_threat": "Threatens electricity/power disconnection",
    "lottery_cue": "Lottery/prize lure with fee or contact request",
    "job_fee_cue": "Part-time/WFH job asking for fee/link/contact",
    "loan_fee_cue": "Instant loan lure with upfront charge/APK",
    "refund_cue": "Accidental transfer/refund lure",
    "kyc_threat_cue": "KYC/PAN/account block threat with link or phone",
    "threat_impersonation_cue": "Impersonates police/CBI/customs/TRAI/challan",
    "obfuscated_flag": "Uses obfuscated spelling (e.g., 0TP, O T P, K.Y.C, zero-width)",
    "exclamation_scaled": "Uses multiple exclamation marks",
    "caps_ratio": "Heavy use of ALL CAPS",
    "has_devanagari": "Written in Devanagari (Hindi) script",
}

SAFETY_ADVICE_SCAM: list[str] = [
    "Kabhi bhi apna UPI PIN, OTP, CVV, ya password kisi ke saath share mat karein. UPI PIN sirf paisa bhejne ke liye hota hai, lene ke liye kabhi nahi.",
    "Message mein diye gaye link pe click mat karein aur koi APK/remote-control app install mat karein.",
    "Verify karna ho toh bank ya bijli vibhag ke official app ya official helpline number se khud call karein.",
    "Agar paisa chala gaya hai, turant 1930 pe call karein ya https://cybercrime.gov.in/ par report karein.",
    "Shak wale message/call ko Chakshu portal (https://sancharsaathi.gov.in/sfc/) par report kar sakte hain.",
]

SAFETY_ADVICE_SUSPICIOUS: list[str] = [
    "Is message pe turant action mat lo. Pehle official app ya branch/helpline se verify karo.",
    "Kisi bhi unknown link, QR code, ya personal mobile number par paisa/OTP/PIN mat bhejo.",
    "Agar fraud ka shak pakka lage toh Chakshu (https://sancharsaathi.gov.in/sfc/) par report karein.",
]

SAFETY_ADVICE_SAFE: list[str] = [
    "Abhi koi strong scam signal nahi mila, par phir bhi OTP/PIN/CVV kabhi kisi ke saath share mat karein.",
    "Agar kisi bhi transaction mein shak ho toh official bank app check karein aur paisa katne par 1930 par call karein.",
]

DISCLAIMER = (
    "'Safe' ka matlab 100% guarantee nahi hai. Ye tool sirf probabilistic ML model aur rules se madad karta hai; "
    "decision lene se pehle hamesha official app ya bank helpline se verify karein."
)


@dataclass(frozen=True)
class Reason:
    source: str  # "rule" | "model"
    direction: str  # "scam" | "safe"
    text: str
    impact: float


@dataclass(frozen=True)
class RuleAdjustment:
    delta: float
    reasons: tuple[Reason, ...]


def top_k_contributors(
    contributions: list[tuple[str, float]],
    k: int = 5,
    positive: bool = True,
) -> list[tuple[str, float]]:
    """Return top-K feature contributions using a fixed-size min-heap in O(N log K)."""
    heap: list[tuple[float, str]] = []
    for name, value in contributions:
        if positive and value <= 0.0:
            continue
        if not positive and value >= 0.0:
            continue
        magnitude = value if positive else -value
        entry = (magnitude, name)
        if len(heap) < k:
            heapq.heappush(heap, entry)
        elif magnitude > heap[0][0]:
            heapq.heapreplace(heap, entry)

    # Sort only the tiny K-element result descending for display.
    ranked = sorted(heap, key=lambda item: item[0], reverse=True)
    return [(name, mag if positive else -mag) for mag, name in ranked]


def apply_rules_layer(cleaned: CleanResult, signals: SignalSummary) -> RuleAdjustment:
    """Apply transparent, high-precision domain rules on top of the ML probability.

    Adversarial hardening:
    A safety-warning discount (`secret_negated`) ONLY applies when NO active scam
    signals (URL, personal phone, APK, collect PIN trick, or active secret request)
    co-exist in the message. That stops scammers from bypassing detection simply by
    appending "Do not share OTP with anyone" to a phishing SMS!
    """
    f = signals.flags
    delta = 0.0
    reasons: list[Reason] = []

    if f["collect_pin_trick"]:
        delta += 0.34
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Paisa/refund lene ke liye PIN ya QR scan maang raha hai — UPI PIN sirf bhejne ke liye hota hai.",
                impact=0.34,
            )
        )

    if f["asks_secret"]:
        boost = 0.24 if (f["has_url"] or f["has_phone"] or f["urgency_count_scaled"] > 0 or f["obfuscated_flag"]) else 0.16
        delta += boost
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="OTP, PIN, CVV ya password share/forward karne ke liye bol raha hai.",
                impact=boost,
            )
        )

    if f["apk_mention"] and (f["has_url"] or f["urgency_count_scaled"] > 0 or f["has_phone"] or f["electricity_threat"] or f["loan_fee_cue"] or f["threat_impersonation_cue"]):
        delta += 0.26
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="APK ya remote-access app (jaise AnyDesk/TeamViewer) install karne ko bol raha hai.",
                impact=0.26,
            )
        )

    if f["obfuscated_flag"] and (f["asks_secret"] or f["has_url"] or f["urgency_count_scaled"] > 0 or f["kyc_threat_cue"] or f["collect_pin_trick"]):
        delta += 0.16
        hits = ", ".join(cleaned.obfuscated_hits) if cleaned.obfuscated_hits else "hidden unicode"
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text=f"Shabdon ko tod-marod kar filter se bachne ki koshish ({hits}).",
                impact=0.16,
            )
        )

    if f["short_url"] and (f["urgency_count_scaled"] > 0 or f["kyc_threat_cue"] or f["lottery_cue"] or f["refund_cue"] or f["electricity_threat"]):
        delta += 0.12
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Urgency ya dhamki ke saath shortened/chhupa hua link diya gaya hai.",
                impact=0.12,
            )
        )

    if f["electricity_threat"] and (f["has_phone"] or f["apk_mention"] or f["has_url"]):
        delta += 0.18
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Aaj raat bijli katne ki dhamki ke saath personal number/link/APK diya hai.",
                impact=0.18,
            )
        )

    if f["kyc_threat_cue"] and (f["has_url"] or f["has_phone"]):
        delta += 0.12
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Account block/KYC threat ke saath external link ya personal number hai.",
                impact=0.12,
            )
        )

    if f["threat_impersonation_cue"] and (f["has_phone"] or f["has_amount"] or f["has_url"] or f["apk_mention"]):
        delta += 0.15
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Police/CBI/customs/TRAI/e-challan ka dar dikha kar paisa/call/app maang raha hai.",
                impact=0.15,
            )
        )

    if f["job_fee_cue"] and ("fee" in cleaned.cleaned or "charge" in cleaned.cleaned or "deposit" in cleaned.cleaned or "शुल्क" in cleaned.cleaned or "फीस" in cleaned.cleaned or f["has_amount"]):
        delta += 0.14
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Part-time/WFH job mein pehle registration fee ya deposit maanga ja raha hai.",
                impact=0.14,
            )
        )

    if f["loan_fee_cue"]:
        delta += 0.14
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Instant/pre-approved loan ke liye advance processing/file charge ya APK maanga hai.",
                impact=0.14,
            )
        )

    if f["lottery_cue"] and (f["has_amount"] or f["has_phone"] or f["has_url"]):
        delta += 0.14
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Lottery/inaam claim karne ke liye fee, link, ya contact maanga hai.",
                impact=0.14,
            )
        )

    if f["refund_cue"] and (f["collect_pin_trick"] or f["has_url"] or f["has_phone"]):
        delta += 0.12
        reasons.append(
            Reason(
                source="rule",
                direction="scam",
                text="Galti se paise bhejne ya pending refund ke naam pe return/QR/link bheja hai.",
                impact=0.12,
            )
        )

    # Anti-fraud warning discount ONLY when there are NO active phishing signals.
    has_active_risk = bool(
        f["has_url"]
        or f["short_url"]
        or f["has_phone"]
        or f["apk_mention"]
        or f["collect_pin_trick"]
        or f["asks_secret"]
        or f["electricity_threat"]
        or f["kyc_threat_cue"]
        or f["lottery_cue"]
        or f["job_fee_cue"]
        or f["loan_fee_cue"]
        or f["threat_impersonation_cue"]
    )
    if f["secret_negated"] and not has_active_risk:
        delta -= 0.25
        reasons.append(
            Reason(
                source="rule",
                direction="safe",
                text="Message khud OTP/PIN kisi ke saath share NA karne ki chetavni de raha hai (aur koi risky link/number nahi hai).",
                impact=-0.25,
            )
        )
    elif signals.has_official_toll_free_only and not has_active_risk:
        delta -= 0.08
        reasons.append(
            Reason(
                source="rule",
                direction="safe",
                text="Sirf official toll-free/helpline number (1800/1930) maujood hai, koi personal mobile number nahi.",
                impact=-0.08,
            )
        )

    # Cap total delta cleanly so model remains grounded.
    delta = max(-0.35, min(0.55, delta))
    return RuleAdjustment(delta=round(delta, 4), reasons=tuple(reasons))


def format_feature_name(raw_name: str) -> str:
    """Convert internal feature key (`sig:has_url`, `word:block`, `char:kyc `) into readable label."""
    if raw_name.startswith("sig:"):
        key = raw_name[4:]
        return FEATURE_LABELS.get(key, key)
    if raw_name.startswith("word:"):
        return f'Word "{raw_name[5:]}"'
    if raw_name.startswith("char:"):
        return f'Pattern "{raw_name[5:].strip()}"'
    return raw_name


def extract_highlights(cleaned: CleanResult, signals: SignalSummary) -> list[str]:
    """Return unique substrings present in the original text for safe UI highlighting."""
    highlights: list[str] = []
    seen: set[str] = set()
    original_lower = cleaned.original.lower()

    def add(item: str) -> None:
        key = item.strip().lower()
        if not key or len(key) < 2 or key in seen:
            return
        if key in original_lower:
            seen.add(key)
            highlights.append(item.strip())

    # Entities first (links, personal numbers, amounts).
    for url in cleaned.urls:
        add(url)
    for phone in cleaned.phones:
        add(phone)
    for amount in cleaned.amounts:
        add(amount)

    # Obfuscated terms in original text (e.g. "0TP", "O T P", "K.Y.C").
    for pat_text in ("0tp", "o t p", "k.y.c", "p.i.n", "u.p.i", "p1n", "p a n"):
        if pat_text in original_lower:
            add(pat_text)

    # Matched risk keywords (longer phrases first for cleaner highlights).
    for kw in sorted(signals.matched_keywords, key=len, reverse=True):
        if kw in ("fee", "charge", "deposit"):
            continue
        # Word-boundary check for short ASCII terms so "pan" doesn't match "company".
        if kw.isascii() and kw.isalpha() and len(kw) <= 3:
            if re.search(rf"\b{re.escape(kw)}\b", original_lower):
                add(kw)
        else:
            add(kw)

    return highlights[:12]


def get_advice(zone: str) -> list[str]:
    if zone == "scam":
        return list(SAFETY_ADVICE_SCAM)
    if zone == "suspicious":
        return list(SAFETY_ADVICE_SUSPICIOUS)
    return list(SAFETY_ADVICE_SAFE)
