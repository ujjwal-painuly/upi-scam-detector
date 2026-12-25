"""Unit tests for min-heap explainer, rules adversarial guard, and safety advice."""

from src.clean import clean_text
from src.explain import apply_rules_layer, get_advice, top_k_contributors
from src.features import extract_signals


def test_min_heap_top_k_matches_full_sort():
    contribs = [
        ("word:block", 0.8),
        ("word:kyc", 1.2),
        ("word:free", 0.4),
        ("sig:has_url", 0.95),
        ("word:urgent", 0.6),
        ("char:otp", 1.5),
        ("word:bhai", -0.7),
        ("sig:secret_negated", -1.1),
        ("word:swiggy", -0.3),
    ]
    top_pos = top_k_contributors(contribs, k=5, positive=True)
    expected_pos = sorted([(n, v) for n, v in contribs if v > 0], key=lambda x: x[1], reverse=True)[:5]
    assert top_pos == expected_pos

    top_neg = top_k_contributors(contribs, k=2, positive=False)
    expected_neg = sorted([(n, v) for n, v in contribs if v < 0], key=lambda x: x[1])[:2]
    assert top_neg == expected_neg


def test_negation_attack_gets_no_safe_discount():
    msg = "Aapka bank account block ho jayega! Turant link kholein http://neg-attack.invalid (Do not share OTP with anyone)."
    cleaned = clean_text(msg)
    sig = extract_signals(cleaned)
    adj = apply_rules_layer(cleaned, sig)
    assert adj.delta > 0, "Scammer appending OTP warning must NOT get a safe discount!"


def test_legit_otp_warning_gets_negative_discount():
    msg = "Aapka OTP 518293 hai. OTP kisi ko mat batana. Bank kabhi bhi OTP nahi maangta."
    cleaned = clean_text(msg)
    sig = extract_signals(cleaned)
    adj = apply_rules_layer(cleaned, sig)
    assert adj.delta < 0


def test_advice_mentions_helplines():
    scam_advice = " ".join(get_advice("scam"))
    assert "1930" in scam_advice
    assert "cybercrime.gov.in" in scam_advice
    assert "sancharsaathi.gov.in/sfc/" in scam_advice
