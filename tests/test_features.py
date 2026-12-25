"""Unit tests for domain signals, negation handling, and Aho-Corasick correctness."""

from src.clean import clean_text
from src.features import extract_signals
from src.keywords import AhoCorasick


def test_aho_corasick_matches_naive_search():
    patterns = [("otp", "sec"), ("tp", "part"), ("block", "urg"), ("bijli", "elec"), ("ब्लॉक", "hi")]
    ac = AhoCorasick()
    for pat, cat in patterns:
        ac.add_pattern(pat, cat)
    ac.build()

    text = "aapka otp aur bijli ब्लॉक block hoga"
    got = {(m.pattern, m.start, m.end) for m in ac.search(text)}
    expected = set()
    for pat, _ in patterns:
        start = 0
        while True:
            idx = text.find(pat, start)
            if idx == -1:
                break
            expected.add((pat, idx, idx + len(pat)))
            start = idx + 1
    assert got == expected


def test_legit_otp_warnings_are_negated_not_requests():
    cases = [
        "482910 is your OTP for login. Do NOT share OTP with anyone, even bank staff.",
        "Aapka OTP 518293 hai. OTP kisi ko mat batana!",
        "आपका OTP 612845 है। कृपया अपना OTP किसी को न बताएं।",
        "UPI safety tip: Never enter your UPI PIN to receive money or scan unknown QR codes.",
    ]
    for msg in cases:
        sig = extract_signals(clean_text(msg))
        assert sig.flags["asks_secret"] == 0.0, f"False asks_secret on: {msg}"
        assert sig.flags["secret_negated"] == 1.0, f"Missing secret_negated on: {msg}"
        assert sig.flags["collect_pin_trick"] == 0.0, f"False collect_pin_trick on: {msg}"


def test_active_otp_and_obfuscated_requests_detected():
    cases = [
        "0TP bhejo warna account block hoga!",
        "Sir please share your O T P immediately to unblock card.",
        "कृपया तुरंत अपना OTP बताएं अन्यथा खाता बंद हो जाएगा।",
    ]
    for msg in cases:
        sig = extract_signals(clean_text(msg))
        assert sig.flags["asks_secret"] == 1.0, f"Missed asks_secret on: {msg}"


def test_collect_pin_trick_detected():
    sig = extract_signals(clean_text("Paisa lene ke liye UPI PIN daalo! Accept collect request."))
    assert sig.flags["collect_pin_trick"] == 1.0


def test_electricity_and_apk_signals():
    sig = extract_signals(
        clean_text("Aaj raat bijli kat di jayegi! Download BillUpdate.apk from http://bit.ly/demo-apk or call 98XXXXXX11.")
    )
    assert sig.flags["electricity_threat"] == 1.0
    assert sig.flags["apk_mention"] == 1.0
    assert sig.flags["short_url"] == 1.0
    assert sig.flags["has_phone"] == 1.0


def test_negation_attack_still_preserves_phishing_signals():
    msg = "Aapka bank account block ho jayega! Turant link kholein http://neg-attack.invalid (Do not share OTP with anyone)."
    sig = extract_signals(clean_text(msg))
    assert sig.flags["kyc_threat_cue"] == 1.0
    assert sig.flags["has_url"] == 1.0
