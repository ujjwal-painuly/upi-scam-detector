"""Unit tests for text cleaning, entity replacement, and adversarial normalization."""

from src.clean import clean_text, extract_char_wb_ngrams, tokenize_words


def test_replaces_urls_phones_and_amounts():
    raw = "Pay Rs 500 or ₹1,250.50 or 999/- now at http://bit.ly/demo-kyc or call 98XXXXXX01!"
    res = clean_text(raw)
    assert "<URL>" in res.cleaned
    assert "<PHONE>" in res.cleaned
    assert res.cleaned.count("<AMOUNT>") == 3
    assert res.has_short_url is True
    assert res.exclamation_count == 1
    assert res.original == raw


def test_toll_free_number_not_flagged_as_personal_phone():
    res = clean_text("HDFC Bank: Rs. 500 debited. Not you? Call 1800-202-6161 or 1930.")
    assert len(res.phones) == 0
    assert "<AMOUNT>" in res.cleaned


def test_collapses_repeated_letters_and_preserves_double_letters():
    res = clean_text("Freeeee call account block jaldiiiiiii!!")
    assert "free" in res.cleaned
    assert "call" in res.cleaned
    assert "account" in res.cleaned
    assert "jaldii" in res.cleaned
    assert "!!" in res.cleaned


def test_normalizes_obfuscations():
    assert "otp" in clean_text("0TP bhejo abhi").cleaned
    assert "otp" in clean_text("Share your O T P now").cleaned
    assert "kyc" in clean_text("Update your K.Y.C today").cleaned
    assert "pin" in clean_text("Enter P1N now").cleaned
    assert "upi" in clean_text("Your U.P.I ID is blocked").cleaned

    obf = clean_text("0TP aur K.Y.C bhejo")
    assert "otp" in obf.obfuscated_hits
    assert "kyc" in obf.obfuscated_hits


def test_strips_zero_width_characters():
    raw = "Aapka O\u200bT\u200bP aur K\u200cY\u200cC share karo"
    res = clean_text(raw)
    assert res.zero_width_count == 4
    assert "otp" in res.cleaned
    assert "kyc" in res.cleaned


def test_preserves_devanagari_words_and_atomic_tokens():
    res = clean_text("आपका खाता ब्लॉक हो जाएगा <URL> तुरंत!")
    tokens = tokenize_words(res.cleaned)
    assert "आपका" in tokens
    assert "खाता" in tokens
    assert "ब्लॉक" in tokens
    assert res.has_devanagari is True


def test_emoji_only_does_not_crash():
    res = clean_text("😀🔥👍")
    assert res.cleaned == "😀🔥👍"
    assert res.exclamation_count == 0
    assert res.caps_ratio == 0.0


def test_char_wb_ngrams_matches_padded_slices():
    grams = extract_char_wb_ngrams("paisa", min_n=3, max_n=5)
    assert " pa" in grams
    assert "ais" in grams
    assert "sa " in grams
    assert "paisa" in grams
