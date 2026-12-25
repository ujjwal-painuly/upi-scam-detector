# Data Notes — Sources, Labeling Rules, Splits & Limitations

Data quality is the hardest part of Hinglish/Hindi scam detection — not the model architecture. This file documents every dataset source, license, labeling rule, and known gap honestly.

## 1. Sources & Licenses

| Source | Type | Rows (raw) | License | Role in Project |
|---|---|---:|---|---|
| [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida & Hidalgo, 2011) | Real English SMS (`ham` / `spam`) | 5,574 | CC BY 4.0 | Broad English SMS baseline coverage (`data/raw/SMSSpamCollection`, gitignored, fetched by `src/download_data.py`). |
| [bolewara/hinglish-scam-text-dataset](https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset) (Anuj Bolewar) | Mixed English + 63 hand-written Hinglish examples | ~3,787 | CC BY 4.0 | Supplemental phishing/fraud & Hinglish examples (`data/raw/hinglish_scam_hf.json`, gitignored). Large English overlap with UCI is deduplicated in `src/prepare_data.py`. |
| `data/curated/indian_upi_messages.csv` | **Curated synthetic** Indian UPI scenarios (`hinglish`, `hindi`, `english`) | 340 | MIT (this repo) | Fills missing modern Indian UPI scam patterns (KYC, electricity bill, collect-request PIN trap, digital arrest, APK, WFH job fee, loan fee, refund) + legitimate Indian bank/UPI/OTP warnings. Strictly flagged `is_synthetic=true`. |
| `data/curated/adversarial_cases.csv` | Dedicated Level-D evaluation list | 24 | MIT (this repo) | **Never trained on.** Tests `0TP`, `O T P`, `K.Y.C`, zero-width Unicode (`U+200B`/`U+200C`), negation attacks, Hindi+English mixed script, repeated chars, emoji-only, and legit OTP warnings. |

### Citations
- Almeida, T. & Hidalgo, J. (2011). *SMS Spam Collection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84
- Bolewar, A. *Hinglish Scam Text Dataset*. Hugging Face. https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset

## 2. Schema

Processed CSV (`data/processed/dataset.csv`):

`id, text, cleaned_text, label, scam_type, language, source, is_synthetic, template_id, split`

- `label`: `1` = Scam, `0` = Safe
- `scam_type`: `kyc`, `lottery`, `job`, `loan`, `electricity`, `refund`, `otp`, `other`, or `none` (when `label=0`)
- `language`: `english`, `hinglish`, or `hindi` (Devanagari script)
- `is_synthetic`: `true` for curated synthetic messages, `false` for public datasets
- `template_id`: groups paraphrases/variants of the same message family so they **never** split across train/val/test

## 3. Labeling Rules (Defined Before Labeling)

1. **Scam (`1`)**: tries to trick the user into sending money, paying an upfront fee/charge, sharing OTP/PIN/CVV/password, scanning a QR / entering UPI PIN to "receive" money, clicking a suspicious external link, calling a personal number under threat, or installing an APK/remote-control app.
2. **Safe (`0`)**: legitimate bank/UPI debit/credit alerts, OTP messages requested by the user (including messages containing safety warnings like *"OTP kisi ko mat batana"*), everyday chats between friends/family (even mentioning money like *"bhai 500 bhej de"*), and official educational advisories.
3. **Promotional spam but NOT scam**: legitimate brand offers/coupons/reminders (e.g., Swiggy/Zomato/Myntra sale alerts with no phishing link, no fee demand, and no personal mobile number) are labeled **Safe (`0`)** consistently across our curated data.
4. **Unsure**: never guessed — held out until verified.
5. **Privacy**: zero real personal phone numbers, names, OTPs, or bank account numbers are stored in this repository. All curated examples use masked/synthetic placeholders (`98XXXXXX01`, `XXXX1234`, `*.invalid`).

## 4. Cleaning & Privacy Normalization (`src/clean.py`)

Applied identically during data preparation, training, FastAPI inference, and browser JS inference:

1. Remove invisible zero-width/bidi Unicode characters (and record count).
2. Extract and replace URLs → `<URL>`, personal Indian mobile numbers → `<PHONE>`, currency amounts (`Rs 500`, `₹500`, `500/-`, `INR 1200`, `$50,000`) → `<AMOUNT>`. Toll-free `1800-...` and helpline `1930` are **excluded** from `<PHONE>` so legitimate bank alerts aren't penalized.
3. Lowercase ASCII copy (while preserving original text for display/highlighting).
4. Normalize adversarial obfuscations (`0TP` → `otp`, `O T P` → `otp`, `K.Y.C` → `kyc`, `P1N` → `pin`, `U.P.I` → `upi`, `P A N` → `pan`, `C V V` → `cvv`).
5. Collapse 3+ repeated letters down to 2 (`jaldiiii` → `jaldii`, preserving `call`/`free`/`account`).
6. Keep emojis and `!` intact as surface signals.

## 5. Splitting & Leakage Prevention

- **Exact normalized deduplication** runs across all three sources before splitting (curated > HF > UCI priority). This removes the heavy overlap between UCI and the Hugging Face dataset.
- **StratifiedGroupKFold (7 folds)** splits data ~70 / 15 / 15 (`5` train, `1` val, `1` test) while:
  - Keeping every `template_id` group strictly inside a single split (zero template leakage!).
  - Stratifying jointly on `(label, is_synthetic)` so real public SMS and curated Indian UPI examples remain balanced across splits.
- **Hard assertions** fail the build immediately if any `template_id` appears in two splits.
- **Honest subgroup reporting**: `docs/metrics/metrics.json` reports **both** overall test metrics, **real-only public subset** metrics, and **curated unseen-template subset** metrics separately.

## 6. Known Gaps & Honest Limitations

1. **Spam ≠ Scam mismatch**: UCI SMS Spam Collection is 2011 UK/Singapore SMS spam (ringtones, dating lines, contests) — NOT modern Indian UPI scams. Some UCI spam rows look unusual compared to Indian banking SMS.
2. **Low real-world Hinglish volume**: Only ~63 rows in the public HF dataset are real hand-written Hinglish. The 340 curated Indian UPI rows are synthetic — models trained partly on synthetic data can look optimistic on in-family templates even after `template_id` grouping!
3. **Weak `scam_type` labels on public English spam**: Public datasets only have binary labels (`0`/`1`), so `scam_type` on public English spam rows uses simple keyword heuristics. That's why we report Stage-2 Macro F1 **both** on all scam rows and on **curated human-labeled rows only**.
4. **No real phone-screen / sender-header context**: Production SMS/WhatsApp apps can also inspect sender IDs (`JD-HDFCBK` vs `+91-98...`), which raw pasted text lacks.
5. **Next data milestone**: Collect 300–500 consented, anonymized real-world Hinglish & regional-language SMS/WhatsApp messages (re-labeling 50 two days later to measure self-consistency / Cohen's kappa) and expand hard negatives (legitimate loan offers, real bank KYC reminders, real courier OTPs).
