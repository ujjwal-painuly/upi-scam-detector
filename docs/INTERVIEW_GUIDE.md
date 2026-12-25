# Interview & Concept Study Guide — UPI Scam Message Detector

Every design decision in this project has a clear mathematical, ML, or DSA reason. Use this guide to explain the entire system clearly in ~2 minutes during SDE/ML interviews.

---

## 1. Foundational Math Exercises (from the Roadmap)

### A. Why is an "always safe" model useless?
Suppose 95% of messages are `Safe` and 5% are `Scam`. A dummy model predicting `Safe` for every message achieves:
- **Accuracy** = 95% (looks impressive on paper!)
- **Precision** = 0 / 0 (undefined / 0)
- **Recall** = 0 / 5 = **0%** — misses *every single scam*!
- Users lose real money (100% false negative rate).

That's why our benchmark table explicitly includes `DummyClassifier(strategy="constant", constant=0)` and why we track **Precision, Recall, F1, PR-AUC, and Confusion Matrix**, never accuracy alone.

### B. Precision & Recall Worked Example
Suppose there are 100 real scams and the model catches 90 of them, while mistakenly flagging 10 safe messages as scam:
- `TP = 90`, `FN = 10`, `FP = 10`
- **Precision** = `TP / (TP + FP) = 90 / (90 + 10) = 0.90 (90%)`
- **Recall** = `TP / (TP + FN) = 90 / (90 + 10) = 0.90 (90%)`
- **F1** = `2 * (P * R) / (P + R) = 0.90 (90%)`

### C. Hand-Calculated TF-IDF Example (`"block"`)
Take 3 short messages (`N = 3`):
1. `d1`: `"account block kyc link"` (4 words)
2. `d2`: `"block block urgent call"` (4 words)
3. `d3`: `"chai peene chalte hain"` (4 words)

`"block"` appears in `df("block") = 2` documents (`d1`, `d2`). Using standard textbook formula $w(t, d) = tf(t, d) \times \log\frac{N}{df(t)}$:
- `idf("block") = ln(3 / 2) ≈ 0.4055`
- In `d1`: `tf = 1/4 = 0.25` → `w = 0.25 × 0.4055 ≈ 0.1014`
- In `d2`: `tf = 2/4 = 0.50` → `w = 0.50 × 0.4055 ≈ 0.2027`
- In `d3`: `tf = 0` → `w = 0`

(Note: `scikit-learn` uses smoothed IDF $\ln\frac{1+N}{1+df} + 1$, sublinear TF `1 + ln(raw_tf)` when enabled, and L2 row normalization — exact same math implemented in both Python and `web/model_engine.js`!)

---

## 2. DSA Connections Used Directly in This Codebase

| Problem | Naive Approach | What We Built | Time Complexity |
|---|---|---|---|
| Scanning a message for K scam phrases | Run `phrase in text` loop K times | **Aho-Corasick** (`src/keywords.py`): Trie + BFS failure links | `O(N + M + Z)` instead of `O(K · N)` |
| Finding top-5 contributing features | Sort all N active features | **Fixed-size Min-Heap** (`heapq` in `src/explain.py`, `MinHeap` in `web/model_engine.js`) | `O(N log 5)` instead of `O(N log N)` |
| Sliding-window rate limiting | Scan full request history | Per-IP `collections.deque` expiring old timestamps | Amortized `O(1)` per request |

---

## 3. All 8 Interview Questions — Crisp Answers

### Q1. Why isn't accuracy enough here?
Because scam detection is **class-imbalanced** and **asymmetric-cost**. Predicting "Safe" everywhere gives high accuracy on imbalanced datasets while catching 0% of fraud. A **false negative** (scam called Safe) risks direct financial loss; a **false positive** (legit bank OTP called Scam) erodes user trust. So we measure Precision, Recall, F1, PR-AUC, and inspect the confusion matrix directly.

### Q2. Where could data leakage happen, and how did you prevent it?
Three places:
1. **Cross-dataset duplicates**: `bolewara/hinglish-scam-text-dataset` overlaps heavily with UCI SMS Spam Collection. Solution: normalize + deduplicate globally **before** splitting.
2. **Template paraphrases across splits**: minor amount/bank edits of the same scam message could land in both train and test. Solution: assign `template_id` groups and split via `StratifiedGroupKFold` with hard disjointness assertions.
3. **Vectorizer/threshold leakage**: fitting TF-IDF or tuning thresholds on test inflates scores. Solution: fit vectorizers strictly on `train` (or inside sklearn `Pipeline`), tune 3-zone thresholds strictly on `val`, and evaluate `test` once.

### Q3. What is the difference between TF-IDF and transformer embeddings (like MuRIL)?
- **TF-IDF** is a sparse bag-of-n-grams count representation weighted by rarity. It's fast, runs in the browser with zero GPU, and is directly interpretable (`x_i * w_i` per word/char n-gram). Its weakness: it doesn't truly understand word order or deep semantics.
- **Transformer embeddings (MuRIL)** use self-attention over subword tokens pre-trained on 17 Indian languages and their Romanized forms. They capture context and paraphrasing much better, at the cost of higher memory, latency, GPU fine-tuning, and harder explainability (LIME/SHAP instead of direct linear weights).

### Q4. How did you choose the thresholds?
We didn't blindly use `0.50`. We calibrated **three zones** strictly on the **validation set**:
- `scam_threshold`: maximizes validation F1.
- `suspicious_threshold`: targets ≥96% validation recall so borderline scams surface an amber *"Shak hai, dhyan se"* warning instead of slipping through silently as Safe.

### Q5. How did you handle Hinglish spelling variations and adversarial obfuscations?
Two layers:
1. **Character WB n-grams (3–5)** so variants like `paisa`, `paise`, `pese` share overlapping slices (`pais`, `aise`, `pes`).
2. **Shared adversarial normalizer (`src/clean.py`)**: strips invisible zero-width Unicode (`U+200B`, `U+200C`, etc.), collapses repeated letters (`jaldiiii` → `jaldii`), and canonicalizes spaced/dotted/leetspeak terms (`0TP` → `otp`, `O T P` → `otp`, `K.Y.C` → `kyc`, `P1N` → `pin`).
Plus a dedicated `adversarial_cases.csv` stress test list that is **never trained on**.

### Q6. What happens to the user if the model is wrong?
- **False negative**: user may click a phishing link or share OTP/PIN and lose money. Mitigations: 3-zone *Suspicious* buffer, explicit high-precision rules (collect-request PIN trick, APK + urgency, negation-attack hardening), clear disclaimer that *"Safe" ≠ 100% guarantee*, and **1930 / cybercrime.gov.in / Chakshu** links.
- **False positive**: user ignores warnings after real bank OTPs get flagged. Mitigations: clause-level negation detection (*"OTP kisi ko mat batana"*), toll-free `1800` exclusion from `<PHONE>`, and keeping domain features bounded in `[0, 1]` instead of `StandardScaler` so absent risk flags contribute `0`.

### Q7. If traffic grew to 100,000 requests/day (or per minute), what would you change?
- Keep inference stateless and horizontally scaled behind a load balancer / reverse proxy (or push the lightweight TF-IDF model directly to the browser/edge CDN as our GitHub Pages demo already does!).
- Cache repeated normalized hashes cautiously (avoiding storing PII).
- Replace in-memory rate limiter with Redis-backed token bucket.
- Separate slow transformer (MuRIL) behind a two-stage cascade: run fast TF-IDF+LR first (<1 ms); invoke MuRIL only on borderline *Suspicious* scores to cut GPU cost by 80–90%.
- Add structured metrics (latency p95/p99, zone distribution drift, error rates) without logging raw message text.

### Q8. How will you catch new scam patterns over time?
- Monitor **drift** in `Suspicious` score ratio, unknown URL hosts, and masked opt-in user feedback (`POST /feedback`).
- **Never auto-train blindly on user feedback** (attackers can poison labels!). Use human-reviewed feedback to add new `template_id` groups, re-run the leakage-free benchmark, verify against `adversarial_cases.csv`, and compare candidate models on the same frozen test slice before shipping.
- Track emerging NPCI/CyberDost advisories (e.g., new remote-access APKs, digital arrest scripts, e-challan variants) and update the rules + Aho-Corasick lexicon cleanly.
