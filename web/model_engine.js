/**
 * Exact JavaScript port of the Python inference pipeline:
 * - `src/clean.py`
 * - `src/features.py`
 * - `src/explain.py` (including fixed-size MinHeap top-5 contributors: O(N log K))
 * - `src/predictor.py` (Word TF-IDF + Char-WB 3..5 TF-IDF + 20 Signals + LR + Softmax Stage-2 + Rules)
 *
 * Parity against Python is verified automatically by `tests/test_js_parity.mjs`.
 * Works identically in browser (GitHub Pages) and Node.js (ESM).
 */

export const MAX_TEXT_LENGTH = 2000;

export const FEATURE_NAMES = [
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
];

const FEATURE_LABELS = {
  has_url: "Contains an external link",
  short_url: "Contains a shortened/hidden link",
  has_phone: "Contains a personal mobile number",
  has_amount: "Mentions a money amount",
  asks_secret: "Asks to share/enter OTP, PIN, CVV, or password",
  secret_negated: "Contains a safety warning NOT to share OTP/PIN",
  urgency_count_scaled: "Uses urgency/deadline pressure",
  apk_mention: "Mentions APK or remote-control app (AnyDesk/etc.)",
  collect_pin_trick: "Asks to enter PIN or scan QR to receive money",
  electricity_threat: "Threatens electricity/power disconnection",
  lottery_cue: "Lottery/prize lure with fee or contact request",
  job_fee_cue: "Part-time/WFH job asking for fee/link/contact",
  loan_fee_cue: "Instant loan lure with upfront charge/APK",
  refund_cue: "Accidental transfer/refund lure",
  kyc_threat_cue: "KYC/PAN/account block threat with link or phone",
  threat_impersonation_cue: "Impersonates police/CBI/customs/TRAI/challan",
  obfuscated_flag: "Uses obfuscated spelling (e.g., 0TP, O T P, K.Y.C, zero-width)",
  exclamation_scaled: "Uses multiple exclamation marks",
  caps_ratio: "Heavy use of ALL CAPS",
  has_devanagari: "Written in Devanagari (Hindi) script",
};

const ZERO_WIDTH_RE = /[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF]/g;
const URL_RE = /(?:https?:\/\/|www\.)[^\s<>"')]+|\b(?:bit\.ly|tinyurl\.com|cutt\.ly|rb\.gy|is\.gd|t\.co|shorturl\.at|goo\.gl|tiny\.cc)\/[^\s<>"')]+/gi;
const SHORT_URL_HOSTS = [
  "bit.ly", "tinyurl.com", "cutt.ly", "rb.gy", "is.gd",
  "t.co", "shorturl.at", "goo.gl", "tiny.cc", "ow.ly", "rebrand.ly",
];
// JS lookbehind works identically in modern browsers & Node 24.
const PHONE_RE = /(?<!\d)(?:\+?91[\s\-]?)?(?:[6-9]\d{9}|[6-9]\d[xX\*]{6}\d{2})(?!\d)/g;
const TOLL_FREE_RE = /(?<!\d)(?:1800[\s\-]?\d{3}[\s\-]?\d{3,4}|1930)(?!\d)/;
const AMOUNT_RE = /(?:₹|\brs\.?\s*|\binr\s*|\$)\s*\d[\d,]*(?:\.\d{1,2})?(?:\s*(?:lakh|lac|cr|crore|k))?\b|\b\d[\d,]*\s*\/-/gi;
const EMAIL_RE = /[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}/g;
const OTP_DIGITS_RE = /\b\d{4,12}\b/g;
const REPEAT_LETTER_RE = /([a-z])\1{2,}/g;
const DEVANAGARI_RE = /[\u0900-\u097F]/;
const TOKEN_RE = /<[A-Z]+>|[a-z0-9\u0900-\u097F]+/g;

const OBFUSCATION_RULES = [
  [/\b0\s*\.?\s*t\s*\.?\s*p\b/gi, "otp"],
  [/\bo[\s._\-]+t[\s._\-]+p\b/gi, "otp"],
  [/\bk[\s._\-]+y[\s._\-]+c\b/gi, "kyc"],
  [/\bp[\s._\-]*[1i][\s._\-]*n\b/gi, "pin"],
  [/\bu[\s._\-]+p[\s._\-]+i\b/gi, "upi"],
  [/\bp[\s._\-]+a[\s._\-]+n\b/gi, "pan"],
  [/\bc[\s._\-]+v[\s._\-]+v\b/gi, "cvv"],
  [/\bm[\s._\-]+p[\s._\-]+i[\s._\-]+n\b/gi, "mpin"],
];

const KEYWORD_CATEGORIES = {
  urgency: [
    "urgent", "immediately", "turant", "abhi", "jaldi", "jaldii", "aaj hi", "aaj raat",
    "tonight", "within 1 hour", "within 24", "2 ghante", "1 ghante", "24 ghante",
    "30 minute", "final notice", "last chance", "antim",
    "तुरंत", "अभी", "आज रात", "चेतावनी", "अंतिम",
  ],
  apk: [
    ".apk", "apk", "anydesk", "teamviewer", "quicksupport", "rustdesk",
    "app install", "install karein", "download our", "ऐप इंस्टॉल",
  ],
  electricity: [
    "bijli", "electricity", "power supply", "power will be cut", "disconnected tonight",
    "disconnect ho jayega", "light kat", "kat di jayegi", "kat jayegi",
    "discom", "upcl", "bses", "msedcl", "cesc", "smart meter", "electricity meter",
    "बिजली", "कनेक्शन कट", "काट दी जाएगी",
  ],
  lottery: [
    "lottery", "kbc", "lucky draw", "inaam", "bumper prize", "mega prize",
    "won rs", "you have won", "you won", "jeete hain", "jeet chuka", "scratch card",
    "लॉटरी", "इनाम", "लकी ड्रॉ", "करोड़पति", "जीते हैं",
  ],
  job: [
    "work from home", "part time", "part-time", "ghar baithe", "daily income",
    "kamao", "kamayein", "kamai", "registration fee", "joining fee", "training fee",
    "prepaid task", "video like", "telegram task", "typing job",
    "घर बैठे", "पार्ट टाइम", "रजिस्ट्रेशन फीस", "आवेदन शुल्क",
  ],
  loan: [
    "instant loan", "personal loan", "mudra loan", "loan approved", "pre-approved",
    "bina cibil", "no documents", "zero paperwork", "processing fee", "processing charge",
    "file charge", "insurance fee", "stamp duty",
    "पर्सनल लोन", "मुद्रा लोन", "तुरंत लोन", "प्रोसेसिंग फीस", "फाइल चार्ज",
  ],
  refund: [
    "galti se", "accidentally", "by mistake", "wapas bhej", "return kar",
    "send it back", "lauta den", "refund pending", "pending refund", "refund alert",
    "tax refund", "double debit", "qr code scan", "qr scan", "scan karke",
    "गलती से", "रिफंड", "लौटा दें", "वापस भेज", "क्यूआर",
  ],
  kyc: [
    "kyc", "re-kyc", "rekyc", "केवाईसी", "pan card", "pan update", "aadhaar", "aadhar",
    "account block", "account blocked", "account freeze", "account suspended",
    "khata band", "band ho jayega", "block ho jayega", "dormant", "deactivated", "deactivate",
    "ब्लॉक हो जाएगा", "सस्पेंड", "खाता बंद", "पैन कार्ड", "आधार",
  ],
  threat_impersonation: [
    "digital arrest", "cbi", "police notice", "arrest warrant", "customs",
    "custom officer", "illegal parcel", "trai", "sim block", "challan", "echallan", "e-challan",
    "डिजिटल अरेस्ट", "गैर-कानूनी", "चालान", "पुलिस",
  ],
  fee_hint: ["fee", "charge", "deposit", "advance", "शुल्क", "फीस", "जमा करें"],
  negation_warning: [
    "do not share", "don't share", "never share", "never disclose", "not share",
    "never ask", "never asks", "never enter", "never install", "never click",
    "do not trust", "do not respond", "kisi ko mat", "kisi ko na",
    "kisi ke saath share na", "kisi ke bhi saath share mat", "share mat",
    "share na kare", "mat batana", "mat batao", "mat dena", "na bataye",
    "na batayein", "nahi batana", "kabhi nahi maangta", "kabhi nahi lagta",
    "साझा न करें", "न बताएं", "मत बता", "नहीं मांगता", "सावधानी",
    "suraksha sujhav", "safety tip", "safety alert", "advisory", "reminder",
    "only with the delivery partner", "no urgency", "official branch",
    "official bank app", "cybercrime.gov.in",
  ],
};

const SECRET_TERM_RE = /\b(?:otp|pin|mpin|cvv|password)\b|ओटीपी|पिन|सीवीवी|पासवर्ड/i;
const SECRET_REQUEST_RE = /\b(?:batao|bata do|bataiye|bata dein|bata dijiye|bhej|bhejo|bhejein|send|share|forward|tell|give|provide|reply|enter|daalo|daal do|daalein|dalen|daalna|bharein|submit|verify|de do|unlock|disclose)\b|बताएं|बताइए|बता दीजिए|भेजें|डालें|साझा करें/i;
const COLLECT_PIN_RE = /(?:(?:receive|credit|refund|cashback|paisa\s+lene|paise\s+lene|paise\s+paane|पैसे\s+लेने|पैसे\s+पाने|पैसे\s+प्राप्त|रिफंड\s+लेने).{0,80}(?:upi\s*pin|pin|पिन|collect\s+request|qr))|(?:(?:collect\s+request|collect\s+notification|qr\s*(?:code|पे|पर|कोड)).{0,60}(?:pin|पिन|accept|daal|enter|डाल))|(?:(?:pin|पिन)\s*(?:daal|enter|डाल).{0,50}(?:receive|credit|refund|cashback|lene|आ\s+जाएंगे))/i;
const EDUCATIONAL_NEGATION_RE = /never\s+(?:enter|share|scan|click|install)|do\s+not\s+(?:share|enter|click|trust|respond)|kabhi\s+nahi\s+(?:lagta|maangta)|mat\s+(?:dena|batana|karna|daalo)|कदापि\s+न|कभी\s+नहीं|साझा\s+न\s+करें|न\s+करें|न\s+बताएं/i;

const SCAM_TYPE_PATTERNS = {
  kyc: ["kyc", "re-kyc", "pan", "aadhaar", "aadhar", "dormant", "yono", "netbanking", "केवाईसी", "पैन", "आधार"],
  lottery: ["lottery", "kbc", "lucky draw", "inaam", "prize", "won", "jeete", "scratch card", "लॉटरी", "इनाम", "करोड़पति"],
  job: ["job", "work from home", "part time", "part-time", "ghar baithe", "salary", "hiring", "telegram", "task", "typing", "घर बैठे", "नौकरी", "जॉब"],
  loan: ["loan", "mudra", "cibil", "disburse", "sanction", "emi", "credit limit", "लोन", "ब्याज"],
  electricity: ["bijli", "electricity", "power", "meter", "upcl", "bses", "msedcl", "discom", "light kat", "gas bill", "बिजली"],
  refund: ["refund", "galti se", "accidentally", "by mistake", "wapas", "lauta", "cashback", "return kar", "double debit", "गलती से", "रिफंड", "लौटा"],
  otp: ["otp", "pin", "mpin", "cvv", "6 digit", "6-digit", "4 digit", "4-digit", "verification code", "sms code", "ओटीपी", "पिन", "सीवीवी"],
};

const SAFETY_ADVICE_SCAM = [
  "Kabhi bhi apna UPI PIN, OTP, CVV, ya password kisi ke saath share mat karein. UPI PIN sirf paisa bhejne ke liye hota hai, lene ke liye kabhi nahi.",
  "Message mein diye gaye link pe click mat karein aur koi APK/remote-control app install mat karein.",
  "Verify karna ho toh bank ya bijli vibhag ke official app ya official helpline number se khud call karein.",
  "Agar paisa chala gaya hai, turant 1930 pe call karein ya https://cybercrime.gov.in/ par report karein.",
  "Shak wale message/call ko Chakshu portal (https://sancharsaathi.gov.in/sfc/) par report kar sakte hain.",
];

const SAFETY_ADVICE_SUSPICIOUS = [
  "Is message pe turant action mat lo. Pehle official app ya branch/helpline se verify karo.",
  "Kisi bhi unknown link, QR code, ya personal mobile number par paisa/OTP/PIN mat bhejo.",
  "Agar fraud ka shak pakka lage toh Chakshu (https://sancharsaathi.gov.in/sfc/) par report karein.",
];

const SAFETY_ADVICE_SAFE = [
  "Abhi koi strong scam signal nahi mila, par phir bhi OTP/PIN/CVV kabhi kisi ke saath share mat karein.",
  "Agar kisi bhi transaction mein shak ho toh official bank app check karein aur paisa katne par 1930 par call karein.",
];

const DISCLAIMER =
  "'Safe' ka matlab 100% guarantee nahi hai. Ye tool sirf probabilistic ML model aur rules se madad karta hai; " +
  "decision lene se pehle hamesha official app ya bank helpline se verify karein.";

/** Fixed-size binary min-heap for O(N log K) top-K feature contribution selection. */
class MinHeap {
  constructor() {
    this.data = [];
  }
  get size() {
    return this.data.length;
  }
  peek() {
    return this.data[0];
  }
  push(item) {
    this.data.push(item);
    this._siftUp(this.data.length - 1);
  }
  replaceTop(item) {
    this.data[0] = item;
    this._siftDown(0);
  }
  _siftUp(i) {
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (this.data[p][0] <= this.data[i][0]) break;
      [this.data[p], this.data[i]] = [this.data[i], this.data[p]];
      i = p;
    }
  }
  _siftDown(i) {
    const n = this.data.length;
    while (true) {
      let smallest = i;
      const l = 2 * i + 1;
      const r = 2 * i + 2;
      if (l < n && this.data[l][0] < this.data[smallest][0]) smallest = l;
      if (r < n && this.data[r][0] < this.data[smallest][0]) smallest = r;
      if (smallest === i) break;
      [this.data[i], this.data[smallest]] = [this.data[smallest], this.data[i]];
      i = smallest;
    }
  }
}

export function topKContributors(contributions, k = 5, positive = true) {
  const heap = new MinHeap();
  for (const [name, value] of contributions) {
    if (positive && value <= 0) continue;
    if (!positive && value >= 0) continue;
    const mag = positive ? value : -value;
    if (heap.size < k) {
      heap.push([mag, name]);
    } else if (mag > heap.peek()[0]) {
      heap.replaceTop([mag, name]);
    }
  }
  return heap.data
    .sort((a, b) => b[0] - a[0])
    .map(([mag, name]) => [name, positive ? mag : -mag]);
}

function round(val, decimals = 4) {
  const f = 10 ** decimals;
  return Math.round(val * f) / f;
}

function findShortUrl(urls) {
  for (const u of urls) {
    const low = u.toLowerCase();
    for (const host of SHORT_URL_HOSTS) {
      if (low.includes(`://${host}`) || low.startsWith(`www.${host}`) || low.startsWith(`${host}/`)) {
        return true;
      }
    }
  }
  return false;
}

function calcCapsRatio(text) {
  let letters = 0;
  let upper = 0;
  for (const ch of text) {
    if (ch >= "A" && ch <= "Z") {
      letters++;
      upper++;
    } else if (ch >= "a" && ch <= "z") {
      letters++;
    }
  }
  return letters < 6 ? 0.0 : upper / letters;
}

export function maskPii(text) {
  return String(text || "")
    .replace(URL_RE, "<URL>")
    .replace(EMAIL_RE, "<EMAIL>")
    .replace(PHONE_RE, "<PHONE>")
    .replace(OTP_DIGITS_RE, "<NUM>")
    .trim();
}

export function cleanText(text) {
  const original = text == null ? "" : String(text);
  const zwMatches = original.match(ZERO_WIDTH_RE);
  const zero_width_count = zwMatches ? zwMatches.length : 0;
  const noZw = original.replace(ZERO_WIDTH_RE, "");

  const exclamation_count = (noZw.match(/!/g) || []).length;
  const caps_ratio = calcCapsRatio(noZw);
  const has_devanagari = DEVANAGARI_RE.test(noZw);

  const urls = noZw.match(URL_RE) || [];
  const has_short_url = findShortUrl(urls);
  const phones = noZw.match(PHONE_RE) || [];
  const amounts = noZw.match(AMOUNT_RE) || [];

  let replaced = noZw
    .replace(URL_RE, " __CF_URL__ ")
    .replace(PHONE_RE, " __CF_PHONE__ ")
    .replace(AMOUNT_RE, " __CF_AMOUNT__ ")
    .toLowerCase();

  const hitsSet = new Set();
  for (const [pattern, replacement] of OBFUSCATION_RULES) {
    pattern.lastIndex = 0;
    const matches = replaced.match(pattern);
    if (matches && matches.length > 0) {
      if (replacement === "pin") {
        const suspicious = matches.filter((m) => m.toLowerCase() !== "pin");
        if (suspicious.length > 0) {
          hitsSet.add(replacement);
          replaced = replaced.replace(pattern, ` ${replacement} `);
        }
      } else {
        hitsSet.add(replacement);
        replaced = replaced.replace(pattern, ` ${replacement} `);
      }
    }
  }
  const obfuscated_hits = [...hitsSet].sort();

  const collapsed = replaced.replace(REPEAT_LETTER_RE, "$1$1");
  const normalized = collapsed
    .replace(/__cf_url__/g, "<URL>")
    .replace(/__cf_phone__/g, "<PHONE>")
    .replace(/__cf_amount__/g, "<AMOUNT>");

  const cleaned = normalized.replace(/\s+/g, " ").trim();
  return {
    original,
    cleaned,
    urls,
    has_short_url,
    phones,
    amounts,
    obfuscated_hits,
    zero_width_count,
    has_devanagari,
    exclamation_count,
    caps_ratio,
  };
}

export function tokenizeWords(text) {
  return text.match(TOKEN_RE) || [];
}

export function extractCharWbNgrams(text, minN = 3, maxN = 5) {
  const grams = [];
  for (const word of text.split(/\s+/)) {
    if (!word) continue;
    const padded = ` ${word} `;
    const len = padded.length;
    for (let n = minN; n <= maxN; n++) {
      if (len < n) continue;
      for (let i = 0; i <= len - n; i++) {
        grams.push(padded.slice(i, i + n));
      }
    }
  }
  return grams;
}

function isNegatedSecretContext(text) {
  if (EDUCATIONAL_NEGATION_RE.test(text)) return true;
  const low = text.toLowerCase();
  const phrases = [
    "kisi ko mat", "kisi ko na", "kisi ke saath share na", "share na kare",
    "share mat", "mat batana", "na batayein", "na bataye", "nahi batana",
    "don't share", "do not share", "never share", "never disclose",
    "साझा न करें", "न बताएं", "मत बता",
  ];
  return phrases.some((p) => low.includes(p));
}

function checkSecretIntent(cleanedText) {
  const clauses = cleanedText.split(/[.!?\n;|()।]+/);
  let asksSecret = false;
  let hasNegatedWarning = false;
  for (const clause of clauses) {
    if (!SECRET_TERM_RE.test(clause)) continue;
    if (isNegatedSecretContext(clause)) {
      hasNegatedWarning = true;
      continue;
    }
    if (SECRET_REQUEST_RE.test(clause)) {
      asksSecret = true;
    }
  }
  return [asksSecret, hasNegatedWarning];
}

export function extractSignals(cleaned) {
  const text = cleaned.cleaned;
  const lower = text.toLowerCase();

  const catHits = {};
  for (const [cat, words] of Object.entries(KEYWORD_CATEGORIES)) {
    const matched = words.filter((w) => lower.includes(w));
    if (matched.length > 0) catHits[cat] = matched;
  }

  const has_url = cleaned.urls.length > 0 ? 1 : 0;
  const short_url = cleaned.has_short_url ? 1 : 0;
  const has_phone = cleaned.phones.length > 0 ? 1 : 0;
  const has_amount = cleaned.amounts.length > 0 ? 1 : 0;
  const has_official_toll_free_only = cleaned.phones.length === 0 && TOLL_FREE_RE.test(cleaned.original);

  let [asksSecretBool, secretNegatedBool] = checkSecretIntent(text);
  const rawCollectHit = COLLECT_PIN_RE.test(text);
  const globalWarningOnly = Boolean(
    catHits.negation_warning &&
    !has_url &&
    !has_phone &&
    !catHits.apk &&
    !asksSecretBool &&
    isNegatedSecretContext(text)
  );
  const collect_pin_trick = rawCollectHit && !globalWarningOnly ? 1 : 0;

  if (!secretNegatedBool && catHits.negation_warning && SECRET_TERM_RE.test(text)) {
    secretNegatedBool = true;
  }

  const urgencyCount = catHits.urgency ? catHits.urgency.length : 0;
  const urgency_count_scaled = Math.min(urgencyCount / 3.0, 1.0);

  const apk_mention = catHits.apk ? 1 : 0;
  const electricity_threat = catHits.electricity && (catHits.urgency || has_phone || has_url || apk_mention) ? 1 : 0;
  const lottery_cue = catHits.lottery && (catHits.fee_hint || has_amount || has_url || has_phone) ? 1 : 0;
  const job_fee_cue = catHits.job && (catHits.fee_hint || has_url || has_phone || has_amount) ? 1 : 0;
  const loan_fee_cue = catHits.loan && (catHits.fee_hint || has_url || has_phone || apk_mention) ? 1 : 0;
  const refund_cue = catHits.refund && (has_phone || has_url || asksSecretBool || collect_pin_trick || has_amount) ? 1 : 0;
  const kyc_threat_cue = catHits.kyc && (catHits.urgency || has_url || has_phone || apk_mention) ? 1 : 0;
  const threat_impersonation_cue = catHits.threat_impersonation ? 1 : 0;
  const obfuscated_flag = cleaned.obfuscated_hits.length > 0 || cleaned.zero_width_count > 0 ? 1 : 0;
  const exclamation_scaled = Math.min(cleaned.exclamation_count / 3.0, 1.0);
  const caps_ratio = cleaned.caps_ratio;
  const has_devanagari = cleaned.has_devanagari ? 1 : 0;

  const flags = {
    has_url,
    short_url,
    has_phone,
    has_amount,
    asks_secret: asksSecretBool ? 1 : 0,
    secret_negated: secretNegatedBool ? 1 : 0,
    urgency_count_scaled: round(urgency_count_scaled, 4),
    apk_mention,
    collect_pin_trick,
    electricity_threat,
    lottery_cue,
    job_fee_cue,
    loan_fee_cue,
    refund_cue,
    kyc_threat_cue,
    threat_impersonation_cue,
    obfuscated_flag,
    exclamation_scaled: round(exclamation_scaled, 4),
    caps_ratio: round(caps_ratio, 4),
    has_devanagari,
  };

  const vector = FEATURE_NAMES.map((k) => Number(flags[k]));
  const riskKws = new Set();
  for (const [cat, words] of Object.entries(catHits)) {
    if (cat === "negation_warning") continue;
    for (const w of words) riskKws.add(w);
  }
  return {
    vector,
    flags,
    matched_categories: catHits,
    matched_keywords: [...riskKws].sort(),
    has_official_toll_free_only,
  };
}

function applyRulesLayer(cleaned, signals) {
  const f = signals.flags;
  let delta = 0.0;
  const reasons = [];

  if (f.collect_pin_trick) {
    delta += 0.34;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Paisa/refund lene ke liye PIN ya QR scan maang raha hai — UPI PIN sirf bhejne ke liye hota hai.",
      impact: 0.34,
    });
  }
  if (f.asks_secret) {
    const boost = f.has_url || f.has_phone || f.urgency_count_scaled > 0 || f.obfuscated_flag ? 0.24 : 0.16;
    delta += boost;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "OTP, PIN, CVV ya password share/forward karne ke liye bol raha hai.",
      impact: boost,
    });
  }
  if (f.apk_mention && (f.has_url || f.urgency_count_scaled > 0 || f.has_phone || f.electricity_threat || f.loan_fee_cue || f.threat_impersonation_cue)) {
    delta += 0.26;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "APK ya remote-access app (jaise AnyDesk/TeamViewer) install karne ko bol raha hai.",
      impact: 0.26,
    });
  }
  if (f.obfuscated_flag && (f.asks_secret || f.has_url || f.urgency_count_scaled > 0 || f.kyc_threat_cue || f.collect_pin_trick)) {
    delta += 0.16;
    const hits = cleaned.obfuscated_hits.length ? cleaned.obfuscated_hits.join(", ") : "hidden unicode";
    reasons.push({
      source: "rule",
      direction: "scam",
      text: `Shabdon ko tod-marod kar filter se bachne ki koshish (${hits}).`,
      impact: 0.16,
    });
  }
  if (f.short_url && (f.urgency_count_scaled > 0 || f.kyc_threat_cue || f.lottery_cue || f.refund_cue || f.electricity_threat)) {
    delta += 0.12;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Urgency ya dhamki ke saath shortened/chhupa hua link diya gaya hai.",
      impact: 0.12,
    });
  }
  if (f.electricity_threat && (f.has_phone || f.apk_mention || f.has_url)) {
    delta += 0.18;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Aaj raat bijli katne ki dhamki ke saath personal number/link/APK diya hai.",
      impact: 0.18,
    });
  }
  if (f.kyc_threat_cue && (f.has_url || f.has_phone)) {
    delta += 0.12;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Account block/KYC threat ke saath external link ya personal number hai.",
      impact: 0.12,
    });
  }
  if (f.threat_impersonation_cue && (f.has_phone || f.has_amount || f.has_url || f.apk_mention)) {
    delta += 0.15;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Police/CBI/customs/TRAI/e-challan ka dar dikha kar paisa/call/app maang raha hai.",
      impact: 0.15,
    });
  }
  if (f.job_fee_cue && (cleaned.cleaned.includes("fee") || cleaned.cleaned.includes("charge") || cleaned.cleaned.includes("deposit") || cleaned.cleaned.includes("शुल्क") || cleaned.cleaned.includes("फीस") || f.has_amount)) {
    delta += 0.14;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Part-time/WFH job mein pehle registration fee ya deposit maanga ja raha hai.",
      impact: 0.14,
    });
  }
  if (f.loan_fee_cue) {
    delta += 0.14;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Instant/pre-approved loan ke liye advance processing/file charge ya APK maanga hai.",
      impact: 0.14,
    });
  }
  if (f.lottery_cue && (f.has_amount || f.has_phone || f.has_url)) {
    delta += 0.14;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Lottery/inaam claim karne ke liye fee, link, ya contact maanga hai.",
      impact: 0.14,
    });
  }
  if (f.refund_cue && (f.collect_pin_trick || f.has_url || f.has_phone)) {
    delta += 0.12;
    reasons.push({
      source: "rule",
      direction: "scam",
      text: "Galti se paise bhejne ya pending refund ke naam pe return/QR/link bheja hai.",
      impact: 0.12,
    });
  }

  const hasActiveRisk = Boolean(
    f.has_url || f.short_url || f.has_phone || f.apk_mention ||
    f.collect_pin_trick || f.asks_secret || f.electricity_threat ||
    f.kyc_threat_cue || f.lottery_cue || f.job_fee_cue ||
    f.loan_fee_cue || f.threat_impersonation_cue
  );
  if (f.secret_negated && !hasActiveRisk) {
    delta -= 0.25;
    reasons.push({
      source: "rule",
      direction: "safe",
      text: "Message khud OTP/PIN kisi ke saath share NA karne ki chetavni de raha hai (aur koi risky link/number nahi hai).",
      impact: -0.25,
    });
  } else if (signals.has_official_toll_free_only && !hasActiveRisk) {
    delta -= 0.08;
    reasons.push({
      source: "rule",
      direction: "safe",
      text: "Sirf official toll-free/helpline number (1800/1930) maujood hai, koi personal mobile number nahi.",
      impact: -0.08,
    });
  }

  delta = Math.max(-0.35, Math.min(0.55, delta));
  return { delta: round(delta, 4), reasons };
}

function inferScamTypeByRules(cleaned, signals) {
  const f = signals.flags;
  if (f.electricity_threat) return "electricity";
  if (f.collect_pin_trick) return signals.matched_categories.refund ? "refund" : "otp";
  if (f.kyc_threat_cue && signals.matched_categories.kyc) return "kyc";
  if (f.job_fee_cue) return "job";
  if (f.loan_fee_cue) return "loan";
  if (f.lottery_cue) return "lottery";
  if (f.refund_cue) return "refund";
  if (f.asks_secret) return "otp";
  if (f.threat_impersonation_cue || f.apk_mention) return "other";

  const low = cleaned.cleaned.toLowerCase();
  let best = null;
  let bestScore = 0;
  for (const [type, terms] of Object.entries(SCAM_TYPE_PATTERNS)) {
    const score = terms.reduce((acc, t) => acc + (low.includes(t) ? 1 : 0), 0);
    if (score > bestScore) {
      bestScore = score;
      best = type;
    }
  }
  return best;
}

function formatFeatureName(rawName) {
  if (rawName.startsWith("sig:")) {
    const key = rawName.slice(4);
    return FEATURE_LABELS[key] || key;
  }
  if (rawName.startsWith("word:")) {
    return `Word "${rawName.slice(5)}"`;
  }
  if (rawName.startsWith("char:")) {
    return `Pattern "${rawName.slice(5).trim()}"`;
  }
  return rawName;
}

function extractHighlights(cleaned, signals) {
  const out = [];
  const seen = new Set();
  const origLower = cleaned.original.toLowerCase();

  const add = (item) => {
    const s = String(item || "").trim();
    const key = s.toLowerCase();
    if (!key || key.length < 2 || seen.has(key)) return;
    if (origLower.includes(key)) {
      seen.add(key);
      out.push(s);
    }
  };

  cleaned.urls.forEach(add);
  cleaned.phones.forEach(add);
  cleaned.amounts.forEach(add);
  ["0tp", "o t p", "k.y.c", "p.i.n", "u.p.i", "p1n", "p a n"].forEach((p) => {
    if (origLower.includes(p)) add(p);
  });

  const sortedKws = [...signals.matched_keywords].sort((a, b) => b.length - a.length);
  for (const kw of sortedKws) {
    if (kw === "fee" || kw === "charge" || kw === "deposit") continue;
    if (/^[a-z]{1,3}$/.test(kw)) {
      const re = new RegExp(`\\b${kw}\\b`, "i");
      if (re.test(origLower)) add(kw);
    } else {
      add(kw);
    }
  }
  return out.slice(0, 12);
}

function tfidfVectorFromCounts(counts, vocabMap) {
  const weighted = [];
  let normSq = 0;
  for (const [tok, tf] of counts.entries()) {
    const entry = Object.prototype.hasOwnProperty.call(vocabMap, tok) ? vocabMap[tok] : null;
    if (!entry) continue;
    const [idf, weight] = entry;
    const val = (1 + Math.log(tf)) * idf;
    weighted.push([tok, val, weight]);
    normSq += val * val;
  }
  const norm = Math.sqrt(normSq);
  if (norm === 0) return [];
  return weighted.map(([tok, val, weight]) => [tok, val / norm, weight]);
}

function countWordNgrams(cleanedText) {
  const tokens = tokenizeWords(cleanedText);
  const counts = new Map();
  for (let i = 0; i < tokens.length; i++) {
    const uni = tokens[i];
    counts.set(uni, (counts.get(uni) || 0) + 1);
    if (i + 1 < tokens.length) {
      const bi = `${uni} ${tokens[i + 1]}`;
      counts.set(bi, (counts.get(bi) || 0) + 1);
    }
  }
  return counts;
}

function countCharNgrams(cleanedText) {
  const grams = extractCharWbNgrams(cleanedText, 3, 5);
  const counts = new Map();
  for (const g of grams) counts.set(g, (counts.get(g) || 0) + 1);
  return counts;
}

function sigmoid(z) {
  if (z >= 0) {
    const e = Math.exp(-z);
    return 1 / (1 + e);
  }
  const e = Math.exp(z);
  return e / (1 + e);
}

function softmax(logits) {
  const m = Math.max(...logits);
  const exps = logits.map((x) => Math.exp(x - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export class BrowserScamPredictor {
  constructor(modelData) {
    this.model = modelData;
    this.suspiciousThreshold = Number(modelData.thresholds.suspicious_threshold);
    this.scamThreshold = Number(modelData.thresholds.scam_threshold);

    // Build fast O(1) lookup maps for Stage-2 multi-class sparse entries.
    this.typeWordMap = new Map();
    for (const [tok, idf, weights] of modelData.scam_type.word) {
      this.typeWordMap.set(tok, [idf, weights]);
    }
    this.typeCharMap = new Map();
    for (const [tok, idf, weights] of modelData.scam_type.char) {
      this.typeCharMap.set(tok, [idf, weights]);
    }
  }

  _predictScamType(wordCounts, charCounts, sigVec) {
    const st = this.model.scam_type;
    const nClasses = st.classes.length;
    const logits = st.intercepts.slice();

    const addTfidf = (counts, map) => {
      const items = [];
      let normSq = 0;
      for (const [tok, tf] of counts.entries()) {
        const entry = map.get(tok);
        if (!entry) continue;
        const [idf, weights] = entry;
        const val = (1 + Math.log(tf)) * idf;
        items.push([val, weights]);
        normSq += val * val;
      }
      const norm = Math.sqrt(normSq);
      if (norm === 0) return;
      for (const [val, weights] of items) {
        const scaled = val / norm;
        for (let c = 0; c < nClasses; c++) {
          logits[c] += scaled * weights[c];
        }
      }
    };

    addTfidf(wordCounts, this.typeWordMap);
    addTfidf(charCounts, this.typeCharMap);

    for (let c = 0; c < nClasses; c++) {
      const wRow = st.sig_weights[c];
      for (let i = 0; i < sigVec.length; i++) {
        logits[c] += sigVec[i] * wRow[i];
      }
    }

    const probs = softmax(logits);
    let bestIdx = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }
    return [st.classes[bestIdx], probs[bestIdx]];
  }

  predict(text) {
    if (text == null || typeof text !== "string" || !text.trim()) {
      throw new Error("Message cannot be empty. Paste an SMS or WhatsApp text to check.");
    }
    if (text.length > MAX_TEXT_LENGTH) {
      throw new Error(`Message is too long (${text.length} characters). Maximum allowed is ${MAX_TEXT_LENGTH} characters.`);
    }

    const cleaned = cleanText(text);
    const signals = extractSignals(cleaned);
    const wordCounts = countWordNgrams(cleaned.cleaned);
    const charCounts = countCharNgrams(cleaned.cleaned);

    const wVec = tfidfVectorFromCounts(wordCounts, this.model.binary.word);
    const cVec = tfidfVectorFromCounts(charCounts, this.model.binary.char);

    let z = this.model.binary.intercept;
    const contributions = [];

    for (const [tok, val, w] of wVec) {
      const c = val * w;
      z += c;
      if (Math.abs(c) > 1e-6) contributions.push([`word:${tok}`, c]);
    }
    for (const [tok, val, w] of cVec) {
      const c = val * w;
      z += c;
      if (Math.abs(c) > 1e-6) contributions.push([`char:${tok}`, c]);
    }
    const sigWeights = this.model.binary.sig_weights;
    for (let i = 0; i < signals.vector.length; i++) {
      const c = signals.vector[i] * sigWeights[i];
      z += c;
      if (Math.abs(c) > 1e-6) contributions.push([`sig:${FEATURE_NAMES[i]}`, c]);
    }

    const mlProb = sigmoid(z);
    const ruleAdj = applyRulesLayer(cleaned, signals);
    const finalScore = Math.max(0.0, Math.min(0.99, mlProb + ruleAdj.delta));

    let zone = "safe";
    let label = "Safe";
    if (finalScore >= this.scamThreshold) {
      zone = "scam";
      label = "Scam";
    } else if (finalScore >= this.suspiciousThreshold) {
      zone = "suspicious";
      label = "Suspicious";
    }

    let scamType = "none";
    let scamTypeConf = 0.0;
    if (zone !== "safe") {
      const [mlType, mlConf] = this._predictScamType(wordCounts, charCounts, signals.vector);
      const ruleType = inferScamTypeByRules(cleaned, signals);
      if (ruleType !== null && (mlType === "other" || mlConf < 0.48)) {
        scamType = ruleType;
        scamTypeConf = round(Math.max(mlConf, 0.55), 4);
      } else {
        scamType = mlType;
        scamTypeConf = round(mlConf, 4);
      }
    }

    const topScamMl = topKContributors(contributions, 5, true);
    const topSafeMl = topKContributors(contributions, 3, false);

    const reasons = ruleAdj.reasons.map((r) => ({ ...r, impact: round(r.impact, 4) }));
    const chosen = zone === "safe" ? topSafeMl : topScamMl;
    for (const [fname, impact] of chosen) {
      reasons.push({
        source: "model",
        direction: zone === "safe" ? "safe" : "scam",
        text: `${formatFeatureName(fname)} pushed score toward ${zone === "safe" ? "Safe" : "Scam"}`,
        impact: round(impact, 4),
      });
    }
    if (reasons.length === 0) {
      reasons.push({
        source: "model",
        direction: zone === "safe" ? "safe" : "scam",
        text: "Short or low-signal text — not enough strong risk indicators found.",
        impact: 0.0,
      });
    }

    const advice =
      zone === "scam"
        ? SAFETY_ADVICE_SCAM
        : zone === "suspicious"
          ? SAFETY_ADVICE_SUSPICIOUS
          : SAFETY_ADVICE_SAFE;

    return {
      label,
      zone,
      score: round(finalScore, 4),
      ml_score: round(mlProb, 4),
      rule_delta: round(ruleAdj.delta, 4),
      scam_type: scamType,
      scam_type_confidence: scamTypeConf,
      reasons: reasons.slice(0, 8),
      signals: signals.flags,
      highlights: zone !== "safe" ? extractHighlights(cleaned, signals) : [],
      advice,
      disclaimer: DISCLAIMER,
      thresholds: {
        suspicious: this.suspiciousThreshold,
        scam: this.scamThreshold,
      },
    };
  }
}
