import { BrowserScamPredictor, MAX_TEXT_LENGTH, maskPii } from "./model_engine.js";

const SAMPLES = {
  kyc: "Dear customer, aapka SBI KYC expire ho gaya hai. Aaj hi update karein warna account block ho jayega: http://bit.ly/sbi-kyc-demo",
  electricity: "Dear consumer, aapki bijli aaj raat 9:30 baje kat di jayegi kyunki pichla bill update nahi hua. Turant bijli adhikari 98XXXXXX41 se sampark karein.",
  collect: "Paisa lene ke liye UPI PIN daalo! Maine Rs 3,000 bhej diye hain, collect request accept karke apna PIN enter karo.",
  obf: "0TP bhejo turant warna account freeze ho jayega! Bank call: 97XXXXXX72",
  hindi_lottery: "बधाई हो! आपने लॉटरी में ₹25,00,000 जीते हैं। इनाम पाने के लिए पहले ₹2000 प्रोसेसिंग फीस जमा करें। कॉल करें 98XXXXXX13",
  job: "Ghar baithe roz Rs 3000 kamayein! YouTube video like karne ki part-time job. Registration fee Rs 499: http://job-demo.invalid",
  bank_alert: "HDFC Bank: Rs. 500.00 debited from A/c **1234 via UPI to SWIGGY. Ref No 436120987654. Not you? Call 1800-202-6161.",
  otp_warning: "Aapka OTP 518293 hai. Ye OTP kisi ko mat batana. Bank kabhi bhi phone ya SMS pe OTP nahi maangta.",
  chat: "Bhai 500 bhej de chai aur dinner ka split banta hai, main kal lauta dunga.",
};

const TYPE_LABELS = {
  kyc: "KYC Phishing",
  lottery: "Lottery / Prize",
  job: "Job Fee Scam",
  loan: "Loan Fee Scam",
  electricity: "Electricity Cut",
  refund: "Refund / QR Trap",
  otp: "OTP / PIN Theft",
  other: "Other Fraud",
  none: "",
};

const MODEL_NAMES = {
  dummy_always_safe: "Dummy (Always Safe)",
  word_tfidf_nb: "Word TF-IDF + Naive Bayes",
  word_tfidf_lr: "Word TF-IDF + Logistic Reg.",
  word_char_tfidf_lr: "Word+Char TF-IDF + LR",
  word_char_signals_lr: "Word+Char+Signals + LR (ML)",
  word_char_signals_lr_plus_rules: "Hybrid ML + Rules",
};

const $ = (id) => document.getElementById(id);

const els = {
  engineBadge: $("engine-badge"),
  themeToggle: $("theme-toggle"),
  input: $("message-input"),
  counter: $("char-counter"),
  checkBtn: $("check-btn"),
  clearBtn: $("clear-btn"),
  errorBanner: $("error-banner"),
  resultSection: $("result-section"),
  verdictBadge: $("verdict-badge"),
  typeBadge: $("type-badge"),
  scoreValue: $("score-value"),
  meterFill: $("meter-fill"),
  tickSusp: $("tick-suspicious"),
  tickScam: $("tick-scam"),
  legendSusp: $("legend-suspicious"),
  legendScam: $("legend-scam"),
  statMl: $("stat-ml"),
  statRule: $("stat-rule"),
  statFinal: $("stat-final"),
  highlightBox: $("highlight-box"),
  reasonsList: $("reasons-list"),
  adviceList: $("advice-list"),
  disclaimerText: $("disclaimer-text"),
  feedbackToggle: $("feedback-toggle"),
  feedbackPanel: $("feedback-panel"),
  maskedPreview: $("masked-preview"),
  userThinks: $("user-thinks"),
  feedbackConsent: $("feedback-consent"),
  feedbackSubmit: $("feedback-submit"),
  feedbackStatus: $("feedback-status"),
  metricsGrid: $("metrics-grid"),
  tableWrap: $("comparison-table-wrap"),
  tbody: $("comparison-tbody"),
};

let predictor = null;
let apiMode = false;
let lastResult = null;
let lastText = "";

function setEngineStatus(text, state) {
  els.engineBadge.textContent = "";
  const dot = document.createElement("span");
  dot.className = "dot";
  els.engineBadge.appendChild(dot);
  els.engineBadge.appendChild(document.createTextNode(text));
  els.engineBadge.className = `engine-badge ${state}`;
}

function escapeRegExp(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderHighlightedText(originalText, highlights) {
  els.highlightBox.textContent = "";
  if (!highlights || highlights.length === 0) {
    els.highlightBox.textContent = originalText;
    return;
  }

  const ordered = [...highlights].sort((a, b) => b.length - a.length);
  const pattern = ordered.map(escapeRegExp).join("|");
  const re = new RegExp(`(${pattern})`, "gi");
  const parts = originalText.split(re);
  const lowerSet = new Set(ordered.map((h) => h.toLowerCase()));

  for (const part of parts) {
    if (!part) continue;
    if (lowerSet.has(part.toLowerCase())) {
      const mark = document.createElement("mark");
      mark.className = "hl-mark";
      mark.textContent = part;
      els.highlightBox.appendChild(mark);
    } else {
      els.highlightBox.appendChild(document.createTextNode(part));
    }
  }
}

function renderVerdictBadge(zone) {
  els.verdictBadge.textContent = "";
  els.verdictBadge.className = `verdict-badge ${zone}`;
  const icon = zone === "scam" ? "🚨 " : zone === "suspicious" ? "⚠️ " : "✅ ";
  const caption =
    zone === "scam"
      ? "SCAM — High fraud risk"
      : zone === "suspicious"
        ? "SUSPICIOUS — Shak hai, dhyan se"
        : "SAFE — No strong scam signals";
  els.verdictBadge.textContent = icon + caption;
}

function renderResult(res, rawText) {
  lastResult = res;
  lastText = rawText;

  renderVerdictBadge(res.zone);

  if (res.zone !== "safe" && res.scam_type && res.scam_type !== "none") {
    const label = TYPE_LABELS[res.scam_type] || res.scam_type;
    const pct = Math.round((res.scam_type_confidence || 0) * 100);
    els.typeBadge.textContent = `Type: ${label}${pct ? ` (${pct}%)` : ""}`;
    els.typeBadge.hidden = false;
  } else {
    els.typeBadge.hidden = true;
  }

  els.scoreValue.textContent = res.score.toFixed(2);
  els.meterFill.style.width = `${Math.round(res.score * 100)}%`;
  els.meterFill.style.background =
    res.zone === "scam"
      ? "linear-gradient(90deg, #f97316, #ef4444)"
      : res.zone === "suspicious"
        ? "linear-gradient(90deg, #eab308, #f59e0b)"
        : "linear-gradient(90deg, #34d399, #10b981)";

  const suspT = res.thresholds?.suspicious ?? 0.35;
  const scamT = res.thresholds?.scam ?? 0.5;
  els.tickSusp.style.left = `${Math.min(98, suspT * 100)}%`;
  els.tickScam.style.left = `${Math.min(98, scamT * 100)}%`;
  els.legendSusp.textContent = `Shak (${suspT.toFixed(2)})`;
  els.legendScam.textContent = `Scam (${scamT.toFixed(2)})`;

  els.statMl.textContent = res.ml_score.toFixed(2);
  const deltaSign = res.rule_delta >= 0 ? "+" : "";
  els.statRule.textContent = `${deltaSign}${res.rule_delta.toFixed(2)}`;
  els.statFinal.textContent = res.score.toFixed(2);

  renderHighlightedText(rawText, res.highlights);

  els.reasonsList.textContent = "";
  for (const r of res.reasons || []) {
    const li = document.createElement("li");
    li.className = "reason-item";

    const left = document.createElement("div");
    left.className = "reason-left";

    const tag = document.createElement("span");
    tag.className = `tag ${r.source === "rule" ? "tag-rule" : "tag-model"}`;
    tag.textContent = r.source === "rule" ? "Rule" : "Model";

    const txt = document.createElement("span");
    txt.textContent = r.text;

    left.appendChild(tag);
    left.appendChild(txt);

    const imp = document.createElement("span");
    imp.className = `impact ${r.direction === "safe" ? "safe" : "scam"}`;
    const sign = r.impact >= 0 ? "+" : "";
    imp.textContent = `${sign}${Number(r.impact).toFixed(2)}`;

    li.appendChild(left);
    li.appendChild(imp);
    els.reasonsList.appendChild(li);
  }

  els.adviceList.textContent = "";
  for (const line of res.advice || []) {
    const li = document.createElement("li");
    li.textContent = line;
    els.adviceList.appendChild(li);
  }

  els.disclaimerText.textContent = res.disclaimer || "";
  els.maskedPreview.textContent = maskPii(rawText);
  els.feedbackPanel.hidden = true;
  els.feedbackStatus.textContent = "";
  els.feedbackConsent.checked = false;
  els.resultSection.hidden = false;
  els.resultSection.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function renderMetrics(summary) {
  if (!summary || !summary.model_comparison_test) return;
  const hybrid = summary.model_comparison_test.word_char_signals_lr_plus_rules;
  const pureMl = summary.model_comparison_test.word_char_signals_lr;
  const stage2 = summary.scam_type_stage2_test || {};
  const adv = summary.adversarial_summary || {};
  const splits = summary.splits || {};

  const tiles = [
    ["Test F1 (Hybrid)", hybrid ? hybrid.f1.toFixed(3) : "—"],
    ["Test Recall (ML+Rules)", hybrid ? hybrid.recall.toFixed(3) : "—"],
    ["PR-AUC (Pure ML)", pureMl ? pureMl.pr_auc.toFixed(3) : "—"],
    ["Stage-2 Macro F1", stage2.macro_f1_all_scam != null ? stage2.macro_f1_all_scam.toFixed(3) : "—"],
    ["Test Messages", splits.test ?? "—"],
    ["Train Messages", splits.train ?? "—"],
    ["Adversarial Passed", adv.available ? `${adv.hybrid_passed}/${adv.total_cases}` : "—"],
    ["False Neg. (Test)", hybrid ? hybrid.fn : "—"],
  ];

  els.metricsGrid.textContent = "";
  for (const [label, val] of tiles) {
    const div = document.createElement("div");
    div.className = "metric-tile";
    const s = document.createElement("span");
    s.textContent = label;
    const st = document.createElement("strong");
    st.textContent = String(val);
    div.appendChild(s);
    div.appendChild(st);
    els.metricsGrid.appendChild(div);
  }

  els.tbody.textContent = "";
  for (const [key, label] of Object.entries(MODEL_NAMES)) {
    const m = summary.model_comparison_test[key];
    if (!m) continue;
    const tr = document.createElement("tr");
    if (key === "word_char_signals_lr_plus_rules") tr.className = "highlight-row";
    const cells = [
      label,
      m.precision.toFixed(3),
      m.recall.toFixed(3),
      m.f1.toFixed(3),
      m.pr_auc.toFixed(3),
      `${m.fp} / ${m.fn}`,
    ];
    for (const c of cells) {
      const td = document.createElement("td");
      td.textContent = c;
      tr.appendChild(td);
    }
    els.tbody.appendChild(tr);
  }
  els.tableWrap.hidden = false;
}

function showError(msg) {
  els.errorBanner.textContent = msg;
  els.errorBanner.hidden = false;
}

function hideError() {
  els.errorBanner.hidden = true;
}

async function handleCheck() {
  hideError();
  const raw = els.input.value;
  if (!raw.trim()) {
    showError("Koi message paste karein — khaali input check nahi ho sakta.");
    els.resultSection.hidden = true;
    return;
  }
  if (raw.length > MAX_TEXT_LENGTH) {
    showError(`Message bahut lamba hai (${raw.length} characters). Limit ${MAX_TEXT_LENGTH} characters hai.`);
    return;
  }

  els.checkBtn.disabled = true;
  try {
    if (apiMode) {
      const resp = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: raw }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "API error");
      renderResult(data, raw);
    } else if (predictor) {
      renderResult(predictor.predict(raw), raw);
    } else {
      throw new Error("Model abhi load nahi hua hai. Please refresh the page.");
    }
  } catch (err) {
    showError(err.message || "Prediction failed.");
  } finally {
    els.checkBtn.disabled = false;
  }
}

async function handleFeedbackSubmit() {
  if (!els.feedbackConsent.checked) {
    els.feedbackStatus.style.color = "var(--scam)";
    els.feedbackStatus.textContent = "Pehle consent checkbox tick karein.";
    return;
  }
  const masked = maskPii(lastText);
  if (apiMode) {
    try {
      const resp = await fetch("/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: lastText,
          predicted_label: lastResult?.label || "unknown",
          user_thinks: els.userThinks.value,
          consent: true,
        }),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || "Feedback failed");
      els.feedbackStatus.style.color = "var(--safe)";
      els.feedbackStatus.textContent = "Shukriya! Masked feedback recorded for manual review.";
    } catch (err) {
      els.feedbackStatus.style.color = "var(--scam)";
      els.feedbackStatus.textContent = err.message || "Could not submit feedback.";
    }
  } else {
    els.feedbackStatus.style.color = "var(--safe)";
    els.feedbackStatus.textContent = `Static demo mode: masked note prepared locally (${masked.slice(0, 40)}…). Zero data left your browser!`;
  }
}

function updateCounter() {
  const len = els.input.value.length;
  els.counter.textContent = `${len} / ${MAX_TEXT_LENGTH}`;
  els.counter.classList.toggle("over", len > MAX_TEXT_LENGTH);
}

async function init() {
  // Restore saved theme preference safely.
  const savedTheme = localStorage.getItem("upi_theme");
  if (savedTheme === "light" || savedTheme === "dark") {
    document.documentElement.setAttribute("data-theme", savedTheme);
  }

  els.themeToggle.addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("upi_theme", next);
  });

  els.input.addEventListener("input", updateCounter);
  els.input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") handleCheck();
  });

  els.checkBtn.addEventListener("click", handleCheck);
  els.clearBtn.addEventListener("click", () => {
    els.input.value = "";
    updateCounter();
    hideError();
    els.resultSection.hidden = true;
    els.input.focus();
  });

  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-sample");
      els.input.value = SAMPLES[key] || "";
      updateCounter();
      handleCheck();
    });
  });

  els.feedbackToggle.addEventListener("click", () => {
    els.feedbackPanel.hidden = !els.feedbackPanel.hidden;
  });
  els.feedbackSubmit.addEventListener("click", handleFeedbackSubmit);

  // Load exact exported browser model JSON first (works everywhere including GitHub Pages!).
  try {
    const modelResp = await fetch("./model.json", { cache: "no-store" });
    if (!modelResp.ok) throw new Error(`HTTP ${modelResp.status}`);
    const modelData = await modelResp.json();
    predictor = new BrowserScamPredictor(modelData);
    renderMetrics(modelData.metrics_summary);
    setEngineStatus("Ready · Private Browser ML", "ready");
  } catch (err) {
    // Only fallback to FastAPI if served behind FastAPI backend without model.json.
    try {
      const healthResp = await fetch("/health");
      if (healthResp.ok) {
        const health = await healthResp.json();
        if (health.model_loaded) {
          apiMode = true;
          setEngineStatus("Ready · FastAPI Backend", "ready");
          return;
        }
      }
    } catch {
      // Ignore network error.
    }
    setEngineStatus("Model unavailable", "error");
    showError("Model file (`model.json`) load nahi hui. Local FastAPI chala kar dekhein.");
  }

  // If hosted directly by FastAPI (same origin), prefer live API health check info only when user asks —
  // default to private in-browser inference so zero message text leaves the device!
  updateCounter();
}

init();
