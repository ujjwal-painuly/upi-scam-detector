"""FastAPI backend for UPI Scam Message Detector.

Security & Privacy guarantees:
- Loads ML model bundle once at startup via lifespan hook.
- Never logs user message text to stdout or log files.
- Never fetches or resolves URLs contained inside submitted messages.
- Rejects empty and overly long (>2,000 char) inputs with clean HTTP 422/400 errors.
- Sliding-window per-IP rate limiting (returns HTTP 429).
- Feedback requires explicit `consent=true`, masks PII before saving, and NEVER auto-trains.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.clean import PHONE_RE, URL_RE
from src.predictor import DEFAULT_BUNDLE_PATH, MAX_TEXT_LENGTH, InputValidationError, ScamPredictor

# Privacy-safe logging: log metadata/status only, never raw message payloads.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("upi_scam_api")

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
FEEDBACK_DIR = ROOT / "feedback"
RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
STORE_FEEDBACK = os.getenv("STORE_FEEDBACK", "false").lower() == "true"

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
OTP_DIGITS_RE = re.compile(r"\b\d{4,12}\b")


class PredictRequest(BaseModel):
    text: str = Field(..., description="Message text (Hinglish, Hindi, or English).")


class FeedbackRequest(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)
    predicted_label: str = Field(..., max_length=32)
    user_thinks: str = Field(..., pattern="^(scam|safe|unsure)$")
    consent: bool = Field(..., description="Explicit user opt-in to share masked text for review.")


class _RateLimiter:
    """Simple bounded in-memory sliding-window rate limiter per client IP."""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        bucket = self._hits[key]
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])))
            return False, retry_after
        bucket.append(now)
        return True, 0


def mask_pii(text: str) -> str:
    """Mask URLs, emails, personal phone numbers, and 4-12 digit numbers (OTPs/acct refs)."""
    masked = URL_RE.sub("<URL>", text)
    masked = EMAIL_RE.sub("<EMAIL>", masked)
    masked = PHONE_RE.sub("<PHONE>", masked)
    masked = OTP_DIGITS_RE.sub("<NUM>", masked)
    return masked.strip()


def _load_predictor() -> ScamPredictor | None:
    bundle_path = Path(os.getenv("MODEL_BUNDLE_PATH", str(DEFAULT_BUNDLE_PATH)))
    if not bundle_path.exists():
        logger.warning("Model bundle not found at %s; API will return 503 until trained.", bundle_path)
        return None
    predictor = ScamPredictor.from_file(bundle_path)
    logger.info(
        "Loaded model bundle v%s (suspicious=%.3f, scam=%.3f)",
        predictor.version,
        predictor.suspicious_threshold,
        predictor.scam_threshold,
    )
    return predictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = _load_predictor()
    yield
    app.state.predictor = None


app = FastAPI(
    title="UPI Scam Message Detector API",
    description="Explainable Hinglish, Hindi & English scam message detector (ML + Rules).",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "CORS_ORIGINS",
        "https://ujjwal-painuly.github.io,http://localhost:8000,http://127.0.0.1:8000,http://localhost:5500,http://127.0.0.1:5500",
    ).split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

limiter = _RateLimiter(max_requests=RATE_LIMIT_PER_MIN, window_seconds=60)


@app.middleware("http")
async def security_headers_and_rate_limit(request: Request, call_next):
    # Rate-limit mutating endpoints only so health/static assets remain responsive.
    if request.method == "POST" and request.url.path in ("/predict", "/feedback"):
        client_ip = request.client.host if request.client else "unknown"
        allowed, retry_after = limiter.allow(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please wait before sending more requests."},
                headers={"Retry-After": str(retry_after)},
            )

    response: Response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    predictor: ScamPredictor | None = getattr(request.app.state, "predictor", None)
    return {
        "status": "ok",
        "model_loaded": predictor is not None,
        "version": predictor.version if predictor else None,
        "max_text_length": MAX_TEXT_LENGTH,
        "thresholds": (
            {"suspicious": predictor.suspicious_threshold, "scam": predictor.scam_threshold}
            if predictor
            else None
        ),
    }


@app.post("/predict")
def predict(payload: PredictRequest, request: Request) -> dict[str, Any]:
    predictor: ScamPredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded on this server. Run training (`python -m src.train`) first.",
        )
    try:
        result = predictor.predict(payload.text)
    except InputValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Log ONLY non-PII operational metadata (never raw text!).
    logger.info(
        "predict zone=%s score=%.4f type=%s length=%d",
        result["zone"],
        result["score"],
        result["scam_type"],
        len(payload.text),
    )
    return result


@app.post("/feedback")
def submit_feedback(payload: FeedbackRequest) -> dict[str, Any]:
    """Accept opt-in masked feedback for manual human review (never auto-trains!)."""
    if not payload.consent:
        raise HTTPException(
            status_code=400,
            detail="Consent is required before submitting masked feedback.",
        )
    masked_text = mask_pii(payload.text)
    record = {
        "ts": int(time.time()),
        "masked_text": masked_text,
        "predicted_label": payload.predicted_label,
        "user_thinks": payload.user_thinks,
    }
    saved = False
    if STORE_FEEDBACK:
        FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        with (FEEDBACK_DIR / "masked_feedback.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        saved = True

    logger.info("feedback received user_thinks=%s stored=%s", payload.user_thinks, saved)
    return {
        "status": "received",
        "stored": saved,
        "masked_preview": masked_text,
        "note": "Feedback is masked for privacy and reviewed manually — never used for blind auto-training.",
    }


# Serve static frontend if present (useful for Docker / Render single-service deploy).
if WEB_DIR.exists():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
