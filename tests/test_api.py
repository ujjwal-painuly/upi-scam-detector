"""API contract & edge-case tests covering every test case in the project roadmap."""

import logging
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.main import app, limiter, mask_pii
from src.prepare_data import prepare_dataset
from src.predictor import ScamPredictor
from src.train import train_all


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Ensure a real trained bundle exists (use existing models/ if CI already trained on full data).
    default_bundle = Path("models/scam_detector_bundle.joblib")
    if default_bundle.exists():
        fixture_predictor = ScamPredictor.from_file(default_bundle)
    else:
        tmp = tmp_path_factory.mktemp("api_model")
        prepare_dataset(include_raw=False, output_dir=tmp / "proc", random_state=42)
        train_all(data_csv=tmp / "proc" / "dataset.csv", models_dir=tmp / "models", metrics_dir=tmp / "metrics")
        fixture_predictor = ScamPredictor.from_file(tmp / "models" / "scam_detector_bundle.joblib")

    # Reset limiter buckets before tests.
    limiter._hits.clear()
    with TestClient(app) as tc:
        tc.app.state.predictor = fixture_predictor
        yield tc


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_empty_input_rejected(client):
    resp = client.post("/predict", json={"text": "   "})
    assert resp.status_code == 422


def test_10000_chars_rejected(client):
    resp = client.post("/predict", json={"text": "a" * 10000})
    assert resp.status_code == 422


def test_realistic_bank_otp_alert_is_safe(client):
    resp = client.post(
        "/predict",
        json={"text": "482910 is your OTP for login to your bank app. Valid for 5 minutes. Do NOT share OTP with anyone."},
    )
    assert resp.status_code == 200
    assert resp.json()["zone"] == "safe"


def test_hinglish_otp_warning_is_safe(client):
    resp = client.post("/predict", json={"text": "OTP kisi ko na batayein, bank kabhi OTP nahi maangta."})
    assert resp.status_code == 200
    assert resp.json()["zone"] == "safe"


def test_kyc_block_with_link_flagged(client):
    resp = client.post(
        "/predict",
        json={"text": "Dear customer aapka SBI KYC expire! Aaj hi account block hoga: http://bit.ly/sbi-demo"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["zone"] == "scam"
    assert data["scam_type"] == "kyc"
    assert len(data["reasons"]) > 0
    assert "1930" in " ".join(data["advice"])


def test_emoji_only_does_not_crash(client):
    resp = client.post("/predict", json={"text": "😀🔥👍"})
    assert resp.status_code == 200
    assert resp.json()["zone"] == "safe"


def test_hindi_devanagari_scam_handled(client):
    resp = client.post(
        "/predict",
        json={"text": "आपकी लॉटरी में ₹15 लाख निकले हैं। इनाम पाने के लिए पहले ₹2000 फीस जमा करें। कॉल करें 98XXXXXX11"},
    )
    assert resp.status_code == 200
    assert resp.json()["zone"] in ("scam", "suspicious")


def test_obfuscated_0tp_caught(client):
    resp = client.post("/predict", json={"text": "0TP bhejo warna account block ho jayega!"})
    assert resp.status_code == 200
    assert resp.json()["zone"] in ("scam", "suspicious")


def test_logs_never_contain_raw_user_message(client, caplog):
    secret_phrase = "MY_UNIQUE_PRIVATE_TXN_TOKEN_998877"
    with caplog.at_level(logging.INFO):
        resp = client.post("/predict", json={"text": f"Bhai {secret_phrase} bhej de"})
    assert resp.status_code == 200
    assert secret_phrase not in caplog.text


def test_feedback_requires_consent_and_masks_pii(client):
    denied = client.post(
        "/feedback",
        json={"text": "Call 9876543210", "predicted_label": "Scam", "user_thinks": "safe", "consent": False},
    )
    assert denied.status_code == 400

    ok = client.post(
        "/feedback",
        json={
            "text": "OTP 482910 call 9876543210 http://bit.ly/test mail test@example.com",
            "predicted_label": "Scam",
            "user_thinks": "safe",
            "consent": True,
        },
    )
    assert ok.status_code == 200
    preview = ok.json()["masked_preview"]
    assert "9876543210" not in preview
    assert "482910" not in preview
    assert "bit.ly/test" not in preview
    assert "test@example.com" not in preview
    assert "<PHONE>" in preview and "<URL>" in preview and "<EMAIL>" in preview


def test_mask_pii_helper():
    out = mask_pii("UPI OTP 123456 at https://example.com phone 9876543210")
    assert out == "UPI OTP <NUM> at <URL> phone <PHONE>"
