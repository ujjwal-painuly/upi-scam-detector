"""End-to-end leakage & pipeline integrity tests (works even without raw external downloads)."""

from pathlib import Path

from src.prepare_data import prepare_dataset
from src.predictor import ScamPredictor
from src.train import train_all


def test_group_split_zero_leakage_and_pipeline_roundtrip(tmp_path: Path):
    proc_dir = tmp_path / "processed"
    models_dir = tmp_path / "models"
    metrics_dir = tmp_path / "metrics"

    df, stats = prepare_dataset(include_raw=False, output_dir=proc_dir, random_state=42)
    assert stats["leakage_check_passed"] is True
    assert set(df["split"].unique()) == {"train", "val", "test"}

    # Double-check template_id disjointness independently.
    groups = {sp: set(df.loc[df["split"] == sp, "template_id"]) for sp in ("train", "val", "test")}
    assert groups["train"].isdisjoint(groups["val"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["val"].isdisjoint(groups["test"])

    summary = train_all(
        data_csv=proc_dir / "dataset.csv",
        models_dir=models_dir,
        metrics_dir=metrics_dir,
    )
    assert (models_dir / "scam_detector_bundle.joblib").exists()
    assert (metrics_dir / "metrics.json").exists()
    assert summary["model_comparison_test"]["dummy_always_safe"]["recall"] == 0.0

    predictor = ScamPredictor.from_file(models_dir / "scam_detector_bundle.joblib")
    scam_res = predictor.predict(
        "Dear customer aapka SBI KYC expire ho gaya hai! Turant update karein: http://bit.ly/demo-kyc"
    )
    assert scam_res["zone"] in ("scam", "suspicious")
    assert scam_res["score"] > 0.5
    assert len(scam_res["reasons"]) >= 1

    safe_res = predictor.predict(
        "Aapka OTP 518293 hai. OTP kisi ko mat batana. Bank kabhi bhi OTP nahi maangta."
    )
    assert safe_res["zone"] == "safe"
