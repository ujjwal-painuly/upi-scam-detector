"""Combine raw public datasets + curated Indian UPI messages into leakage-free splits.

Key integrity rules enforced here:
1. Exact normalized deduplication across ALL sources (UCI and HF Hinglish overlap heavily!).
2. `template_id` group preservation: variants of the same template ALWAYS stay in the
   exact same split (zero data leakage between train/validation/test).
3. Stratified ~70 / 15 / 15 split preserving label balance AND source visibility.
4. Honest provenance columns preserved: `id, text, cleaned_text, label, scam_type,
   language, source, is_synthetic, template_id, split`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .clean import clean_text, normalize_for_dedup

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
CURATED_CSV = ROOT / "data" / "curated" / "indian_upi_messages.csv"
PROCESSED_DIR = ROOT / "data" / "processed"

HINGLISH_HINTS = {
    "aapka", "aapke", "aapko", "bhai", "bhej", "bhejo", "bhejein", "paise", "paisa",
    "khata", "khate", "turant", "abhi", "jaldi", "bijli", "inaam", "galti", "wapas",
    "kisi", "mat", "nahi", "karein", "karo", "mera", "tera", "aaj", "raat", "band",
    "kat", "kamai", "kamayein", "ghar", "baithe", "batao", "batana", "daalo", "daalein",
    "kripya", "yaar", "chahiye", "hai", "hain", "ho", "gaya", "gayi", "mein", "pe",
    "wala", "wali", "lekin", "warna", "kyunki", "kyonki", "sampark", "shukriya", "badhai",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


def _detect_language(text: str) -> str:
    if DEVANAGARI_RE.search(text):
        return "hindi"
    tokens = re.findall(r"[a-z]+", text.lower())
    hits = sum(1 for tok in tokens if tok in HINGLISH_HINTS)
    if hits >= 2:
        return "hinglish"
    return "english"


def _infer_public_scam_type(text: str, label: int) -> str:
    """Assign weak rule-based scam_type for English public spam rows (marked cleanly)."""
    if label == 0:
        return "none"
    low = text.lower()
    if any(w in low for w in ("kyc", "pan card", "aadhaar", "account block", "account suspended", "verify your account")):
        return "kyc"
    if any(w in low for w in ("won", "winner", "prize", "lottery", "claim", "congratulations", "draw", "award", "reward", "jackpot", "urgent! you have won")):
        return "lottery"
    if any(w in low for w in ("loan", "credit limit", "mudra", "processing fee", "pre-approved", "pre approved")):
        return "loan"
    if any(w in low for w in ("work from home", "part time", "part-time", "earn ", "daily income", "hiring", "salary", "job")):
        return "job"
    if any(w in low for w in ("electricity", "power cut", "power supply", "bijli", "disconnection", "meter bill")):
        return "electricity"
    if any(w in low for w in ("refund", "cashback", "accidentally", "galti se", "wrongly credited", "tax refund")):
        return "refund"
    if any(w in low for w in ("otp", "pin", "cvv", "mpin", "password", "verification code")):
        return "otp"
    return "other"


def _hash_template_id(prefix: str, normalized_text: str) -> str:
    # Group near-identical public SMS rows by first 45 normalized chars so
    # repeated broadcast spam with minor trailing IDs doesn't leak across splits.
    key = normalized_text[:45].strip()
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:10]
    return f"{prefix}_{digest}"


def load_uci_rows(path: Path = RAW_DIR / "SMSSpamCollection") -> list[dict[str, Any]]:
    if not path.exists():
        print(f"[prepare] UCI file not found at {path}; skipping.")
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for idx, line in enumerate(fh, start=1):
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2:
                continue
            raw_label, text = parts[0].strip().lower(), parts[1].strip()
            if not text or raw_label not in ("ham", "spam"):
                continue
            label = 1 if raw_label == "spam" else 0
            norm = normalize_for_dedup(text)
            rows.append(
                {
                    "id": f"uci_{idx:05d}",
                    "text": text,
                    "label": label,
                    "scam_type": _infer_public_scam_type(text, label),
                    "language": _detect_language(text),
                    "source": "uci_sms_spam",
                    "is_synthetic": False,
                    "template_id": _hash_template_id("uci", norm),
                }
            )
    print(f"[prepare] Loaded {len(rows)} rows from UCI SMS Spam Collection.")
    return rows


def load_hf_rows(path: Path = RAW_DIR / "hinglish_scam_hf.json") -> list[dict[str, Any]]:
    if not path.exists():
        print(f"[prepare] HF Hinglish file not found at {path}; skipping.")
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(data, start=1):
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        label = 1 if int(item.get("label", 0)) == 1 else 0
        norm = normalize_for_dedup(text)
        rows.append(
            {
                "id": f"hf_{idx:05d}",
                "text": text,
                "label": label,
                "scam_type": _infer_public_scam_type(text, label),
                "language": _detect_language(text),
                "source": "bolewara_hinglish_scam_hf",
                "is_synthetic": False,
                "template_id": _hash_template_id("hf", norm),
            }
        )
    print(f"[prepare] Loaded {len(rows)} rows from HF Hinglish Scam dataset.")
    return rows


def load_curated_rows(path: Path = CURATED_CSV) -> list[dict[str, Any]]:
    df = pd.read_csv(path, dtype={"id": str, "text": str, "scam_type": str, "language": str, "source": str, "template_id": str})
    rows: list[dict[str, Any]] = []
    for rec in df.to_dict(orient="records"):
        rows.append(
            {
                "id": str(rec["id"]),
                "text": str(rec["text"]).strip(),
                "label": int(rec["label"]),
                "scam_type": str(rec["scam_type"]).strip().lower(),
                "language": str(rec["language"]).strip().lower(),
                "source": str(rec["source"]).strip(),
                "is_synthetic": str(rec["is_synthetic"]).strip().lower() in ("true", "1", "yes"),
                "template_id": str(rec["template_id"]).strip(),
            }
        )
    print(f"[prepare] Loaded {len(rows)} rows from curated Indian UPI CSV.")
    return rows


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact normalized duplicates while preferring curated -> HF -> UCI priority."""
    priority = {
        "curated_indian_upi_v1": 0,
        "bolewara_hinglish_scam_hf": 1,
        "uci_sms_spam": 2,
    }
    df = df.copy()
    df["_prio"] = df["source"].map(lambda s: priority.get(s, 9))
    df["dedup_key"] = df["text"].map(normalize_for_dedup)
    before = len(df)
    df = df[df["dedup_key"].str.len() > 0].copy()
    df = df.sort_values(by=["_prio", "id"]).drop_duplicates(subset=["dedup_key"], keep="first")
    dropped = before - len(df)
    df = df.drop(columns=["_prio"]).reset_index(drop=True)
    return df, dropped


def stratified_group_split(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Create ~70/15/15 train/val/test splits preserving `template_id` groups & labels.

    Stratification key combines `(source_is_curated, label)` so curated Hinglish/Hindi
    messages AND real public messages both maintain balanced proportions in every split.
    """
    df = df.copy()
    # Stratify on binary label + synthetic flag so every split has realistic & curated coverage.
    strat_key = df["label"].astype(str) + "_" + df["is_synthetic"].astype(int).astype(str)
    groups = df["template_id"].astype(str).values

    # Step 1: 7 folds (~14.3% each) -> 1 fold test (~15%), 1 fold val (~15%), 5 folds train (~70%).
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=random_state)
    fold_ids = np.full(len(df), -1, dtype=int)
    for fold, (_, val_idx) in enumerate(sgkf.split(df, strat_key, groups)):
        fold_ids[val_idx] = fold

    if (fold_ids < 0).any():
        raise RuntimeError("Some rows were not assigned a split fold!")

    split_map = {0: "test", 1: "val"}
    df["split"] = [split_map.get(int(f), "train") for f in fold_ids]

    # Hard assertion: ZERO template_id overlap across splits!
    train_groups = set(df.loc[df["split"] == "train", "template_id"])
    val_groups = set(df.loc[df["split"] == "val", "template_id"])
    test_groups = set(df.loc[df["split"] == "test", "template_id"])
    assert train_groups.isdisjoint(val_groups), "template_id leakage between train and val!"
    assert train_groups.isdisjoint(test_groups), "template_id leakage between train and test!"
    assert val_groups.isdisjoint(test_groups), "template_id leakage between val and test!"

    return df


def prepare_dataset(
    include_raw: bool = True,
    output_dir: Path = PROCESSED_DIR,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    rows.extend(load_curated_rows())
    if include_raw:
        rows.extend(load_hf_rows())
        rows.extend(load_uci_rows())

    df = pd.DataFrame(rows)
    raw_total = len(df)
    df, dropped_dups = deduplicate(df)
    df["cleaned_text"] = df["text"].map(lambda t: clean_text(t).cleaned)
    df = stratified_group_split(df, random_state=random_state)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_csv = output_dir / "dataset.csv"
    df_out = df[
        [
            "id",
            "text",
            "cleaned_text",
            "label",
            "scam_type",
            "language",
            "source",
            "is_synthetic",
            "template_id",
            "split",
        ]
    ]
    df_out.to_csv(out_csv, index=False, encoding="utf-8")

    # Compute transparent dataset summary stats.
    stats: dict[str, Any] = {
        "raw_rows_before_dedup": raw_total,
        "duplicates_removed": dropped_dups,
        "total_unique_rows": int(len(df_out)),
        "by_label": {str(k): int(v) for k, v in df_out["label"].value_counts().sort_index().items()},
        "by_source": {str(k): int(v) for k, v in df_out["source"].value_counts().items()},
        "by_language": {str(k): int(v) for k, v in df_out["language"].value_counts().items()},
        "by_split": {str(k): int(v) for k, v in df_out["split"].value_counts().items()},
        "by_split_and_label": {
            f"{sp}_label_{lb}": int(cnt)
            for (sp, lb), cnt in df_out.groupby(["split", "label"]).size().items()
        },
        "scam_types_curated": {
            str(k): int(v)
            for k, v in df_out.loc[
                (df_out["is_synthetic"]) & (df_out["label"] == 1), "scam_type"
            ].value_counts().items()
        },
        "scam_types_all": {
            str(k): int(v)
            for k, v in df_out.loc[df_out["label"] == 1, "scam_type"].value_counts().items()
        },
        "template_group_count": int(df_out["template_id"].nunique()),
        "leakage_check_passed": True,
    }
    stats_path = output_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[prepare] Wrote {len(df_out)} unique rows to {out_csv} (dropped {dropped_dups} duplicates).")
    print(f"[prepare] Splits: {stats['by_split']} | Labels: {stats['by_label']}")
    print(f"[prepare] Languages: {stats['by_language']}")
    return df_out, stats


def main() -> None:
    prepare_dataset(include_raw=True)


if __name__ == "__main__":
    main()
