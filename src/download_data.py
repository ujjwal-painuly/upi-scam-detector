"""Download public reference datasets reproducibly into `data/raw/`.

Sources (both CC BY 4.0):
1. UCI SMS Spam Collection (Almeida & Hidalgo, 2011):
   https://archive.ics.uci.edu/dataset/228/sms+spam+collection
2. Hinglish Scam Text Dataset (Anuj Bolewar, Hugging Face):
   https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset

Raw files are gitignored and never edited manually.
"""

from __future__ import annotations

import json
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

UCI_URLS = (
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip",
)

HF_REPO = "bolewara/hinglish-scam-text-dataset"
HF_TREE_URL = f"https://huggingface.co/api/datasets/{HF_REPO}/tree/main"
HF_RAW_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/main"
HF_ROWS_API = f"https://datasets-server.huggingface.co/rows?dataset={HF_REPO}&config=default&split=train"

TIMEOUT = 45


def download_uci_sms(raw_dir: Path = RAW_DIR) -> Path | None:
    """Download and extract `SMSSpamCollection` from UCI ML Repository."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "SMSSpamCollection"
    if target.exists() and target.stat().st_size > 100_000:
        print(f"[download] UCI already present: {target} ({target.stat().st_size:,} bytes)")
        return target

    last_error: Exception | None = None
    for url in UCI_URLS:
        try:
            print(f"[download] Fetching UCI SMS Spam Collection from {url} ...")
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            with zipfile.ZipFile(BytesIO(resp.content)) as zf:
                for member in zf.namelist():
                    if member.endswith("SMSSpamCollection"):
                        data = zf.read(member)
                        target.write_bytes(data)
                        print(f"[download] Saved {target} ({len(data):,} bytes)")
                        return target
                raise RuntimeError(f"SMSSpamCollection not found inside zip: {zf.namelist()}")
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            print(f"[download] Warning: UCI fetch failed from {url}: {exc}")

    print(f"[download] Could not download UCI dataset: {last_error}")
    return None


def _parse_json_or_jsonl(raw_bytes: bytes) -> list[dict[str, Any]]:
    text = raw_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        return []
    # 1. Standard JSON array (or dict wrapping a list)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            for key in ("data", "rows", "train", "examples", "messages"):
                val = parsed.get(key)
                if isinstance(val, list):
                    return val
    except json.JSONDecodeError as exc:
        print(f"[download] Standard JSON parse failed ({exc}); head={text[:120]!r}")

    # 2. JSON Lines (one JSON object per line)
    rows: list[dict[str, Any]] = []
    ok = True
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
            else:
                ok = False
                break
        except json.JSONDecodeError:
            ok = False
            break
    if ok and rows:
        return rows

    # 3. Trailing-comma cleanup or Python-style dict list fallback (literal_eval is safe).
    import ast
    import re

    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        pass
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return parsed
    except (ValueError, SyntaxError) as exc:
        print(f"[download] literal_eval fallback failed: {exc}")
    return []


def download_hf_hinglish(raw_dir: Path = RAW_DIR) -> Path | None:
    """Download `bolewara/hinglish-scam-text-dataset` into `data/raw/hinglish_scam_hf.json`."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / "hinglish_scam_hf.json"
    if target.exists() and target.stat().st_size > 10_000:
        print(f"[download] HF Hinglish already present: {target} ({target.stat().st_size:,} bytes)")
        return target

    # Strategy 1: Inspect repo tree via HF Hub API and fetch JSON/JSONL directly.
    try:
        print(f"[download] Listing files in {HF_REPO} ...")
        tree_resp = requests.get(HF_TREE_URL, timeout=TIMEOUT)
        tree_resp.raise_for_status()
        entries = tree_resp.json()
        json_candidates = [
            e["path"]
            for e in entries
            if isinstance(e, dict)
            and isinstance(e.get("path"), str)
            and e["path"].lower().endswith((".json", ".jsonl"))
        ]
        for rel_path in json_candidates:
            file_url = f"{HF_RAW_BASE}/{rel_path}"
            print(f"[download] Fetching {file_url} ...")
            resp = requests.get(file_url, timeout=TIMEOUT)
            resp.raise_for_status()
            rows = _parse_json_or_jsonl(resp.content)
            print(f"[download] Parsed {len(rows)} row(s) from {rel_path}")
            if rows and isinstance(rows[0], dict) and "text" in rows[0] and "label" in rows[0]:
                target.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[download] Saved {len(rows)} rows to {target}")
                return target
    except Exception as exc:  # noqa: BLE001
        print(f"[download] Warning: HF tree JSON fetch failed: {exc}")

    # Strategy 2: Paginate Hugging Face Datasets Server rows endpoint.
    try:
        print(f"[download] Trying HF datasets-server API for {HF_REPO} ...")
        collected: list[dict[str, Any]] = []
        offset = 0
        page_size = 100
        while offset < 10_000:
            url = f"{HF_ROWS_API}&offset={offset}&length={page_size}"
            resp = requests.get(url, timeout=TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            batch = payload.get("rows", [])
            if not batch:
                break
            for item in batch:
                row = item.get("row", {})
                if "text" in row and "label" in row:
                    collected.append({"text": row["text"], "label": int(row["label"])})
            offset += len(batch)
            if len(batch) < page_size:
                break
        if collected:
            target.write_text(json.dumps(collected, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"[download] Saved {len(collected)} rows via rows API to {target}")
            return target
    except Exception as exc:  # noqa: BLE001
        print(f"[download] Warning: HF datasets-server fallback failed: {exc}")

    return None


def main() -> None:
    uci = download_uci_sms()
    hf = download_hf_hinglish()
    print(f"[download] Summary -> UCI: {bool(uci)}, HF Hinglish: {bool(hf)}")


if __name__ == "__main__":
    main()
