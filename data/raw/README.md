# Raw Data Directory

Original downloaded datasets live here and are **never edited manually**.
They are gitignored so the repository stays clean and lightweight.

Run:

```bash
python -m src.download_data
```

This fetches:
1. **UCI SMS Spam Collection** (CC BY 4.0) — https://archive.ics.uci.edu/dataset/228/sms+spam+collection
2. **Hinglish Scam Text Dataset** by Anuj Bolewar (CC BY 4.0) — https://huggingface.co/datasets/bolewara/hinglish-scam-text-dataset

See [docs/DATA_NOTES.md](../../docs/DATA_NOTES.md) for licenses, citations, labeling rules, and known limitations.
