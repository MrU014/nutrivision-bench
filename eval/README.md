# Eval harness

Everything the leaderboard shows is produced here. Nothing is hand-typed.

## Quick start (free, no API keys)

```bash
# from repo root
python data/generate_synthetic.py --n 120 --split gold   # labeled data
python eval/run_eval.py --systems ocr --date 2026-06-15   # benchmark on-device OCR
```

This writes `eval/results.json`, which the website reads to render the table.

## Add frontier baselines

```bash
export GEMINI_API_KEY=...      # optional
export OPENAI_API_KEY=...      # optional
python eval/run_eval.py --systems ocr,gemini,openai --date 2026-06-15
```

> ⚠️ These call paid APIs with **your** key and spend **your** money — typically
> a fraction of a cent per image. Start with `--limit 10` to sanity-check.

## Add your fine-tuned model

```bash
NV_FINETUNED_DIR=runs/qlora python eval/run_eval.py --systems ocr,finetuned,gemini --date 2026-06-15
```

## What gets measured

| Metric | Meaning |
|---|---|
| **Field accuracy** | fraction of labeled fields correct (numbers within tolerance) |
| **Exact match** | fraction of labels with *every* field correct |
| **p50 / p95 latency** | per-image wall-clock; p95 is the tail you feel |
| **Cost / 1k** | inference cost per 1,000 images (on-device = $0) |
| **failure_rate_by_field** | which fields each system gets wrong most (in `results_detail.json`) |

Tolerances live in `data/schema.json` and are applied identically by
`eval/metrics.py` (Python) and `js/schema.js` (browser).

## OCR engine: same as the website

`--systems ocr` runs the **exact** Tesseract.js pipeline the site ships, headless,
via `eval/browser_ocr.js` (Node + `puppeteer-core` + system Chrome). If Node/Chrome
aren't present it falls back to `rapidocr-onnxruntime` so the harness still runs.

```bash
npm install puppeteer-core   # one-time, for the browser path
```
