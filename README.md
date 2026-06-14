<div align="center">

# 🍱 NutriVision Bench

**On-device nutrition-label understanding — benchmarked against frontier APIs on accuracy, latency, and cost.**

[**▶ Live demo**](https://mru014.github.io/nutrivision-bench) · [Eval harness](eval/) · [Training](training/)

</div>

---

## The one-line pitch

> A vision pipeline that reads a nutrition-facts panel and returns clean JSON,
> running **entirely in the browser at zero inference cost** — then a rigorous
> eval harness that benchmarks it head-to-head against GPT-4o-mini and Gemini on
> **field accuracy, p95 latency, and cost-per-inference**, with a clear path to a
> fine-tuned small model that aims to match them for free.

This project is deliberately about the **engineering around the model** — data,
evals, cost/latency tradeoffs, on-device deployment — not just an API call behind
a pretty UI. Every number in it is produced by the harness; **none are
hand-typed.**

## Why it's built this way

Most "AI" portfolio projects are an API wrapper. The hard, hireable parts are the
parts those skip:

| Layer | What's here | Why an interviewer cares |
|---|---|---|
| **Data** | schema-validated gold set + augmented synthetic generator | "Where did ground truth come from?" has a real answer |
| **Eval** | one command → accuracy, p50/p95 latency, $/1k, failure-by-field | shows you think in metrics and tradeoffs |
| **Model** | QLoRA fine-tune of a 2B VLM (runnable, Colab-ready) | you can *train*, not just *prompt* |
| **Serving** | 4-bit / on-device (WebGPU/ONNX) target, live in-browser demo | you understand deployment constraints |
| **Honesty** | no fabricated benchmarks; blanks until you run them | the numbers survive cross-examination |

## The benchmark

Run `python eval/run_eval.py` and this table (rendered live on the site from
`eval/results.json`) fills in:

| System | Runs on | Field acc. | Exact match | p95 latency | Cost / 1k |
|---|---|---:|---:|---:|---:|
| Tesseract.js OCR + parser | browser/device | **68.0%** | 10.0% | 537ms | **$0.00** |
| Fine-tuned VLM (yours) | device (after export) | _train it_ | _train it_ | _train it_ | **$0.00** |
| Gemini 2.0 Flash | cloud API | _your key_ | _your key_ | _your key_ | ~$0.18 |
| GPT-4o-mini | cloud API | _your key_ | _your key_ | _your key_ | ~$0.25 |

<sub>OCR row: real numbers from `eval/run_eval.py` on n=80 synthetic augmented labels (2026-06-15). Frontier/fine-tuned rows populate when you run them with your own keys / trained model — intentionally left blank rather than fabricated.</sub>

> Numbers populate when you run the harness. The committed `eval/results.json`
> reflects the **synthetic, augmented** gold set (reproducible from a clean
> checkout). Swap in hand-labeled real photographs for headline résumé numbers —
> the schema and harness are identical.

## Quick start

```bash
# 1) clone + make a labeled dataset (synthetic, reproducible)
python data/generate_synthetic.py --n 120 --split gold

# 2) benchmark the on-device OCR baseline — free, no API keys
npm install puppeteer-core            # for the browser OCR engine (optional; has a python fallback)
python eval/run_eval.py --systems ocr --date $(date +%F)

# 3) open the demo
python -m http.server 8000            # → http://localhost:8000
```

Add frontier baselines with your own keys, then fine-tune your own model — see
[`eval/README.md`](eval/README.md) and [`training/README.md`](training/README.md).

## Repository layout

```
index.html, css/, js/      # the live, on-device demo (GitHub Pages root)
data/                      # schema + synthetic dataset generator + gold set
eval/                      # the benchmark: run_eval.py, metrics, system adapters
  browser_ocr.js           #   runs the site's own OCR engine headless for parity
training/                  # QLoRA fine-tune + dataset prep + export notes
```

## Roadmap

- [x] On-device OCR + deterministic parser, live in-browser
- [x] Eval harness: accuracy / latency / cost / failure-by-field
- [x] Synthetic augmented dataset generator with ground truth
- [x] QLoRA fine-tuning pipeline (Colab-ready)
- [ ] Hand-labeled real-photo gold set (headline numbers)
- [ ] Fine-tuned VLM exported to ONNX, running on-device in the demo
- [ ] Active-learning loop: demo mis-reads → review queue → next training round

## License

MIT — see [LICENSE](LICENSE). Built by Anas.
