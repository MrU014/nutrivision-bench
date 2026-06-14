# Training — fine-tune a small VLM (the part *you* run)

This is the heart of the project and the bullet that survives a technical
interview: **a small model you fine-tuned, quantized, and benchmarked yourself.**
It is deliberately not run by CI or the website, so every number you report is
one you can explain.

Budget: ~1–3 hours on a **free** Colab T4 or Kaggle P100 for a 2B model.

---

## Step 1 — make training data (lots) + keep eval data separate

```bash
# big synthetic TRAIN split (different seed than gold so there's no overlap)
python data/generate_synthetic.py --n 800 --split train --seed 7
python training/prepare_dataset.py --split train

# GOLD eval split stays held out (ideally hand-labeled real photos)
python data/generate_synthetic.py --n 120 --split gold --seed 42
```

> 🔑 Never train on the gold split. The whole benchmark is meaningless if train
> and eval overlap — interviewers will ask, so get this right.

## Step 2 — fine-tune (Colab)

Open a Colab/Kaggle GPU notebook and run:

```python
!git clone https://github.com/MrU014/nutrivision-bench && cd nutrivision-bench
!pip install -r training/requirements.txt
!python data/generate_synthetic.py --n 800 --split train --seed 7
!python training/prepare_dataset.py --split train
!python training/finetune_qlora.py --epochs 2 --out runs/qlora --wandb
```

`finetune_qlora.py` does 4-bit QLoRA on `Qwen/Qwen2-VL-2B-Instruct` (swap with
`--model HuggingFaceTB/SmolVLM-Instruct` or a Moondream build). LoRA touches only
the attention projections; the vision tower stays frozen.

## Step 3 — benchmark it on the SAME gold set as everyone else

```bash
NV_FINETUNED_DIR=runs/qlora python eval/run_eval.py \
    --systems ocr,finetuned,gemini,openai --date 2026-06-15
```

This appends your model to `eval/results.json`. Commit it and the live
leaderboard updates. **That** is your headline row.

## Step 4 (stretch) — ship it on-device

Export to ONNX and run in the browser via `transformers.js` / ONNX Runtime Web,
replacing the OCR baseline in the live demo:

```bash
# sketch — see https://huggingface.co/docs/optimum/onnxruntime/usage_guides/models
optimum-cli export onnx --model runs/qlora-merged runs/onnx
```

Then load it in `js/vlm.js` and flip the demo's engine toggle to your own model.

---

## What to write on your résumé (once the numbers are real)

> *Fine-tuned a 2B-parameter vision-language model (QLoRA, 4-bit) for structured
> nutrition-label extraction, reaching **N%** field accuracy — within **M%** of
> GPT-4o-mini — at **$0** inference cost running on-device, benchmarked with a
> custom eval harness on a held-out gold set.*

Fill in N and M from **your** run. Don't pre-fill them. That blank is the
integrity of the whole project.

## Talking points interviewers will probe

- **Why QLoRA?** memory: 4-bit base + low-rank adapters fit a 2B VLM on a T4.
- **Why freeze the vision tower?** small data; adapt the language head to emit
  schema-valid JSON, not re-learn vision.
- **Train/eval leakage?** different seeds + (ideally) real photos in gold only.
- **Why does on-device matter?** privacy (image never leaves device) + $0
  marginal cost + offline. The tradeoff is accuracy vs. a frontier API — which
  is exactly what the leaderboard quantifies.
