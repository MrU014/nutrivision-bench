#!/usr/bin/env python3
"""
finetune_qlora.py — QLoRA fine-tune of a small vision-language model for
nutrition-label extraction.

Target: Qwen/Qwen2-VL-2B-Instruct (swap with --model for SmolVLM / Moondream).
Runs on a single ~16GB GPU (free Colab T4 / Kaggle) thanks to 4-bit + LoRA.

This is real, runnable training code. It is intentionally NOT executed in CI or
by the website — you run it, so the resulting leaderboard number is yours to
defend in an interview. See training/README.md for the exact Colab steps.

    python training/prepare_dataset.py --split train
    python training/finetune_qlora.py --epochs 2 --out runs/qlora

Then benchmark it:
    NV_FINETUNED_DIR=runs/qlora python eval/run_eval.py --systems ocr,finetuned,gemini
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_chat_jsonl(path):
    from datasets import Dataset
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2-VL-2B-Instruct")
    ap.add_argument("--train", default=str(ROOT / "training" / "data" / "train.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "runs" / "qlora"))
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--wandb", action="store_true", help="log to Weights & Biases")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import (AutoProcessor, AutoModelForVision2Seq,
                              BitsAndBytesConfig, TrainingArguments)
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer

    if not Path(args.train).exists():
        raise SystemExit("Run `python training/prepare_dataset.py --split train` first.")

    # ---- 4-bit base model (QLoRA) ----
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForVision2Seq.from_pretrained(
        args.model, quantization_config=bnb, torch_dtype=torch.bfloat16, device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # attention only; keep vision tower frozen
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    ds = load_chat_jsonl(args.train)

    # ---- collator: render chat template, attach the image, mask the prompt ----
    def collate(batch):
        texts, images = [], []
        for ex in batch:
            texts.append(processor.apply_chat_template(ex["messages"], tokenize=False,
                                                       add_generation_prompt=False))
            images.append(Image.open(ex["image"]).convert("RGB"))
        model_inputs = processor(text=texts, images=images, return_tensors="pt",
                                 padding=True, truncation=True, max_length=args.max_len)
        labels = model_inputs["input_ids"].clone()
        labels[labels == processor.tokenizer.pad_token_id] = -100
        # also mask image pad tokens if the processor exposes them
        img_tok = getattr(processor.tokenizer, "convert_tokens_to_ids", lambda *_: None)("<|image_pad|>")
        if isinstance(img_tok, int) and img_tok >= 0:
            labels[labels == img_tok] = -100
        model_inputs["labels"] = labels
        return model_inputs

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.bs,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,
        report_to=("wandb" if args.wandb else "none"),
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model, args=targs, train_dataset=ds, data_collator=collate,
    )
    trainer.train()
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    print(f"\n✓ adapter saved to {args.out}")
    print("Benchmark it:")
    print(f"  NV_FINETUNED_DIR={args.out} python eval/run_eval.py --systems ocr,finetuned,gemini")


if __name__ == "__main__":
    main()
