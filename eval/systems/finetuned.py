"""
finetuned.py — YOUR fine-tuned VLM, evaluated locally.

This is the payoff system. After you run training/finetune_qlora.py and have
an adapter (or merged model) on disk, point MODEL_DIR at it (or set
NV_FINETUNED_DIR) and this adapter will score it on the exact same gold set as
everyone else — that is what produces the headline "matched frontier accuracy
at a fraction of the cost" row, honestly.

Left as a clearly-marked stub until you've trained, so the leaderboard never
shows a number you can't defend.
"""
import os, time, json
from pathlib import Path

MODEL_DIR = os.environ.get("NV_FINETUNED_DIR", "")

META = {
    "id": "finetuned",
    "name": "Fine-tuned VLM (yours)",
    "location": "device (after export)",
    "cost_per_call_usd": 0.0,
}

PROMPT = (
    "Extract the nutrition facts as JSON with keys serving_size, calories, "
    "total_fat_g, total_carbs_g, sugars_g, protein_g, sodium_mg."
)


def predict_all(examples, data_dir, args=None):
    if not MODEL_DIR or not Path(MODEL_DIR).exists():
        print("  [finetuned] No model yet. Train it (training/finetune_qlora.py), "
              "then set NV_FINETUNED_DIR=/path/to/adapter to benchmark it here.")
        return [None] * len(examples), []

    # ---- reference implementation for a HF vision-language model + PEFT adapter ----
    # Uncomment after `pip install transformers peft accelerate torch pillow`.
    #
    # import torch
    # from transformers import AutoProcessor, AutoModelForVision2Seq
    # from peft import PeftModel
    # base = os.environ.get("NV_BASE_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
    # processor = AutoProcessor.from_pretrained(base)
    # model = AutoModelForVision2Seq.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
    # model = PeftModel.from_pretrained(model, MODEL_DIR)
    # model.eval()
    # from PIL import Image
    # records, lats = [], []
    # for ex in examples:
    #     image = Image.open(data_dir / ex["image"]).convert("RGB")
    #     msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    #     prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
    #     inputs = processor(text=[prompt], images=[image], return_tensors="pt").to(model.device)
    #     t0 = time.perf_counter()
    #     out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    #     lats.append((time.perf_counter() - t0) * 1000)
    #     text = processor.batch_decode(out, skip_special_tokens=True)[0]
    #     try:
    #         records.append(json.loads(text[text.find("{"): text.rfind("}") + 1]))
    #     except Exception:
    #         records.append(None)
    # return records, lats

    print("  [finetuned] MODEL_DIR set but inference code is commented out — "
          "uncomment the reference block in eval/systems/finetuned.py.")
    return [None] * len(examples), []
