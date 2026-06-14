#!/usr/bin/env python3
"""
prepare_dataset.py — turn the gold set into chat-formatted training examples.

Reads data/<split>/labels.jsonl and writes training/data/<split>.jsonl where
each line is a chat sample:

    {"image": "<abs path>",
     "messages": [
        {"role":"user","content":"<instruction>"},
        {"role":"assistant","content":"<json answer>"}
     ]}

Use a generously-sized synthetic TRAIN split for fine-tuning and keep the
hand-labeled real photos for the GOLD eval split (never train on eval).
"""
import argparse, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

INSTRUCTION = (
    "Extract the nutrition facts from this label as JSON with exactly these keys: "
    "serving_size (string), calories, total_fat_g, total_carbs_g, sugars_g, "
    "protein_g, sodium_mg (numbers; use null if not visible). Return only JSON."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    args = ap.parse_args()

    src = ROOT / "data" / args.split / "labels.jsonl"
    if not src.exists():
        raise SystemExit(
            f"{src} not found. Generate it first, e.g.:\n"
            f"  python data/generate_synthetic.py --n 800 --split {args.split} --seed 7"
        )

    out_dir = ROOT / "training" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{args.split}.jsonl"

    n = 0
    with open(out, "w") as fh:
        for line in src.read_text().splitlines():
            if not line.strip():
                continue
            ex = json.loads(line)
            img = (ROOT / "data" / args.split / ex["image"]).resolve()
            answer = json.dumps(ex["truth"], ensure_ascii=False)
            fh.write(json.dumps({
                "image": str(img),
                "messages": [
                    {"role": "user", "content": INSTRUCTION},
                    {"role": "assistant", "content": answer},
                ],
            }) + "\n")
            n += 1

    print(f"✓ wrote {n} chat samples → {out}")


if __name__ == "__main__":
    main()
