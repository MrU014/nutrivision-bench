#!/usr/bin/env python3
"""
run_eval.py — the benchmark.

Scores one or more systems on the gold set and writes eval/results.json,
which the website reads to render the leaderboard. No number in this project
is hand-typed: it all comes from here.

USAGE
-----
    # 1) make a labeled set (synthetic, reproducible)
    python data/generate_synthetic.py --n 120 --split gold

    # 2) benchmark the on-device OCR baseline (free, no keys)
    python eval/run_eval.py --systems ocr

    # 3) add frontier baselines (your own keys, your own spend)
    GEMINI_API_KEY=... OPENAI_API_KEY=... python eval/run_eval.py --systems ocr,gemini,openai

    # 4) after training, benchmark your model
    NV_FINETUNED_DIR=runs/qlora python eval/run_eval.py --systems ocr,finetuned,gemini

Outputs:
    eval/results.json        # leaderboard (consumed by the website)
    eval/results_detail.json # per-example scores + failure breakdown
"""
import argparse, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

from metrics import score_record, aggregate, FIELDS  # noqa: E402
from systems import REGISTRY, DEFAULT_ORDER          # noqa: E402


def load_gold(split_dir):
    labels = split_dir / "labels.jsonl"
    if not labels.exists():
        sys.exit(f"No gold set at {labels}. Run: python data/generate_synthetic.py --n 120 --split gold")
    examples = [json.loads(l) for l in labels.read_text().splitlines() if l.strip()]
    return examples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", default="ocr", help="comma list: ocr,gemini,openai,finetuned")
    ap.add_argument("--data", default="data/gold", help="gold split dir (relative to repo root)")
    ap.add_argument("--limit", type=int, default=0, help="cap #examples (0=all) for a quick smoke test")
    ap.add_argument("--date", default="", help="stamp results with this date (the harness can't read the clock)")
    args = ap.parse_args()

    data_dir = (ROOT / args.data)
    examples = load_gold(data_dir)
    if args.limit:
        examples = examples[: args.limit]
    print(f"Loaded {len(examples)} gold examples from {data_dir}")

    requested = [s.strip() for s in args.systems.split(",") if s.strip()]
    for s in requested:
        if s not in REGISTRY:
            sys.exit(f"Unknown system '{s}'. Known: {list(REGISTRY)}")

    leaderboard = []
    detail = {}

    for sid in [s for s in DEFAULT_ORDER if s in requested]:
        mod = REGISTRY[sid]
        meta = dict(mod.META)
        print(f"\n▶ {meta['name']} ({sid})")
        records, lats = mod.predict_all(examples, data_dir, args)

        per_example, scored = [], 0
        for ex, rec in zip(examples, records):
            if rec is None:
                continue
            per_example.append(score_record(rec, ex["truth"]))
            scored += 1

        if scored == 0:
            print(f"  → no predictions (system skipped). Row will show as pending.")
            leaderboard.append({**meta, "precision": None, "recall": None, "f1": None,
                                "macro_f1": None, "exact_match": None, "field_accuracy": None,
                                "p50_latency_ms": None, "p95_latency_ms": None,
                                "cost_per_1k_usd": None, "n": 0})
            continue

        agg = aggregate(per_example, lats, meta.get("cost_per_call_usd"))
        row = {**meta, **{k: agg[k] for k in
               ("precision", "recall", "f1", "macro_f1", "exact_match", "field_accuracy",
                "p50_latency_ms", "p95_latency_ms", "cost_per_1k_usd", "per_field", "n")}}
        leaderboard.append(row)
        detail[sid] = {"aggregate": agg, "meta": meta}
        print(f"  F1={agg['f1']*100:.1f}%  precision={agg['precision']*100:.1f}%  recall={agg['recall']*100:.1f}%  "
              f"macro-F1={agg['macro_f1']*100:.1f}%  exact={agg['exact_match']*100:.1f}%")
        print(f"  p95={agg['p95_latency_ms']}ms  cost/1k=${agg['cost_per_1k_usd'] if agg['cost_per_1k_usd'] is not None else '—'}  (n={scored})")
        worst = sorted(agg["per_field"].items(), key=lambda kv: kv[1]["f1"])[:3]
        print("  weakest fields (F1): " + ", ".join(f"{k} {v['f1']*100:.0f}%" for k, v in worst))

    results = {
        "meta": {
            "dataset": f"{args.data} (synthetic, augmented)",
            "n_examples": len(examples),
            "generated_at": args.date or "(run with --date YYYY-MM-DD)",
            "note": ("Synthetic, augmented labels make this reproducible from a clean checkout. "
                     "Swap in hand-labeled real photographs for headline numbers — the schema and "
                     "harness are identical."),
        },
        "systems": leaderboard,
    }
    (ROOT / "eval" / "results.json").write_text(json.dumps(results, indent=2))
    (ROOT / "eval" / "results_detail.json").write_text(json.dumps(detail, indent=2))
    print(f"\n✓ wrote eval/results.json ({len(leaderboard)} systems)")


if __name__ == "__main__":
    main()
