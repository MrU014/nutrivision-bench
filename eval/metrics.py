"""
metrics.py — scoring for nutrition-label extraction.

We treat each (document, field) as a slot and use the standard slot-filling /
NER-style classification metrics, which is the framing an ML interviewer expects:

  - TP: field has a ground-truth value AND the prediction matches (within tolerance)
  - FP: the system predicted a value that does NOT match (wrong, or spurious)
  - FN: the field has a ground-truth value the system failed to produce
        (it abstained, or predicted the wrong value)

  precision = TP / (TP + FP)   "when it commits, how often is it right?"
  recall    = TP / (TP + FN)   "of all the fields, how many did it get right?"
  F1        = 2·P·R / (P + R)

This rewards calibrated abstention: guessing wrong costs precision AND recall,
while abstaining only costs recall. We report micro (pooled) and macro
(per-field averaged) F1, plus per-field P/R/F1 and document-level exact match.

Numeric fields use a tolerance; the serving string is normalized before
comparison. Kept in lock-step with js/schema.js.
"""
import json, re
from pathlib import Path

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "data" / "schema.json").read_text())
FIELDS = SCHEMA["fields"]
FIELD_KEYS = [f["key"] for f in FIELDS]


def norm_serving(s):
    """Score serving size on the nutritionally meaningful quantity (number + base
    unit), e.g. "170 g (about 12 pieces)" and "170 g" both -> "170g". This avoids
    penalizing the parser for a parenthetical OCR can't always capture, while
    still requiring the amount and unit to be right."""
    if s is None:
        return ""
    s = str(s).lower().replace("grams", "g").replace("gram", "g")
    num = re.search(r"\d+(?:\.\d+)?", s)
    unit = re.search(r"\b(g|ml|oz|kg|l|tbsp|tsp|cup|piece)", s)
    if num:
        return num.group(0) + (unit.group(1) if unit else "")
    return re.sub(r"[^a-z0-9]", "", s)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _is_correct(field, pred, truth):
    if field["type"] == "number":
        pv = _num(pred)
        return pv is not None and abs(pv - float(truth)) <= field.get("tol", 0)
    return norm_serving(pred) == norm_serving(truth) and norm_serving(truth) != ""


def score_record(pred, truth):
    """Per-document scoring → per-field {tp,fp,fn} counts + exact-match flag."""
    pred = pred or {}
    per_field = {}
    correct_labeled = labeled = 0
    for f in FIELDS:
        k = f["key"]
        gt, pv = truth.get(k), pred.get(k)
        has_gt = gt not in (None, "")
        has_pred = pv not in (None, "")
        correct = has_gt and has_pred and _is_correct(f, pv, gt)
        tp = 1 if correct else 0
        fp = 1 if (has_pred and not correct) else 0   # predicted but wrong/spurious
        fn = 1 if (has_gt and not correct) else 0     # had GT, didn't match
        per_field[k] = {"tp": tp, "fp": fp, "fn": fn}
        if has_gt:
            labeled += 1
            correct_labeled += tp
    return {
        "per_field": per_field,
        "exact_match": labeled > 0 and correct_labeled == labeled,
        "field_accuracy": (correct_labeled / labeled) if labeled else 0.0,
    }


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return p, r, f1


def aggregate(per_example, latencies_ms, cost_per_call_usd):
    """Roll per-example scores + timings into leaderboard metrics."""
    n = len(per_example)
    if n == 0:
        return {}

    # pool tp/fp/fn per field across all documents
    tot = {k: {"tp": 0, "fp": 0, "fn": 0} for k in FIELD_KEYS}
    for e in per_example:
        for k, c in e["per_field"].items():
            for kk in ("tp", "fp", "fn"):
                tot[k][kk] += c[kk]

    per_field = {}
    macro_p = macro_r = macro_f1 = 0.0
    for k in FIELD_KEYS:
        p, r, f1 = _prf(tot[k]["tp"], tot[k]["fp"], tot[k]["fn"])
        support = tot[k]["tp"] + tot[k]["fn"]
        per_field[k] = {"precision": round(p, 4), "recall": round(r, 4),
                        "f1": round(f1, 4), "support": support}
        macro_p += p; macro_r += r; macro_f1 += f1
    nf = len(FIELD_KEYS)
    macro_p, macro_r, macro_f1 = macro_p / nf, macro_r / nf, macro_f1 / nf

    TP = sum(tot[k]["tp"] for k in FIELD_KEYS)
    FP = sum(tot[k]["fp"] for k in FIELD_KEYS)
    FN = sum(tot[k]["fn"] for k in FIELD_KEYS)
    micro_p, micro_r, micro_f1 = _prf(TP, FP, FN)

    exact = sum(1 for e in per_example if e["exact_match"]) / n
    field_acc = sum(e["field_accuracy"] for e in per_example) / n

    lat = sorted(latencies_ms)
    def pct(p):
        if not lat:
            return None
        i = min(len(lat) - 1, int(round((p / 100) * (len(lat) - 1))))
        return lat[i]

    return {
        # headline (micro = pooled over every field decision)
        "precision": round(micro_p, 4),
        "recall": round(micro_r, 4),
        "f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "exact_match": round(exact, 4),
        "field_accuracy": round(field_acc, 4),
        "tp": TP, "fp": FP, "fn": FN,
        # ops
        "p50_latency_ms": round(pct(50), 1) if lat else None,
        "p95_latency_ms": round(pct(95), 1) if lat else None,
        "cost_per_1k_usd": None if cost_per_call_usd is None else round(cost_per_call_usd * 1000, 4),
        "per_field": per_field,
        "n": n,
    }
