"""
metrics.py — scoring for nutrition-label extraction.

Mirrors js/schema.js exactly so the live demo and the leaderboard
measure the same thing. Numeric fields use a tolerance; the serving
string is normalized before exact comparison.
"""
import json, re
from pathlib import Path

SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "data" / "schema.json").read_text())
FIELDS = SCHEMA["fields"]


def norm_serving(s):
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"grams?", "g", s)
    s = re.sub(r"[()]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def score_record(pred, truth):
    """Returns dict: fields{key:bool|None}, field_accuracy, exact_match, coverage."""
    fields, correct, labeled, present = {}, 0, 0, 0
    pred = pred or {}
    for f in FIELDS:
        k, typ = f["key"], f["type"]
        p, t = pred.get(k), truth.get(k)
        if p not in (None, ""):
            present += 1
        if t in (None, ""):
            fields[k] = None
            continue
        labeled += 1
        if typ == "number":
            pv = _num(p)
            ok = pv is not None and abs(pv - float(t)) <= f.get("tol", 0)
        else:
            ok = norm_serving(p) == norm_serving(t) and norm_serving(t) != ""
        fields[k] = ok
        correct += int(ok)

    return {
        "fields": fields,
        "field_accuracy": (correct / labeled) if labeled else 0.0,
        "exact_match": labeled > 0 and correct == labeled,
        "coverage": present / len(FIELDS),
        "correct": correct,
        "labeled": labeled,
    }


def aggregate(per_example, latencies_ms, cost_per_call_usd):
    """Roll per-example scores + timings into leaderboard metrics."""
    n = len(per_example)
    if n == 0:
        return {}
    field_acc = sum(e["field_accuracy"] for e in per_example) / n
    exact = sum(1 for e in per_example if e["exact_match"]) / n

    lat = sorted(latencies_ms)
    def pct(p):
        if not lat:
            return None
        i = min(len(lat) - 1, int(round((p / 100) * (len(lat) - 1))))
        return lat[i]

    # field-level failure breakdown
    fail = {f["key"]: 0 for f in FIELDS}
    total = {f["key"]: 0 for f in FIELDS}
    for e in per_example:
        for k, v in e["fields"].items():
            if v is None:
                continue
            total[k] += 1
            if not v:
                fail[k] += 1
    failure_rate = {k: (fail[k] / total[k] if total[k] else None) for k in fail}

    return {
        "field_accuracy": round(field_acc, 4),
        "exact_match": round(exact, 4),
        "p50_latency_ms": round(pct(50), 1) if lat else None,
        "p95_latency_ms": round(pct(95), 1) if lat else None,
        "cost_per_1k_usd": None if cost_per_call_usd is None else round(cost_per_call_usd * 1000, 4),
        "failure_rate_by_field": {k: (round(v, 3) if v is not None else None) for k, v in failure_rate.items()},
        "n": n,
    }
