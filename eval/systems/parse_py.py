"""
parse_py.py — Python port of js/parser.js.

Used by the pure-Python OCR fallback so the harness can run even where a
browser isn't available. Kept deliberately in lock-step with the JS parser.
"""
import re
from pathlib import Path
import json

SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "data" / "schema.json").read_text())
KEYS = [f["key"] for f in SCHEMA["fields"]]

ALIASES = [
    ("calories",      [r"calories", r"energy"]),
    ("total_fat_g",   [r"total\s*fat", r"\bfat\b"]),
    ("total_carbs_g", [r"total\s*carb", r"carbohydrate", r"\bcarb"]),
    ("sugars_g",      [r"sugars?", r"of which sugars"]),
    ("protein_g",     [r"protein"]),
    ("sodium_mg",     [r"sodium", r"salt"]),
]


def _number_after(line, idx, key):
    # gram/mg fields: FIRST number (unit-misread "7 g"->"7 9" stays separate).
    # calories: join space-split digits ("2 30"->230) then first number.
    tail = line[idx:]
    tail = re.sub(r"[_:=]+", " ", tail)
    tail = re.sub(r"(\d),(?=\d)", r"\1.", tail)
    if key == "calories":
        tail = re.sub(r"[()\[\]{}]", "", tail)
        tail = re.sub(r"(\d)[ ]+(?=\d)", r"\1", tail)
    nums = re.findall(r"\d+(?:\.\d+)?", tail)
    if not nums:
        return None
    try:
        return float(nums[0])
    except ValueError:
        return None


def parse(text):
    out = {k: None for k in KEYS}
    if not text:
        return out
    lines = [l.strip() for l in re.split(r"\r?\n", text) if l.strip()]

    # serving size
    for line in lines:
        m = re.search(r"serving\s*size[:\s]*([^\n]+)", line, re.I) or \
            re.search(r"per\s+([0-9.,]+\s*(?:g|ml|oz|tbsp|cup|piece|pieces|servings?))", line, re.I)
        if m:
            v = re.sub(r"^[:\-–]\s*", "", m.group(1).strip())
            v = re.sub(r"[^A-Za-z0-9 ().,/+-]", "", v)   # drop stray OCR junk
            v = re.sub(r"\s{2,}", " ", v)
            v = re.sub(r"[.;]+$", "", v).strip()
            if len(v) <= 40:
                out["serving_size"] = v
                break

    # numeric fields (with next-line fallback when OCR wraps the value)
    for i, line in enumerate(lines):
        for key, pats in ALIASES:
            if out[key] is not None:
                continue
            for pat in pats:
                am = re.search(pat, line, re.I)
                if not am:
                    continue
                val = _number_after(line, am.end(), key)
                if val is not None:
                    if key == "calories" and val > 2000:
                        val = val / 10
                    # abstain on physically impossible values (OCR/join artifacts)
                    if key in ("total_fat_g", "total_carbs_g", "sugars_g", "protein_g") and val > 200:
                        break
                    if key == "sodium_mg" and val > 5000:
                        break
                    if key == "calories" and val > 2000:
                        break
                    out[key] = round(val) if key in ("calories", "sodium_mg") else round(val, 1)
                    break

    if out["sugars_g"] is not None and out["total_carbs_g"] is not None and \
       out["sugars_g"] > out["total_carbs_g"] + 0.6:
        out["sugars_g"] = min(out["sugars_g"], out["total_carbs_g"])
    return out
