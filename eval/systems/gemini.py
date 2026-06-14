"""gemini.py — frontier VLM baseline (Google Gemini). Needs GEMINI_API_KEY."""
import os, time, json, base64, urllib.request, urllib.error
from pathlib import Path

META = {
    "id": "gemini",
    "name": "Gemini 2.0 Flash",
    "location": "cloud API",
    # rough public list price for a small image + short output; edit to match current pricing
    "cost_per_call_usd": 0.00018,
}

PROMPT = (
    "You are a nutrition-label extraction engine. Read the nutrition facts panel "
    "and return ONLY JSON with keys: serving_size (string), calories, total_fat_g, "
    "total_carbs_g, sugars_g, protein_g, sodium_mg (numbers). null if not visible."
)


def _one(img_path, key):
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode()
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "gemini-2.0-flash:generateContent?key=" + key)
    body = {
        "contents": [{"parts": [{"text": PROMPT},
                                 {"inline_data": {"mime_type": "image/png", "data": b64}}]}],
        "generationConfig": {"temperature": 0, "response_mime_type": "application/json"},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read())
    text = j["candidates"][0]["content"]["parts"][0]["text"]
    m = text[text.find("{"): text.rfind("}") + 1]
    return json.loads(m)


def predict_all(examples, data_dir, args=None):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        print("  [gemini] GEMINI_API_KEY not set — skipping.")
        return [None] * len(examples), []
    records, lats = [], []
    for ex in examples:
        try:
            t0 = time.perf_counter()
            rec = _one(data_dir / ex["image"], key)
            lats.append((time.perf_counter() - t0) * 1000)
            records.append(rec)
        except Exception as e:
            print(f"  [gemini] {ex['image']}: {e}")
            records.append(None)
    return records, lats
