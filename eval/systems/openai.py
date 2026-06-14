"""openai.py — frontier VLM baseline (OpenAI). Needs OPENAI_API_KEY."""
import os, time, json, base64, urllib.request
from pathlib import Path

META = {
    "id": "openai",
    "name": "GPT-4o mini",
    "location": "cloud API",
    "cost_per_call_usd": 0.00025,  # edit to match current pricing
}

PROMPT = (
    "Read the nutrition facts panel and return ONLY JSON with keys: serving_size "
    "(string), calories, total_fat_g, total_carbs_g, sugars_g, protein_g, sodium_mg "
    "(numbers). null if not visible."
)


def _one(img_path, key):
    b64 = base64.b64encode(Path(img_path).read_bytes()).decode()
    body = {
        "model": "gpt-4o-mini",
        "temperature": 0,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": [
                {"type": "text", "text": "Extract the nutrition facts."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ]},
        ],
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        j = json.loads(r.read())
    return json.loads(j["choices"][0]["message"]["content"])


def predict_all(examples, data_dir, args=None):
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("  [openai] OPENAI_API_KEY not set — skipping.")
        return [None] * len(examples), []
    records, lats = [], []
    for ex in examples:
        try:
            t0 = time.perf_counter()
            rec = _one(data_dir / ex["image"], key)
            lats.append((time.perf_counter() - t0) * 1000)
            records.append(rec)
        except Exception as e:
            print(f"  [openai] {ex['image']}: {e}")
            records.append(None)
    return records, lats
