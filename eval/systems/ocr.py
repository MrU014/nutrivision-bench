"""
ocr.py — on-device OCR baseline.

Primary path: run the SAME engine the website ships (Tesseract.js) headless
via Node + the system Chrome, so the leaderboard and the live demo measure
the identical pipeline. (eval/browser_ocr.js)

Fallback path: pure-Python OCR via rapidocr-onnxruntime + parse_py, used when
Node/Chrome aren't available so the harness still runs anywhere.
"""
import json, subprocess, time, shutil, os
from pathlib import Path
from . import parse_py

ROOT = Path(__file__).resolve().parents[2]

META = {
    "id": "ocr",
    "name": "Tesseract.js OCR + parser",
    "location": "browser/device",
    "cost_per_call_usd": 0.0,
}


def _browser_predict(examples, data_dir):
    """Drive eval/browser_ocr.js over all images; returns (records, latencies) or None."""
    node = shutil.which("node")
    chrome = (shutil.which("google-chrome") or shutil.which("google-chrome-stable")
              or shutil.which("chromium") or shutil.which("chromium-browser"))
    runner = ROOT / "eval" / "browser_ocr.js"
    if not (node and chrome and runner.exists()):
        return None
    manifest = [{"id": i, "path": str((data_dir / ex["image"]).resolve())}
                for i, ex in enumerate(examples)]
    env = dict(os.environ, NV_CHROME=chrome)
    try:
        proc = subprocess.run(
            [node, str(runner)],
            input=json.dumps(manifest),
            capture_output=True, text=True, timeout=1800, env=env,
        )
    except Exception as e:
        print(f"  [ocr] browser runner failed to start: {e}")
        return None
    if proc.returncode != 0:
        print(f"  [ocr] browser runner exited {proc.returncode}:\n{proc.stderr[-600:]}")
        return None
    # browser_ocr.js prints one JSON object per line: {id, record, ms}
    by_id = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            o = json.loads(line)
            by_id[o["id"]] = o
        except Exception:
            pass
    if not by_id:
        print("  [ocr] browser runner produced no parseable output")
        return None
    records, lats = [], []
    for i in range(len(examples)):
        o = by_id.get(i)
        records.append(o["record"] if o else None)
        if o:
            lats.append(o["ms"])
    return records, lats


def _python_fallback(examples, data_dir):
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        print("  [ocr] no browser AND rapidocr not installed "
              "(`pip install rapidocr-onnxruntime`) — skipping OCR system.")
        return [None] * len(examples), []
    engine = RapidOCR()
    META["name"] = "RapidOCR + parser (python fallback)"
    records, lats = [], []
    for ex in examples:
        img = str((data_dir / ex["image"]).resolve())
        t0 = time.perf_counter()
        res, _ = engine(img)
        ms = (time.perf_counter() - t0) * 1000
        text = "\n".join(line[1] for line in res) if res else ""
        records.append(parse_py.parse(text))
        lats.append(ms)
    return records, lats


def predict_all(examples, data_dir, args=None):
    out = _browser_predict(examples, data_dir)
    if out is not None:
        return out
    return _python_fallback(examples, data_dir)
