"""System registry. Each module exposes META and predict_all(examples, data_dir, args)."""
from . import ocr, gemini, openai, finetuned

REGISTRY = {
    "ocr": ocr,
    "gemini": gemini,
    "openai": openai,
    "finetuned": finetuned,
}

# Order shown on the leaderboard.
DEFAULT_ORDER = ["ocr", "finetuned", "gemini", "openai"]
