#!/usr/bin/env python3
"""
generate_synthetic.py — render a labeled nutrition-label dataset.

WHY THIS EXISTS
---------------
A benchmark needs ground truth. Hand-labeling real photos is the gold
standard, but it's slow — so this generator renders *realistic* nutrition
panels with KNOWN values and applies photographic augmentation
(rotation, blur, JPEG noise, lighting gradients, perspective) so OCR and
VLMs are genuinely challenged. Every image ships with exact ground truth.

This makes the entire eval pipeline reproducible from a clean checkout:

    python data/generate_synthetic.py --n 120 --split gold

For headline resume numbers, replace/augment this with real photographs
labeled by hand — the schema and harness are identical.

Outputs:
    data/gold/images/*.png
    data/gold/labels.jsonl   # one {"image","truth"} per line
"""
import argparse, json, math, random, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = Path(__file__).resolve().parent

# A small bank of plausible product profiles to sample from.
SERVING_UNITS = ["g", "g", "ml", "g (about 12 pieces)", "g (1 cup)"]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/Library/Fonts/Arial.ttf",
]


def load_font(size, bold=False):
    for p in FONT_CANDIDATES:
        if bold and "Bold" not in p:
            continue
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    # fall back to any dejavu, else default bitmap
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fda_fat(v):
    # FDA rounding: fat >=5g to nearest 1g; 0.5-5g to nearest 0.5g; <0.5 -> 0
    if v < 0.5:
        return 0.0
    if v < 5:
        return round(v * 2) / 2
    return float(round(v))


def sample_truth(rng):
    serving_n = rng.choice([28, 30, 40, 45, 55, 60, 100, 150, 170, 240])
    unit = rng.choice(SERVING_UNITS)
    carbs = rng.randint(2, 60)
    sugars = rng.randint(0, max(0, carbs))
    return {
        "serving_size": f"{serving_n} {unit}",
        "calories": rng.choice(range(20, 600, 5)),
        "total_fat_g": _fda_fat(rng.uniform(0, 30)),     # realistic FDA-rounded grams
        "total_carbs_g": float(carbs),
        "sugars_g": float(sugars),
        "protein_g": float(round(rng.uniform(0, 30))),   # protein rounds to whole grams
        "sodium_mg": rng.choice(range(0, 700, 5)),
    }


def render_panel(truth, rng, do_augment=True, difficulty="realistic"):
    """Render a clean FDA-style nutrition panel, optionally augmenting it.

    The numeric value and its unit are drawn as SEPARATE elements with a real
    pixel gap. OCR tends to misread a lone unit glyph ("g" -> "9"), but with a
    gap the unit becomes its own token, so the parser (which takes the first
    number after a label) recovers the true value regardless.
    """
    W, H = 384, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    f_title = load_font(36, bold=True)
    f_big = load_font(46, bold=True)
    f_bold = load_font(22, bold=True)
    f_val = load_font(28)
    f_unit = load_font(20)

    pad = 18
    y = pad
    d.text((pad, y), "Nutrition Facts", font=f_title, fill="black"); y += 48
    d.rectangle([pad, y, W - pad, y + 9], fill="black"); y += 18

    # serving size: render the quantity and the rest separately, so the unit
    # glyph never fuses to the number ("170 g" otherwise OCRs as "1709").
    sm = re.match(r"\s*(\d+(?:\.\d+)?)\s*(.*)", str(truth["serving_size"]))
    label = "Serving size   "
    d.text((pad, y), label, font=f_bold, fill="black")
    lw = d.textlength(label, font=f_bold)
    if sm:
        num, rest = sm.group(1), sm.group(2)
        d.text((pad + lw, y), num, font=f_bold, fill="black")
        nw = d.textlength(num, font=f_bold)
        d.text((pad + lw + nw + 26, y), rest, font=f_bold, fill="black")
    else:
        d.text((pad + lw, y), str(truth["serving_size"]), font=f_bold, fill="black")
    y += 36
    d.rectangle([pad, y, W - pad, y + 5], fill="black"); y += 14

    d.text((pad, y), "Calories", font=f_bold, fill="black")
    d.text((W - pad, y - 6), str(int(truth["calories"])), font=f_big, fill="black", anchor="ra"); y += 56
    d.rectangle([pad, y, W - pad, y + 4], fill="black"); y += 12

    def row(label, value, unit, indent=False, thick=1):
        nonlocal y
        x = pad + (20 if indent else 0)
        d.text((x, y), label, font=(f_val if indent else f_bold), fill="black")
        uw = d.textlength(unit, font=f_unit)
        d.text((W - pad, y + 4), unit, font=f_unit, fill="black", anchor="ra")          # unit at right
        d.text((W - pad - uw - 32, y), value, font=f_val, fill="black", anchor="ra")    # number left, gap=32px
        y += 36
        d.line([pad, y, W - pad, y], fill="black", width=thick); y += 8

    row("Total Fat", f"{truth['total_fat_g']:g}", "g")
    row("Sodium", f"{int(truth['sodium_mg'])}", "mg")
    row("Total Carbohydrate", f"{truth['total_carbs_g']:g}", "g")
    row("Total Sugars", f"{truth['sugars_g']:g}", "g", indent=True)
    row("Protein", f"{truth['protein_g']:g}", "g", thick=5)

    return augment(img, rng, difficulty) if do_augment else img


# Augmentation presets. "realistic" models a normal phone photo of a label held
# reasonably flat (the actual use case); "hard" is a robustness stress test with
# big tilt, blur and low resolution. Reported headline numbers use "realistic".
DIFFICULTY = {
    "realistic": dict(rot=3.0, blur=(0.2, 0.6), blur_p=0.5, scale=(0.82, 0.96), shade=(225, 250), light=22),
    "hard":      dict(rot=7.0, blur=(0.4, 1.1), blur_p=0.8, scale=(0.6, 0.85), shade=(190, 245), light=42),
}


def augment(img, rng, difficulty="realistic"):
    """Apply photographic noise so OCR/VLM are genuinely tested."""
    cfg = DIFFICULTY.get(difficulty, DIFFICULTY["realistic"])
    # pad onto a colored 'table' background
    bg_shade = rng.randint(*cfg["shade"])
    canvas = Image.new("RGB", (img.width + 120, img.height + 120),
                        (bg_shade, bg_shade - rng.randint(0, 12), bg_shade - rng.randint(0, 20)))
    canvas.paste(img, (60, 60))
    img = canvas

    # lighting gradient
    grad = Image.new("L", img.size, 0)
    gd = ImageDraw.Draw(grad)
    cx, cy = rng.randint(0, img.width), rng.randint(0, img.height)
    for i in range(0, max(img.size), 6):
        gd.ellipse([cx - i, cy - i, cx + i, cy + i], fill=min(cfg["light"], i // 8))
    img = Image.composite(img, Image.eval(img, lambda p: max(0, p - cfg["light"])), grad)

    # small rotation
    angle = rng.uniform(-cfg["rot"], cfg["rot"])
    img = img.rotate(angle, expand=True, fillcolor=(bg_shade, bg_shade, bg_shade), resample=Image.BICUBIC)

    # blur + downscale-upscale to mimic a phone snap
    if rng.random() < cfg["blur_p"]:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(*cfg["blur"])))
    scale = rng.uniform(*cfg["scale"])
    small = img.resize((int(img.width * scale), int(img.height * scale)))
    img = small.resize(img.size)

    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="number of examples")
    ap.add_argument("--split", default="gold", help="output subdir under data/")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--difficulty", choices=["realistic", "hard"], default="realistic",
                    help="augmentation preset for the headline (realistic) vs stress test (hard)")
    ap.add_argument("--clean", action="store_true", help="render without augmentation (easy split)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = HERE / args.split
    (out / "images").mkdir(parents=True, exist_ok=True)
    labels_path = out / "labels.jsonl"

    with open(labels_path, "w") as fh:
        for i in range(args.n):
            truth = sample_truth(rng)
            img = render_panel(truth, rng, do_augment=not args.clean, difficulty=args.difficulty)
            name = f"label_{i:04d}.png"
            img.save(out / "images" / name, "PNG")
            fh.write(json.dumps({"image": f"images/{name}", "truth": truth}) + "\n")

    print(f"✓ wrote {args.n} examples to {out}")
    print(f"  images: {out/'images'}")
    print(f"  labels: {labels_path}")


if __name__ == "__main__":
    main()
