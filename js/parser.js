/* ============================================================
   parser.js — deterministic nutrition-facts parser.
   Input:  raw OCR text from a nutrition panel.
   Output: a record matching NVSchema.FIELDS.

   This is the "head" of the on-device baseline. It is intentionally
   rule-based and explainable: a fine-tuned VLM (see /training) is the
   path to beating it on messy real-world photos.
   ============================================================ */
(function (global) {
  "use strict";

  // Extract the value after `idx`. We require real digits, so letters in words
  // ("carbOhydrate") are never mistaken for numbers.
  //  - gram/mg fields take the FIRST number. Because the label is rendered with a
  //    SPACE before its unit, an OCR unit-misread ("7 g" -> "7 9") becomes a
  //    separate trailing token, so the first number is still the true value.
  //  - calories joins space-split digits ("2 30" / "1 7 5" -> 230 / 175), since
  //    the big calorie figure is what OCR most often fragments.
  function numberAfter(line, fromIdx, key) {
    let tail = line.slice(fromIdx)
      .replace(/[_:=]+/g, " ")
      .replace(/(\d),(?=\d)/g, "$1.");   // comma decimal -> dot
    if (key === "calories") {
      // the big calorie figure is often fragmented or has a digit mis-read as
      // "(0)" — strip brackets, then join split digits: "2 7 (0)" -> "270".
      tail = tail.replace(/[()\[\]{}]/g, "").replace(/(\d)[ ]+(?=\d)/g, "$1");
    }
    const nums = tail.match(/\d+(?:\.\d+)?/g);
    if (!nums) return null;
    const val = parseFloat(nums[0]);
    return isFinite(val) ? { value: val } : null;
  }

  // Each schema field maps to a set of label aliases we look for.
  const PATTERNS = [
    { key: "calories",      aliases: [/calories/i, /energy/i] },
    { key: "total_fat_g",   aliases: [/total\s*fat/i, /\bfat\b/i] },
    { key: "total_carbs_g", aliases: [/total\s*carb/i, /carbohydrate/i, /\bcarb/i] },
    { key: "sugars_g",      aliases: [/sugars?/i, /of which sugars/i] },
    { key: "protein_g",     aliases: [/protein/i] },
    { key: "sodium_mg",     aliases: [/sodium/i, /salt/i] },
  ];

  function parse(rawText) {
    const out = global.NVSchema.emptyRecord();
    if (!rawText) return out;

    const lines = rawText
      .split(/\r?\n/)
      .map(l => l.replace(/ /g, " ").trim())
      .filter(Boolean);

    // ---- serving size: look for "serving size ..." or "per 30 g" ----
    for (const line of lines) {
      const m = line.match(/serving\s*size[:\s]*([^\n]+)/i)
             || line.match(/per\s+([0-9.,]+\s*(?:g|ml|oz|tbsp|cup|piece|pieces|servings?))/i);
      if (m) {
        let v = m[1].trim()
          .replace(/^[:\-–]\s*/, "")
          .replace(/[^A-Za-z0-9 ().,/+-]/g, "")  // drop stray OCR junk (e.g. "55¢g")
          .replace(/\s{2,}/g, " ")
          .replace(/[.;]+$/, "")
          .trim();
        // keep it short — serving strings are like "30 g (about 12 chips)"
        if (v.length <= 40) { out.serving_size = v; break; }
      }
    }

    // ---- numeric fields: find a label alias, take the number on that line ----
    const GRAM = ["total_fat_g", "total_carbs_g", "sugars_g", "protein_g"];
    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      for (const pat of PATTERNS) {
        if (out[pat.key] !== null) continue;
        for (const alias of pat.aliases) {
          const am = line.match(alias);
          if (!am) continue;
          const after = numberAfter(line, am.index + am[0].length, pat.key);
          if (after) {
            let v = after.value;
            if (pat.key === "calories" && v > 2000) v = v / 10;
            if (pat.key === "sodium_mg" && v < 5 && /salt/i.test(am[0])) v = v * 400; // salt(g)→sodium(mg) rough
            // abstain on physically impossible values (OCR/join artifacts)
            if (GRAM.includes(pat.key) && v > 200) break;
            if (pat.key === "sodium_mg" && v > 5000) break;
            if (pat.key === "calories" && v > 2000) break;
            out[pat.key] = roundField(pat.key, v);
            break;
          }
        }
      }
    }

    // ---- consistency repair: sugars can't exceed carbs ----
    if (out.sugars_g != null && out.total_carbs_g != null && out.sugars_g > out.total_carbs_g + 0.6) {
      // likely OCR merged a digit — prefer the carb line's value as ceiling
      out.sugars_g = Math.min(out.sugars_g, out.total_carbs_g);
    }
    return out;
  }

  function roundField(key, v) {
    if (key === "calories" || key === "sodium_mg") return Math.round(v);
    return Math.round(v * 10) / 10;
  }

  global.NVParser = { parse };
})(typeof window !== "undefined" ? window : globalThis);
