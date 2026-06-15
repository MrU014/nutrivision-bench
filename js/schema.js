/* ============================================================
   schema.js — the single source of truth for the output schema
   and the scoring function. The Python eval harness mirrors this
   exact logic (see eval/metrics.py) so the live demo and the
   leaderboard measure the same thing.
   ============================================================ */
(function (global) {
  "use strict";

  // The structured target. Each field has a type and a tolerance
  // used when scoring numeric fields (OCR/▒models are rarely exact).
  const FIELDS = [
    { key: "serving_size",  label: "Serving size",  type: "string" },
    { key: "calories",      label: "Calories",      type: "number", tol: 5   },
    { key: "total_fat_g",   label: "Total fat (g)", type: "number", tol: 0.5 },
    { key: "total_carbs_g", label: "Total carbs (g)", type: "number", tol: 0.5 },
    { key: "sugars_g",      label: "Sugars (g)",    type: "number", tol: 0.5 },
    { key: "protein_g",     label: "Protein (g)",   type: "number", tol: 0.5 },
    { key: "sodium_mg",     label: "Sodium (mg)",   type: "number", tol: 5   },
  ];

  const NUMERIC_KEYS = FIELDS.filter(f => f.type === "number").map(f => f.key);

  function emptyRecord() {
    const r = {};
    FIELDS.forEach(f => { r[f.key] = null; });
    return r;
  }

  // Normalize a serving-size string for comparison: lowercase, collapse
  // whitespace, unify common unit spellings.
  // Score serving size on the meaningful quantity (number + base unit), so
  // "170 g (about 12 pieces)" and "170 g" both reduce to "170g". Mirrors
  // eval/metrics.py:norm_serving.
  function normServing(s) {
    if (s == null) return "";
    s = String(s).toLowerCase().replace(/grams?/g, "g");
    const num = s.match(/\d+(?:\.\d+)?/);
    const unit = s.match(/\b(g|ml|oz|kg|l|tbsp|tsp|cup|piece)/);
    if (num) return num[0] + (unit ? unit[1] : "");
    return s.replace(/[^a-z0-9]/g, "");
  }

  // Score a single prediction against ground truth.
  // Returns { fields: {key: bool}, fieldAccuracy: 0..1, exactMatch: bool, coverage: 0..1 }
  function score(pred, truth) {
    const fields = {};
    let correct = 0, present = 0;
    for (const f of FIELDS) {
      const t = truth[f.key];
      const p = pred ? pred[f.key] : null;
      if (p !== null && p !== undefined && p !== "") present++;
      if (t === null || t === undefined) { fields[f.key] = null; continue; } // not labeled → skip
      let ok = false;
      if (f.type === "number") {
        ok = (p !== null && p !== undefined && isFinite(p) &&
              Math.abs(Number(p) - Number(t)) <= (f.tol ?? 0));
      } else {
        ok = normServing(p) === normServing(t) && normServing(t) !== "";
      }
      fields[f.key] = ok;
      if (ok) correct++;
    }
    const labeled = Object.values(fields).filter(v => v !== null).length;
    const fieldAccuracy = labeled ? correct / labeled : 0;
    const exactMatch = labeled > 0 && correct === labeled;
    const coverage = present / FIELDS.length;
    return { fields, fieldAccuracy, exactMatch, coverage, correct, labeled };
  }

  global.NVSchema = { FIELDS, NUMERIC_KEYS, emptyRecord, normServing, score };
})(typeof window !== "undefined" ? window : globalThis);
