/* ============================================================
   api.js — optional "frontier API" comparison path.
   Uses the user's OWN key, called directly from the browser.
   The key is held in memory only and never persisted or sent
   anywhere except the provider. This powers an honest, live
   side-by-side against a frontier VLM in the demo.
   ============================================================ */
(function (global) {
  "use strict";

  const SYSTEM_PROMPT =
    "You are a nutrition-label extraction engine. Read the nutrition facts " +
    "panel in the image and return ONLY a JSON object with these keys: " +
    "serving_size (string), calories (number), total_fat_g (number), " +
    "total_carbs_g (number), sugars_g (number), protein_g (number), " +
    "sodium_mg (number). Use null for any value not visible. No prose, no markdown.";

  function extractJson(text) {
    if (!text) return null;
    const m = text.match(/\{[\s\S]*\}/);
    if (!m) return null;
    try { return JSON.parse(m[0]); } catch { return null; }
  }

  // dataUrl -> "base64string", and the mime
  function splitDataUrl(dataUrl) {
    const [meta, b64] = dataUrl.split(",");
    const mime = (meta.match(/data:(.*?);/) || [, "image/jpeg"])[1];
    return { mime, b64 };
  }

  async function gemini(dataUrl, key) {
    const { mime, b64 } = splitDataUrl(dataUrl);
    const url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key=" + encodeURIComponent(key);
    const body = {
      contents: [{ parts: [ { text: SYSTEM_PROMPT }, { inline_data: { mime_type: mime, data: b64 } } ] }],
      generationConfig: { temperature: 0, response_mime_type: "application/json" },
    };
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error("Gemini " + r.status + ": " + (await r.text()).slice(0, 160));
    const j = await r.json();
    const text = j?.candidates?.[0]?.content?.parts?.[0]?.text || "";
    return extractJson(text);
  }

  async function openai(dataUrl, key) {
    const url = "https://api.openai.com/v1/chat/completions";
    const body = {
      model: "gpt-4o-mini",
      temperature: 0,
      response_format: { type: "json_object" },
      messages: [
        { role: "system", content: SYSTEM_PROMPT },
        { role: "user", content: [ { type: "text", text: "Extract the nutrition facts." }, { type: "image_url", image_url: { url: dataUrl } } ] },
      ],
    };
    const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json", Authorization: "Bearer " + key }, body: JSON.stringify(body) });
    if (!r.ok) throw new Error("OpenAI " + r.status + ": " + (await r.text()).slice(0, 160));
    const j = await r.json();
    return extractJson(j?.choices?.[0]?.message?.content || "");
  }

  // Returns { record, ms }
  async function extract(provider, dataUrl, key) {
    if (!key) throw new Error("No API key provided.");
    const t0 = performance.now();
    const record = provider === "openai" ? await openai(dataUrl, key) : await gemini(dataUrl, key);
    const ms = performance.now() - t0;
    return { record: record || global.NVSchema.emptyRecord(), ms };
  }

  global.NVApi = { extract };
})(typeof window !== "undefined" ? window : globalThis);
