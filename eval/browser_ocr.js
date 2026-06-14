/* ============================================================
   browser_ocr.js — run the deployed on-device OCR pipeline headless.

   Reads a JSON manifest from stdin: [{id, path}, ...]
   For each image: OCR with Tesseract.js, parse with the SAME js/parser.js
   the website uses, and print {id, record, ms} as one JSON line per image.

   Requires: node, puppeteer-core, and a Chrome at $NV_CHROME.
     npm install puppeteer-core
   ============================================================ */
const fs = require("fs");
const path = require("path");

(async () => {
  const manifest = JSON.parse(fs.readFileSync(0, "utf8"));
  let puppeteer;
  try {
    // puppeteer-core is ESM-only in recent versions; load via dynamic import
    puppeteer = (await import("puppeteer-core")).default;
  } catch (e) {
    console.error("puppeteer-core not installed. Run: npm install puppeteer-core\n" + e);
    process.exit(2);
  }

  const chrome = process.env.NV_CHROME;
  if (!chrome) { console.error("NV_CHROME not set"); process.exit(2); }

  const repoRoot = path.resolve(__dirname, "..");
  const browser = await puppeteer.launch({
    executablePath: chrome,
    headless: "new",
    args: ["--no-sandbox", "--disable-setuid-sandbox", "--disable-gpu"],
  });
  const page = await browser.newPage();
  page.on("console", (m) => { if (m.type() === "error") console.error("[page]", m.text()); });

  // minimal DOM; pull in tesseract + the project's own schema/parser
  await page.setContent("<!doctype html><html><body></body></html>");
  await page.addScriptTag({ url: "https://cdn.jsdelivr.net/npm/tesseract.js@5/dist/tesseract.min.js" });
  await page.addScriptTag({ path: path.join(repoRoot, "js", "schema.js") });
  await page.addScriptTag({ path: path.join(repoRoot, "js", "parser.js") });

  // create a reusable worker once (PSM 4 + 2x upscale, matching js/ocr.js)
  await page.evaluate(async () => {
    window.__worker = await Tesseract.createWorker("eng", 1);
    await window.__worker.setParameters({ tessedit_pageseg_mode: "4" });
    window.__upscale = (url, f) => new Promise((res) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.width * f; c.height = img.height * f;
        const x = c.getContext("2d");
        x.fillStyle = "#fff"; x.fillRect(0, 0, c.width, c.height);
        x.drawImage(img, 0, 0, c.width, c.height);
        res(c.toDataURL("image/png"));
      };
      img.onerror = () => res(url);
      img.src = url;
    });
  });

  for (const item of manifest) {
    try {
      const buf = fs.readFileSync(item.path);
      const dataUrl = "data:image/png;base64," + buf.toString("base64");
      const out = await page.evaluate(async (url) => {
        const big = await window.__upscale(url, 2);
        const t0 = performance.now();
        const { data } = await window.__worker.recognize(big);
        const ms = performance.now() - t0;
        const record = window.NVParser.parse(data.text || "");
        return { record, ms, text: data.text || "" };
      }, dataUrl);
      process.stdout.write(JSON.stringify({ id: item.id, record: out.record, ms: out.ms }) + "\n");
    } catch (e) {
      process.stdout.write(JSON.stringify({ id: item.id, record: null, ms: 0, error: String(e) }) + "\n");
    }
  }

  await browser.close();
})().catch((e) => { console.error(e); process.exit(1); });
