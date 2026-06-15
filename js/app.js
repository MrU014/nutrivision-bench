/* ============================================================
   app.js — UI controller for the live extractor + leaderboard.
   ============================================================ */
(function () {
  "use strict";
  const $ = (s) => document.querySelector(s);

  // ---- state ----
  let currentDataUrl = null;
  let engine = "ocr"; // "ocr" | "api"

  // ---- elements ----
  const dropZone = $("#dropZone");
  const fileInput = $("#fileInput");
  const previewWrap = $("#previewWrap");
  const previewImg = $("#previewImg");
  const dropInner = $("#dropInner");
  const runBtn = $("#runBtn");
  const statusDot = $("#statusDot");
  const statusText = $("#statusText");
  const progress = $("#progress");
  const progressBar = $("#progressBar");
  const result = $("#result");
  const emptyState = $("#emptyState");
  const apiKeyRow = $("#apiKeyRow");

  // ---------- file handling ----------
  function setImage(dataUrl) {
    currentDataUrl = dataUrl;
    previewImg.src = dataUrl;
    previewWrap.hidden = false;
    dropInner.style.opacity = "0";
    runBtn.disabled = false;
    setStatus("idle", "Ready. Hit Extract.");
  }
  function clearImage() {
    currentDataUrl = null;
    previewWrap.hidden = true;
    dropInner.style.opacity = "1";
    runBtn.disabled = true;
    result.hidden = true;
    emptyState.hidden = false;
    setStatus("idle", "Pick a label to begin.");
  }
  function fileToDataUrl(file) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(r.result);
      r.onerror = rej;
      r.readAsDataURL(file);
    });
  }
  async function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    setImage(await fileToDataUrl(file));
  }

  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
  $("#browseBtn").addEventListener("click", () => fileInput.click());
  $("#resetBtn").addEventListener("click", clearImage);

  ["dragenter", "dragover"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.add("dragover"); }));
  ["dragleave", "drop"].forEach((ev) =>
    dropZone.addEventListener(ev, (e) => { e.preventDefault(); dropZone.classList.remove("dragover"); }));
  dropZone.addEventListener("drop", (e) => { if (e.dataTransfer.files[0]) handleFile(e.dataTransfer.files[0]); });

  // ---------- engine toggle ----------
  $("#engOcr").addEventListener("click", () => setEngine("ocr"));
  $("#engApi").addEventListener("click", () => setEngine("api"));
  function setEngine(e) {
    engine = e;
    $("#engOcr").classList.toggle("active", e === "ocr");
    $("#engApi").classList.toggle("active", e === "api");
    $("#engOcr").setAttribute("aria-selected", e === "ocr");
    $("#engApi").setAttribute("aria-selected", e === "api");
    apiKeyRow.hidden = e !== "api";
  }

  // ---------- status ----------
  function setStatus(kind, text) {
    statusDot.className = "status-dot " + kind;
    statusText.textContent = text;
  }

  // ---------- run ----------
  runBtn.addEventListener("click", run);
  async function run() {
    if (!currentDataUrl) return;
    runBtn.disabled = true;
    result.hidden = true;
    emptyState.hidden = true;

    try {
      let record, ms, ocrText = "", costStr, deviceStr;

      if (engine === "ocr") {
        setStatus("run", "Running OCR on-device…");
        progress.hidden = false; progressBar.style.width = "8%";
        const { text, ms: ocrMs } = await NVOcr.recognize(currentDataUrl, (p) => {
          progressBar.style.width = Math.max(8, p) + "%";
          setStatus("run", `Decoding panel… ${p}%`);
        });
        ocrText = text;
        setStatus("run", "Parsing → schema…");
        record = NVParser.parse(text);
        ms = ocrMs;
        costStr = "$0.00";
        deviceStr = "this device";
      } else {
        const key = $("#apiKey").value.trim();
        const provider = $("#apiProvider").value;
        if (!key) { setStatus("err", "Paste an API key first (or switch to On-device OCR)."); runBtn.disabled = false; return; }
        setStatus("run", `Calling ${provider}…`);
        progress.hidden = false; progressBar.style.width = "40%";
        const out = await NVApi.extract(provider, currentDataUrl, key);
        record = out.record; ms = out.ms;
        ocrText = "(frontier API — no intermediate OCR text)";
        costStr = "~$0.0003"; // rough order-of-magnitude for a small image on a mini model
        deviceStr = provider === "openai" ? "OpenAI cloud" : "Google cloud";
      }

      progressBar.style.width = "100%";
      renderResult(record, ms, ocrText, costStr, deviceStr);
      setStatus("ok", "Done.");
    } catch (err) {
      console.error(err);
      setStatus("err", (err && err.message) ? err.message : "Something went wrong.");
    } finally {
      setTimeout(() => { progress.hidden = true; progressBar.style.width = "0%"; }, 400);
      runBtn.disabled = false;
    }
  }

  function renderResult(record, ms, ocrText, costStr, deviceStr) {
    const present = NVSchema.FIELDS.filter(f => record[f.key] !== null && record[f.key] !== undefined && record[f.key] !== "").length;
    const coverage = Math.round((present / NVSchema.FIELDS.length) * 100);

    $("#mLatency").textContent = ms < 1000 ? Math.round(ms) + "ms" : (ms / 1000).toFixed(1) + "s";
    $("#mCost").textContent = costStr;
    $("#mConf").textContent = coverage + "%";
    $("#mDevice").textContent = deviceStr;
    $("#mDevice").style.fontSize = ".95rem";

    const fieldsEl = $("#resultFields");
    fieldsEl.innerHTML = "";
    for (const f of NVSchema.FIELDS) {
      const v = record[f.key];
      const has = v !== null && v !== undefined && v !== "";
      const div = document.createElement("div");
      div.className = "field";
      div.innerHTML = `<span class="k">${f.label}</span><span class="v ${has ? "" : "missing"}">${has ? v : "—"}</span>`;
      fieldsEl.appendChild(div);
    }

    $("#rawJson").textContent = JSON.stringify(record, null, 2);
    $("#rawText").textContent = ocrText.trim() || "(empty)";
    result.hidden = false;
  }

  // ---------- samples ----------
  // Inline SVG samples so the demo works with zero extra assets and stays crisp.
  // (Real photo samples can be dropped into /assets and referenced here too.)
  // Real, clean PNG labels (rendered by data/generate_synthetic.py) — OCR-friendly
  // and representative of the benchmark's image style.
  const SAMPLES = [
    { name: "Granola", src: "assets/sample-granola.png" },
    { name: "Yogurt",  src: "assets/sample-yogurt.png" },
    { name: "Chips",   src: "assets/sample-chips.png" },
  ];

  async function urlToDataUrl(src) {
    const blob = await (await fetch(src)).blob();
    return await new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => res(r.result);
      r.onerror = rej;
      r.readAsDataURL(blob);
    });
  }

  function initSamples() {
    const row = $("#sampleRow");
    SAMPLES.forEach((s) => {
      const img = document.createElement("img");
      img.className = "sample-thumb";
      img.src = s.src;
      img.alt = s.name + " nutrition label";
      img.title = "Try: " + s.name;
      img.addEventListener("click", async () => {
        try { setImage(await urlToDataUrl(s.src)); }
        catch { setImage(s.src); } // fallback to direct URL
      });
      row.appendChild(img);
    });
  }

  // ---------- leaderboard ----------
  const SYS_COLORS = { ocr: "#5eead4", "ocr_tesseractjs": "#5eead4", gemini: "#7c9cff", openai: "#a78bfa", claude: "#fbbf24", finetuned: "#4ade80", baseline: "#9aa1b2" };

  async function loadLeaderboard() {
    const body = $("#lbBody");
    try {
      const r = await fetch("eval/results.json", { cache: "no-store" });
      if (!r.ok) throw new Error("no results yet");
      const data = await r.json();
      renderLeaderboard(data);
    } catch {
      body.innerHTML = `<tr><td colspan="8" class="lb-loading">No <code>eval/results.json</code> yet — run <code>python eval/run_eval.py</code> to populate this table.</td></tr>`;
    }
  }

  function fmtPct(x) { return (x == null) ? '<span class="pending">pending</span>' : (x * 100).toFixed(1) + "%"; }
  function fmtMs(x)  { return (x == null) ? '<span class="pending">pending</span>' : (x < 1000 ? Math.round(x) + "ms" : (x/1000).toFixed(2) + "s"); }
  function fmtCost(x){ return (x == null) ? '<span class="pending">pending</span>' : (x === 0 ? "$0.00" : "$" + x.toFixed(2)); }

  const FIELD_LABELS = {
    serving_size: "Serving size", calories: "Calories", total_fat_g: "Total fat",
    total_carbs_g: "Total carbs", sugars_g: "Sugars", protein_g: "Protein", sodium_mg: "Sodium",
  };

  function renderLeaderboard(data) {
    const rows = data.systems || [];
    const f1s = rows.map(r => r.f1).filter(v => v != null);
    const bestF1 = f1s.length ? Math.max(...f1s) : null;

    const body = $("#lbBody");
    body.innerHTML = "";
    rows.forEach((s) => {
      const color = SYS_COLORS[s.id] || "#9aa1b2";
      const isDevice = s.location && /device|browser|local/i.test(s.location);
      const tr = document.createElement("tr");
      const f1Cls = (s.f1 != null && s.f1 === bestF1) ? "best" : "";
      tr.innerHTML = `
        <td><span class="sys-name"><span class="sys-dot" style="background:${color}"></span>${s.name}</span></td>
        <td><span class="badge ${isDevice ? "device" : "cloud"}">${s.location || "—"}</span></td>
        <td class="num">${fmtPct(s.precision)}</td>
        <td class="num">${fmtPct(s.recall)}</td>
        <td class="num ${f1Cls}">${fmtPct(s.f1)}</td>
        <td class="num">${fmtPct(s.exact_match)}</td>
        <td class="num">${fmtMs(s.p95_latency_ms)}</td>
        <td class="num">${fmtCost(s.cost_per_1k_usd)}</td>`;
      body.appendChild(tr);
    });

    if (data.meta) {
      $("#lbMeta").textContent = `n=${data.meta.n_examples ?? "?"} · ${data.meta.dataset ?? ""} · generated ${data.meta.generated_at ?? ""}`;
      $("#lbNote").textContent = data.meta.note || "";
      const g = $("#heroStats");
      if (g) {
        const gs = g.querySelector('[data-stat="gold"]'); if (gs && data.meta.n_examples) gs.textContent = data.meta.n_examples;
        const ss = g.querySelector('[data-stat="systems"]'); if (ss) ss.textContent = rows.length || 5;
        // headline F1 in hero
        const best = rows.find(r => r.f1 === bestF1);
        const fs = g.querySelector('[data-stat="f1"]'); if (fs && best) fs.textContent = (best.f1 * 100).toFixed(0) + "%";
      }
    }

    // per-field F1 breakdown for the best on-device system with data
    const sys = rows.find(r => r.per_field) || null;
    if (sys && sys.per_field) renderBreakdown(sys);
  }

  function renderBreakdown(sys) {
    const wrap = $("#breakdown");
    wrap.hidden = false;
    $("#bdSys").textContent = "· " + sys.name;
    $("#bdMacro").textContent = sys.macro_f1 != null ? (sys.macro_f1 * 100).toFixed(1) + "%" : "—";
    const bars = $("#bdBars");
    bars.innerHTML = "";
    Object.entries(sys.per_field).forEach(([k, m]) => {
      const f1 = (m.f1 || 0) * 100;
      const hue = 150 * (m.f1 || 0); // red→green by F1
      const row = document.createElement("div");
      row.className = "bar-row";
      row.innerHTML = `
        <span class="bar-label">${FIELD_LABELS[k] || k}</span>
        <span class="bar-track"><span class="bar-fill" style="width:${f1.toFixed(0)}%;background:hsl(${hue},70%,55%)"></span></span>
        <span class="bar-val">${f1.toFixed(0)}%</span>`;
      bars.appendChild(row);
    });
  }

  // ---------- init ----------
  initSamples();
  setEngine("ocr");
  loadLeaderboard();
})();
