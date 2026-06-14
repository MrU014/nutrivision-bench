/* ============================================================
   ocr.js — on-device OCR via Tesseract.js (WASM).
   Lazily creates a worker, reuses it across runs.
   ============================================================ */
(function (global) {
  "use strict";

  let workerPromise = null;

  async function getWorker(onProgress) {
    if (!workerPromise) {
      workerPromise = (async () => {
        // Tesseract v5 API
        const worker = await Tesseract.createWorker("eng", 1, {
          logger: (m) => {
            if (onProgress && m.status === "recognizing text") {
              onProgress(Math.round(m.progress * 100));
            }
          },
        });
        // PSM 4 = "single column of text of variable sizes" — best for the
        // mixed big-Calories + rows layout of a nutrition panel.
        await worker.setParameters({ tessedit_pageseg_mode: "4" });
        return worker;
      })();
    }
    return workerPromise;
  }

  // Upscale ~2x before OCR — Tesseract is much more accurate near ~300dpi,
  // and it makes unit glyphs ("g"/"mg") legible instead of digit-like.
  function upscale(dataUrl, factor) {
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const c = document.createElement("canvas");
        c.width = img.width * factor;
        c.height = img.height * factor;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#fff";
        ctx.fillRect(0, 0, c.width, c.height);
        ctx.drawImage(img, 0, 0, c.width, c.height);
        resolve(c.toDataURL("image/png"));
      };
      img.onerror = () => resolve(dataUrl);
      img.src = dataUrl;
    });
  }

  // Returns { text, ms }
  async function recognize(imageSource, onProgress) {
    const worker = await getWorker(onProgress);
    let src = imageSource;
    if (typeof imageSource === "string" && imageSource.startsWith("data:")) {
      src = await upscale(imageSource, 2);
    }
    const t0 = performance.now();
    const { data } = await worker.recognize(src);
    const ms = performance.now() - t0;
    return { text: data.text || "", ms };
  }

  global.NVOcr = { recognize };
})(typeof window !== "undefined" ? window : globalThis);
