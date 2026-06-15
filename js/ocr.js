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

  // Returns { text, ms }. Preprocessing (upscale + adaptive binarization) is
  // included in the timing, since it's part of the real on-device pipeline.
  async function recognize(imageSource, onProgress) {
    const worker = await getWorker(onProgress);
    const t0 = performance.now();
    let src = imageSource;
    if (typeof imageSource === "string" && imageSource.startsWith("data:") && global.NVPreprocess) {
      src = await global.NVPreprocess.binarize(imageSource, 2);
    }
    const { data } = await worker.recognize(src);
    const ms = performance.now() - t0;
    return { text: data.text || "", ms };
  }

  global.NVOcr = { recognize };
})(typeof window !== "undefined" ? window : globalThis);
