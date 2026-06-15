/* ============================================================
   preprocess.js — document image preprocessing for OCR.

   Pipeline: upscale → grayscale → adaptive (Bradley–Roth) threshold.
   Adaptive thresholding compares each pixel to the mean of a local window
   (computed in O(1) via an integral image), so uneven lighting / shadows /
   gradients don't wash out text the way a single global threshold would.
   This is standard document-OCR preprocessing and materially lifts accuracy
   on real-world photos.
   ============================================================ */
(function (global) {
  "use strict";

  function binarize(dataUrl, scale, windowDiv, t) {
    scale = scale || 2;
    windowDiv = windowDiv || 16; // local window ≈ width / windowDiv
    t = (t == null) ? 0.15 : t;  // threshold slack
    return new Promise((resolve) => {
      const img = new Image();
      img.onload = () => {
        const w = Math.round(img.width * scale);
        const h = Math.round(img.height * scale);
        const c = document.createElement("canvas");
        c.width = w; c.height = h;
        const ctx = c.getContext("2d");
        ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);
        ctx.drawImage(img, 0, 0, w, h);
        const id = ctx.getImageData(0, 0, w, h);
        const d = id.data;

        // grayscale
        const gray = new Float32Array(w * h);
        for (let i = 0, p = 0; i < d.length; i += 4, p++) {
          gray[p] = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
        }
        // integral image (row-cumulative + column-cumulative)
        const W1 = w + 1;
        const integ = new Float64Array(W1 * (h + 1));
        for (let y = 1; y <= h; y++) {
          let rowsum = 0;
          for (let x = 1; x <= w; x++) {
            rowsum += gray[(y - 1) * w + (x - 1)];
            integ[y * W1 + x] = integ[(y - 1) * W1 + x] + rowsum;
          }
        }
        const s = Math.max(8, Math.floor(w / windowDiv));
        const half = s >> 1;
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const x1 = Math.max(0, x - half), y1 = Math.max(0, y - half);
            const x2 = Math.min(w - 1, x + half), y2 = Math.min(h - 1, y + half);
            const count = (x2 - x1 + 1) * (y2 - y1 + 1);
            const sum = integ[(y2 + 1) * W1 + (x2 + 1)] - integ[y1 * W1 + (x2 + 1)]
                      - integ[(y2 + 1) * W1 + x1] + integ[y1 * W1 + x1];
            const p = y * w + x;
            const val = (gray[p] * count <= sum * (1 - t)) ? 0 : 255;
            const di = p * 4;
            d[di] = d[di + 1] = d[di + 2] = val;
          }
        }
        ctx.putImageData(id, 0, 0);
        resolve(c.toDataURL("image/png"));
      };
      img.onerror = () => resolve(dataUrl);
      img.src = dataUrl;
    });
  }

  global.NVPreprocess = { binarize };
})(typeof window !== "undefined" ? window : globalThis);
