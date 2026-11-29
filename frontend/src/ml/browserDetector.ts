import * as ort from "onnxruntime-web";

const IMG_SIZE = 512;
const MODEL_URL = "/models/rbc_detector.onnx";

let cachedSession: ort.InferenceSession | null = null;
let cachedProvider = "wasm";

export async function detectBrowserGpuSupport(): Promise<{
  webgpu: boolean;
  webgl: boolean;
  label: string;
}> {
  let webgpu = false;
  try {
    const nav = navigator as Navigator & { gpu?: { requestAdapter: () => Promise<unknown> } };
    if (nav.gpu) {
      const adapter = await nav.gpu.requestAdapter();
      webgpu = Boolean(adapter);
    }
  } catch {
    webgpu = false;
  }

  let webgl = false;
  try {
    const c = document.createElement("canvas");
    webgl = Boolean(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    webgl = false;
  }

  const label = webgpu ? "WebGPU Ready" : webgl ? "WebGL Ready" : "WASM Ready";
  return { webgpu, webgl, label };
}

async function getSession(): Promise<{ session: ort.InferenceSession; provider: string }> {
  if (cachedSession) {
    return { session: cachedSession, provider: cachedProvider };
  }

  // Try WebGPU first (uses user's NVIDIA/AMD/Intel/Apple GPU directly in browser!), then WebGL, then WASM
  const providersToTry: ("webgpu" | "webgl" | "wasm")[] = ["webgpu", "webgl", "wasm"];
  for (const ep of providersToTry) {
    try {
      const sess = await ort.InferenceSession.create(MODEL_URL, {
        executionProviders: [ep],
        graphOptimizationLevel: "all",
      });
      cachedSession = sess;
      cachedProvider = ep;
      return { session: sess, provider: ep };
    } catch {
      // Fall through to next provider
    }
  }
  throw new Error("Could not initialize Browser ONNX Runtime");
}

function loadImage(url: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Failed to load field image for Browser GPU"));
    img.src = url;
  });
}

export interface BrowserRBCDetection {
  cx: number;
  cy: number;
  r: number;
}

export async function runBrowserRbcDetector(
  imageUrl: string,
  fov?: { cx: number; cy: number; r: number } | null
): Promise<{ detections: BrowserRBCDetection[]; provider: string; timeMs: number }> {
  const t0 = performance.now();
  const [img, { session, provider }] = await Promise.all([loadImage(imageUrl), getSession()]);

  const fullW = img.naturalWidth;
  const fullH = img.naturalHeight;
  let x1 = 0;
  let y1 = 0;
  let x2 = fullW;
  let y2 = fullH;
  if (fov) {
    const rPx = fov.r * Math.min(fullW, fullH);
    x1 = Math.max(0, Math.floor(fov.cx * fullW - rPx));
    y1 = Math.max(0, Math.floor(fov.cy * fullH - rPx));
    x2 = Math.min(fullW, Math.floor(fov.cx * fullW + rPx));
    y2 = Math.min(fullH, Math.floor(fov.cy * fullH + rPx));
  }
  const cw = Math.max(1, x2 - x1);
  const ch = Math.max(1, y2 - y1);

  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D context unavailable");
  ctx.drawImage(img, x1, y1, cw, ch, 0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);

  // Match OpenCV BGR2GRAY luminance (0.299 R + 0.587 G + 0.114 B) normalized to [0, 1]
  const inputData = new Float32Array(IMG_SIZE * IMG_SIZE);
  for (let i = 0, j = 0; i < inputData.length; i++, j += 4) {
    inputData[i] = (0.299 * data[j] + 0.587 * data[j + 1] + 0.114 * data[j + 2]) / 255.0;
  }

  const tensor = new ort.Tensor("float32", inputData, [1, 1, IMG_SIZE, IMG_SIZE]);
  const results = await session.run({ input: tensor });
  const out = results.output.data as Float32Array;
  const planeSize = IMG_SIZE * IMG_SIZE;
  const heat = out.subarray(0, planeSize);
  const mask = out.subarray(planeSize, planeSize * 2);

  // Fast local-maxima peak extraction on 512x512 heatmap (radius = 3 -> 7x7 window)
  const candidates: { px: number; py: number; score: number }[] = [];
  for (let py = 3; py < IMG_SIZE - 3; py++) {
    const rowOff = py * IMG_SIZE;
    for (let px = 3; px < IMG_SIZE - 3; px++) {
      const val = heat[rowOff + px];
      if (val < 0.32) continue;
      let isMax = true;
      for (let dy = -3; dy <= 3 && isMax; dy++) {
        const nRow = (py + dy) * IMG_SIZE;
        for (let dx = -3; dx <= 3; dx++) {
          if (dx === 0 && dy === 0) continue;
          if (heat[nRow + px + dx] > val) {
            isMax = false;
            break;
          }
        }
      }
      if (isMax) {
        candidates.push({ px, py, score: val });
      }
    }
  }

  candidates.sort((a, b) => b.score - a.score);

  const fovCx = fov ? fov.cx * fullW : fullW / 2;
  const fovCy = fov ? fov.cy * fullH : fullH / 2;
  const fovR = fov ? fov.r * Math.min(fullW, fullH) : Math.min(fullW, fullH) * 0.49;

  const sx = cw / IMG_SIZE;
  const sy = ch / IMG_SIZE;
  const scaleR = (sx + sy) / 2;

  const kept: BrowserRBCDetection[] = [];
  for (const c of candidates) {
    const cxFull = x1 + (c.px + 0.5) * sx;
    const cyFull = y1 + (c.py + 0.5) * sy;
    if (Math.hypot(cxFull - fovCx, cyFull - fovCy) > fovR * 0.98) continue;

    // Estimate local radius from mask along 4 cardinal rays
    let rSum = 0;
    const dirs = [
      [1, 0],
      [-1, 0],
      [0, 1],
      [0, -1],
    ];
    for (const [dx, dy] of dirs) {
      let step = 1;
      while (step < 14) {
        const nx = c.px + dx * step;
        const ny = c.py + dy * step;
        if (nx < 0 || ny < 0 || nx >= IMG_SIZE || ny >= IMG_SIZE) break;
        if (mask[ny * IMG_SIZE + nx] < 0.45) break;
        step++;
      }
      rSum += step;
    }
    const r512 = Math.max(2.5, (rSum / 4) * 1.15);
    const rFull = Math.max(6.0, Math.min(26.0, r512 * scaleR));

    let overlap = false;
    for (const k of kept) {
      if (Math.hypot(cxFull - k.cx, cyFull - k.cy) < Math.max(8.0, Math.min(rFull, k.r) * 1.25)) {
        overlap = true;
        break;
      }
    }
    if (!overlap) {
      kept.push({ cx: cxFull, cy: cyFull, r: rFull });
    }
  }

  return {
    detections: kept,
    provider,
    timeMs: Math.round(performance.now() - t0),
  };
}
