<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Profundidad Video (Depth Anything V2 Small, WebGPU)</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 0; padding: 20px; background: #f4f4f6; color: #222; }
  h1 { font-size: 1.3rem; margin: 0 0 12px; }
  #status { margin: 10px 0; font-size: .9rem; color: #555; }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin: 10px 0; }
  .video-info { background: #e3e3ea; padding: 10px; border-radius: 8px; margin: 10px 0; font-size: 0.9rem; display: none; }
  .video-info span { font-weight: bold; color: #4f46e5; }
  button { padding: 8px 14px; border: 0; border-radius: 6px; background: #e3e3ea; cursor: pointer; font-size: .9rem; }
  button:hover:not(:disabled) { background: #d4d4e0; }
  button.active { background: #4f46e5; color: #fff; }
  button:disabled { opacity: .5; cursor: default; }
  #sliderBox { display: none; align-items: center; gap: 8px; font-size: .9rem; }
  #sliderBox.on { display: flex; }
  #stage { background: #fff; padding: 10px; border-radius: 10px; display: inline-block; max-width: 100%; box-sizing: border-box; }
  canvas {
    max-width: 100%; height: auto; display: block; border-radius: 6px;
    background-color: #fff;
    background-image: linear-gradient(45deg, #ccc 25%, transparent 25%, transparent 75%, #ccc 75%), linear-gradient(45deg, #ccc 25%, transparent 25%, transparent 75%, #ccc 75%);
    background-size: 20px 20px; background-position: 0 0, 10px 10px;
  }
  #progressContainer { display: none; margin: 10px 0; }
  #progressBar { width: 100%; height: 8px; background: #ddd; border-radius: 4px; overflow: hidden; }
  #progressFill { height: 100%; background: #4f46e5; width: 0%; transition: width 0.2s; }
  #frameScrubber { width: 100%; margin-top: 10px; display: none; }
</style>
</head>
<body>
<h1>Profundidad en Video (Depth Anything V2 Small, WebGPU)</h1>
<input type="file" id="file" accept="video/webm,video/mp4" disabled>
<div id="status">Iniciando…</div>

<div id="videoInfo" class="video-info">
  Duración: <span id="infoDur">0</span>s | 
  FPS Input: <span id="infoFpsIn">?</span> | 
  FPS Salida: <span id="infoFpsOut">25</span> | 
  Frames a procesar: <span id="infoFrames">0</span>
  <button id="bProcess" style="margin-left: 15px; background: #4f46e5; color: white;" disabled>▶ Procesar Video</button>
</div>

<div id="progressContainer">
  <div id="progressBar"><div id="progressFill"></div></div>
  <div style="text-align: center; font-size: 0.85rem; margin-top: 4px; color: #666;" id="progressText">0%</div>
</div>

<div class="bar">
  <button id="bOrig" disabled>Original</button>
  <button id="bDepth" disabled>Profundidad</button>
  <button id="bCut" disabled>Recorte por profundidad</button>
  <button id="bDl" disabled>Descargar Frame PNG</button>
  <label id="sliderBox">Umbral
    <input type="range" id="thr" min="0" max="100" value="40">
    <span id="thrVal">40</span>
  </label>
</div>

<input type="range" id="frameScrubber" min="0" max="0" value="0" step="1">
<div id="stage"><canvas id="canvas" width="400" height="300"></canvas></div>

<!-- Video oculto para extracción de frames nativa y eficiente -->
<video id="hiddenVideo" style="display: none;" muted playsinline preload="auto"></video>

<script type="module">
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.mjs';

const MODEL_URL = 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx';
const CACHE_NAME = 'modelos-onnx';
const OUTPUT_FPS = 25; // 🎯 FPS DE SALIDA CONFIGURABLE (El modelo solo procesará esta cantidad por segundo)

ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';

const $ = id => document.getElementById(id);
const canvas = $('canvas'), ctx = canvas.getContext('2d');
const statusEl = $('status');
const btns = { orig: $('bOrig'), depth: $('bDepth'), cut: $('bCut') };
const SIZE = 518;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const SOFT = 0.08;

let session, mode = 'orig';
let depth = null, dW = SIZE, dH = SIZE;
let depthView = null, cutout = null;

// Variables de video
let videoFile = null;
let videoEl = $('hiddenVideo');
let inputFps = 30; // Fallback por defecto
let videoDuration = 0;
let totalFramesToProcess = 0;
let processedFrames = []; // Almacena { bitmap, depthView, cutout }

// --- 1. LECTOR MINIMALISTA DE FPS PARA WEBM (EBML) ---
// Extrae el FPS real de la cabecera sin librerías pesadas
async function getInputFps(file) {
  try {
    const buffer = await file.slice(0, 4096).arrayBuffer(); // Leer primeros 4KB
    const view = new DataView(buffer);
    // Buscar el ID del elemento FrameRate en EBML: 0x23 0x83 0xE3
    for (let i = 0; i < buffer.byteLength - 3; i++) {
      if (view.getUint8(i) === 0x23 && view.getUint8(i+1) === 0x83 && view.getUint8(i+2) === 0xE3) {
        // El siguiente byte es el tamaño VINT del dato
        const firstByte = view.getUint8(i + 3);
        let length = 0, value = firstByte;
        for (let j = 7; j >= 0; j--) {
          if ((firstByte >> j) & 1) { length = 8 - j; value = firstByte & ((1 << j) - 1); break; }
        }
        const dataOffset = i + 3 + length;
        if (value === 4) return view.getFloat32(dataOffset);
        if (value === 8) return view.getFloat64(dataOffset);
      }
    }
  } catch (e) { console.warn('No se pudo leer FPS del WebM, usando fallback', e); }
  return null;
}

// --- 2. CARGA DEL MODELO (Separación de Pipeline) ---
async function fetchModel(url) {
  try {
    const cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(url);
    if (hit) { statusEl.textContent = 'Modelo en caché…'; return new Uint8Array(await hit.arrayBuffer()); }
  } catch {}
  const res = await fetch(url);
  const total = +res.headers.get('content-length') || 0;
  const reader = res.body.getReader();
  const chunks = []; let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value); got += value.length;
    statusEl.textContent = total ? `Descargando modelo… ${Math.round(got / total * 100)}%` : `Descargando… ${(got / 1048576).toFixed(1)} MB`;
  }
  const blob = new Blob(chunks);
  try { (await caches.open(CACHE_NAME)).put(url, new Response(blob)); } catch {}
  return new Uint8Array(await blob.arrayBuffer());
}

async function loadModel() {
  if (!navigator.gpu || !(await navigator.gpu.requestAdapter())) {
    statusEl.textContent = 'WebGPU no disponible. Revisa chrome://gpu';
    return;
  }
  try {
    const bytes = await fetchModel(MODEL_URL);
    statusEl.textContent = 'Inicializando WebGPU…';
    session = await ort.InferenceSession.create(bytes, { executionProviders: ['webgpu'] });
    
    statusEl.textContent = 'Preparando pipelines (warmup)…';
    const t0 = performance.now();
    const res = await session.run({
      [session.inputNames[0]]: new ort.Tensor('float32', new Float32Array(3 * SIZE * SIZE), [1, 3, SIZE, SIZE]),
    });
    await res[session.outputNames[0]].getData();
    statusEl.textContent = `Modelo listo en ${((performance.now() - t0) / 1000).toFixed(1)}s. Sube un video.`;
    $('file').disabled = false;
  } catch (e) {
    console.error(e);
    statusEl.textContent = 'Error cargando el modelo: ' + e.message;
  }
}

// --- 3. PROCESAMIENTO DE IA ---
function preprocess(source) {
  const c = document.createElement('canvas');
  c.width = c.height = SIZE;
  const cx = c.getContext('2d');
  cx.drawImage(source, 0, 0, SIZE, SIZE);
  const px = cx.getImageData(0, 0, SIZE, SIZE).data;
  const n = SIZE * SIZE, out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++)
    for (let ch = 0; ch < 3; ch++)
      out[ch * n + i] = (px[i * 4 + ch] / 255 - MEAN[ch]) / STD[ch];
  return new ort.Tensor('float32', out, [1, 3, SIZE, SIZE]);
}

function half2float(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h & 0x7C00) >> 10, f = h & 0x03FF;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 0x1F) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

async function estimateDepth(sourceBitmap) {
  const res = await session.run({ [session.inputNames[0]]: preprocess(sourceBitmap) });
  const t = res[session.outputNames[0]];
  const raw = await t.getData();
  const d = raw instanceof Uint16Array ? Float32Array.from(raw, half2float) : raw;
  dH = t.dims[t.dims.length - 2];
  dW = t.dims[t.dims.length - 1];
  let min = Infinity, max = -Infinity;
  for (const v of d) { if (v < min) min = v; if (v > max) max = v; }
  depth = new Float32Array(d.length);
  for (let i = 0; i < d.length; i++) depth[i] = (d[i] - min) / (max - min || 1);
}

function scaleToOriginal(fillPixel, origWidth, origHeight) {
  const small = document.createElement('canvas');
  small.width = dW; small.height = dH;
  const sctx = small.getContext('2d');
  const id = sctx.createImageData(dW, dH);
  for (let i = 0; i < depth.length; i++) id.data.set(fillPixel(depth[i]), i * 4);
  sctx.putImageData(id, 0, 0);
  const big = document.createElement('canvas');
  big.width = origWidth; big.height = origHeight;
  const bctx = big.getContext('2d');
  bctx.imageSmoothingEnabled = true;
  bctx.imageSmoothingQuality = 'high';
  bctx.drawImage(small, 0, 0, big.width, big.height);
  return big;
}

// --- 4. EXTRACCIÓN DE FRAMES EFICIENTE (Saltando frames innecesarios) ---
async function getFrameAtTime(timeInSeconds) {
  return new Promise((resolve) => {
    const onSeeked = () => {
      videoEl.removeEventListener('seeked', onSeeked);
      const canvas = new OffscreenCanvas(videoEl.videoWidth, videoEl.videoHeight);
      const ctx = canvas.getContext('2d');
      ctx.drawImage(videoEl, 0, 0);
      canvas.transferToImageBitmap().then(resolve).catch(() => resolve(null));
    };
    videoEl.addEventListener('seeked', onSeeked, { once: true });
    videoEl.currentTime = timeInSeconds;
  });
}

// --- 5. FLUJO DE TRABAJO DE VIDEO ---
$('file').addEventListener('change', async (e) => {
  videoFile = e.target.files[0];
  if (!videoFile || !session) return;

  statusEl.textContent = 'Analizando metadatos del video…';
  const url = URL.createObjectURL(videoFile);
  videoEl.src = url;
  
  await new Promise(r => { videoEl.onloadedmetadata = r; });
  
  videoDuration = videoEl.duration;
  inputFps = await getInputFps(videoFile) || 30; // Fallback a 30 si no se puede leer
  totalFramesToProcess = Math.ceil(videoDuration * OUTPUT_FPS);

  $('infoDur').textContent = videoDuration.toFixed(1);
  $('infoFpsIn').textContent = inputFps.toFixed(1);
  $('infoFpsOut').textContent = OUTPUT_FPS;
  $('infoFrames').textContent = totalFramesToProcess;
  $('videoInfo').style.display = 'block';
  $('bProcess').disabled = false;
  statusEl.textContent = `Video cargado. Listo para procesar a ${OUTPUT_FPS} FPS (se omitirán frames intermedios del input).`;
});

$('bProcess').onclick = async () => {
  $('bProcess').disabled = true;
  $('progressContainer').style.display = 'block';
  
  // Limpiar memoria anterior
  processedFrames.forEach(f => { if(f.bitmap) f.bitmap.close(); });
  processedFrames = [];

  const width = videoEl.videoWidth;
  const height = videoEl.videoHeight;
  canvas.width = width; canvas.height = height;

  for (let i = 0; i < totalFramesToProcess; i++) {
    const time = i / OUTPUT_FPS; // 🎯 Aquí está la magia: solo muestreamos a OUTPUT_FPS
    
    // Actualizar progreso
    const pct = Math.round((i / totalFramesToProcess) * 100);
    $('progressFill').style.width = pct + '%';
    $('progressText').textContent = `Procesando frame ${i+1}/${totalFramesToProcess} (${pct}%) - Tiempo: ${time.toFixed(2)}s`;

    // 1. Obtener frame (el navegador salta directamente, sin decodificar los intermedios)
    const bitmap = await getFrameAtTime(time);
    if (!bitmap) continue;

    // 2. Ejecutar IA
    await estimateDepth(bitmap);
    
    // 3. Generar vistas
    const dView = scaleToOriginal(v => { const g = Math.round(v * 255); return [g, g, g, 255]; }, width, height);
    
    // Guardar en memoria (Nota: para videos muy largos, aquí se podría guardar como Blob en IndexedDB)
    processedFrames.push({ bitmap, depthView: dView, time });

    // Mostrar preview del progreso
    ctx.drawImage(dView, 0, 0, canvas.width, canvas.height);
    
    // Liberar memoria del bitmap de entrada inmediatamente
    bitmap.close();
  }

  $('progressContainer').style.display = 'none';
  statusEl.textContent = `¡Procesamiento completo! ${totalFramesToProcess} frames generados a ${OUTPUT_FPS} FPS.`;
  
  // Habilitar controles
  [...Object.values(btns), $('bDl')].forEach(b => b.disabled = false);
  $('frameScrubber').max = totalFramesToProcess - 1;
  $('frameScrubber').style.display = 'block';
  $('frameScrubber').value = 0;
  
  showFrame(0, 'depth');
};

// --- 6. INTERFAZ Y VISUALIZACIÓN ---
function showFrame(index, m) {
  if (!processedFrames[index]) return;
  mode = m;
  const frame = processedFrames[index];
  const src = m === 'orig' ? frame.bitmap : m === 'depth' ? frame.depthView : frame.cutout;
  
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(src, 0, 0, canvas.width, canvas.height);
  
  for (const k in btns) btns[k].classList.toggle('active', k === m);
  $('sliderBox').classList.toggle('on', m === 'cut');
}

$('frameScrubber').addEventListener('input', (e) => {
  showFrame(parseInt(e.target.value), mode);
});

btns.orig.onclick = () => showFrame(parseInt($('frameScrubber').value), 'orig');
btns.depth.onclick = () => showFrame(parseInt($('frameScrubber').value), 'depth');
btns.cut.onclick = () => {
  const idx = parseInt($('frameScrubber').value);
  const frame = processedFrames[idx];
  const t = $('thr').value / 100;
  const alphaMap = scaleToOriginal(v => {
    const a = Math.min(1, Math.max(0, (v - t) / SOFT + 0.5));
    return [255, 255, 255, Math.round(a * 255)];
  }, videoEl.videoWidth, videoEl.videoHeight);
  
  cutout = document.createElement('canvas');
  cutout.width = videoEl.videoWidth; cutout.height = videoEl.videoHeight;
  const cctx = cutout.getContext('2d');
  cctx.drawImage(frame.bitmap, 0, 0);
  cctx.globalCompositeOperation = 'destination-in';
  cctx.drawImage(alphaMap, 0, 0);
  frame.cutout = cutout; // Cachear
  showFrame(idx, 'cut');
};

$('thr').addEventListener('input', e => {
  $('thrVal').textContent = e.target.value;
  if (mode === 'cut') {
    // Forzar reconstrucción del frame actual
    const idx = parseInt($('frameScrubber').value);
    processedFrames[idx].cutout = null; // Invalidar caché
    btns.cut.click();
  }
});

$('bDl').onclick = () => {
  const idx = parseInt($('frameScrubber').value);
  const frame = processedFrames[idx];
  const src = mode === 'depth' ? frame.depthView : (frame.cutout || frame.bitmap);
  src.toBlob(b => {
    const a = document.createElement('a');
    a.href = URL.createObjectURL(b);
    a.download = `frame_${idx}_${mode}.png`;
    a.click();
  }, 'image/png');
};

loadModel();
</script>
</body>
</html>
