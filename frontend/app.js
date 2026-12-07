// Interfaz de la app: subir una imagen o usar la cámara web, elegir tarea y modelos, y ver rostros
// y expresiones. Sin dependencias externas. Los resultados de entrenamiento van en el informe y la
// presentación. La cámara usa la misma ruta /api/predict: envía un fotograma, espera la respuesta y
// recién entonces envía el siguiente (nunca hay más de una petición en curso).

const COLORS = {
  angry: "#e5484d", disgust: "#46a758", fear: "#8e4ec6", happy: "#f5a524",
  neutral: "#7d8794", sad: "#3e7bfa", surprise: "#f76b15",
};
const DETECTION_ONLY = "#4f46e5";
const MODE_TEXT = {
  fusion: "Fusión CNN + MLP", promedio: "Promedio CNN + MLP",
  cnn: "Solo CNN", mlp: "Solo MLP",
};
const MODE_SHORT = { fusion: "Fusión", promedio: "Promedio", cnn: "CNN", mlp: "MLP", "mlp+respaldo": "MLP + respaldo" };
const MODE_HINT = {
  fusion: "Combina lo aprendido por la CNN (textura) y la MLP (geometría) con una capa entrenada.",
  promedio: "Promedia las probabilidades de la CNN y la MLP con un peso elegido en validación.",
  cnn: "Usa solo los píxeles del rostro en gris (96 px).",
  mlp: "Usa solo los 478 puntos y 52 blendshapes de MediaPipe; si no los encuentra, usa la CNN.",
};
const TASK_HINT = {
  completo: "Detecta cada rostro y estima su expresión.",
  deteccion: "Solo dibuja las cajas de los rostros (evalúa el detector).",
  clasificacion: "Sin detector: la imagen completa se toma como un rostro. Útil para recortes de cara.",
};

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 1) => (v == null ? "—" : `${(v * 100).toFixed(d)} %`);
const num = (v, d = 3) => (v == null || Number.isNaN(Number(v)) ? "—" : Number(v).toFixed(d));
const prettyDetector = (n) => n.replace(/_face$/, "").replace(/^yolo/i, "YOLO");

const canvas = $("canvas");
const ctx = canvas.getContext("2d");
const state = {
  info: null, classesEs: {}, file: null, image: null, data: null,
  task: "completo", requestId: 0, debounce: null,
};

// Cámara web. Los fotogramas se procesan en memoria y no se guardan.
const CAM_MAX_SIDE = 640;     // lado mayor del fotograma que se envía a la API
const SMOOTH_TAU_MS = 400;    // constante de tiempo del suavizado: igual a cualquier velocidad de análisis
const TRACK_IOU = 0.3;        // solapamiento mínimo para considerar que es el mismo rostro
const INFO_EVERY_MS = 400;    // cada cuánto se refrescan las tarjetas durante el video
const cam = {
  on: false, stream: null, video: $("video"), frame: document.createElement("canvas"),
  raf: 0, tracks: [], nextTrack: 1, done: [], latency: null, api: null, lastInfo: 0, lastBlob: null,
};

// ================================================================== estado de los modelos
async function loadStatus() {
  const box = $("model-status");
  try {
    const info = await (await fetch("/api/models")).json();
    state.info = info;
    state.classesEs = info.classes_es;

    box.innerHTML = "";
    const badge = (text, ok, title) => {
      const b = document.createElement("span");
      b.className = "badge " + (ok ? "ok" : "missing");
      b.textContent = text;
      if (title) b.title = title;
      box.appendChild(b);
    };
    const det = Object.entries(info.models).filter(([k]) => k.startsWith("detector:"));
    const detOk = det.filter(([, st]) => st.loaded).map(([k]) => prettyDetector(k.split(":")[1]));
    badge(detOk.length ? `Detector: ${detOk.join(", ")}` : "Detector no disponible", detOk.length > 0,
      det.filter(([, st]) => !st.loaded).map(([k, st]) => `${k}: ${st.error}`).join("\n"));
    const clf = info.models.classifier;
    badge(clf && clf.loaded ? "Clasificador cargado" : "Clasificador pendiente", clf && clf.loaded,
      clf && !clf.loaded ? "Aún no hay modelos entrenados en models/ (se copian del HPC)" : "");
    if (info.models.mediapipe) {
      badge(info.models.mediapipe.loaded ? "MediaPipe" : "MediaPipe no disponible",
        info.models.mediapipe.loaded, info.models.mediapipe.error || "");
    }

    // detectores
    const detSel = $("detector");
    detSel.innerHTML = "";
    for (const d of info.detectors) {
      const m = info.metrics.detector && info.metrics.detector[d];
      const o = new Option(`${prettyDetector(d)}${m && m.map50 != null ? ` · mAP50 ${num(m.map50)}` : ""}`, d);
      detSel.appendChild(o);
    }
    if (info.default_detector) detSel.value = info.default_detector;

    // modos del clasificador
    const modeSel = $("mode");
    modeSel.innerHTML = "";
    for (const m of ["fusion", "promedio", "cnn", "mlp"].filter((x) => info.modes.includes(x))) {
      const met = info.metrics.classifier && info.metrics.classifier[m];
      modeSel.appendChild(new Option(`${MODE_TEXT[m]}${met ? ` · F1 ${num(met.macro_f1)}` : ""}`, m));
    }
    if (info.modes.includes(info.classifier_mode)) modeSel.value = info.classifier_mode;

    // tareas posibles según los modelos cargados
    const hasDet = info.detectors.length > 0;
    const hasClf = info.modes.length > 0;
    const allowed = { completo: hasDet && hasClf, deteccion: hasDet, clasificacion: hasClf };
    document.querySelectorAll("#task button").forEach((b) => {
      b.disabled = !allowed[b.dataset.value];
      b.title = b.disabled ? "Requiere un modelo que aún no está cargado" : "";
    });
    if (!allowed[state.task]) setTask(Object.keys(allowed).find((t) => allowed[t]) || "deteccion");

    const s = $("confidence");
    s.min = info.min_confidence;
    s.max = info.max_confidence;
    s.value = info.default_confidence;
    $("confidence-value").textContent = Number(s.value).toFixed(2);
    updateFields();
  } catch (err) {
    box.innerHTML = '<span class="badge missing">No se pudo consultar la API</span>';
  }
}

// ================================================================== configuración
function setTask(task) {
  state.task = task;
  document.querySelectorAll("#task button").forEach((b) => b.classList.toggle("active", b.dataset.value === task));
  updateFields();
}

function updateFields() {
  const t = state.task;
  $("detector-field").hidden = t === "clasificacion";
  $("confidence-field").hidden = t === "clasificacion";
  $("mode-field").hidden = t === "deteccion";
  $("show-compare").closest(".switch").hidden = t === "deteccion";
  $("smooth-switch").hidden = !cam.on || t === "deteccion";
  $("task-hint").textContent = TASK_HINT[t];
  $("mode-hint").textContent = MODE_HINT[$("mode").value] || "";
}

document.querySelectorAll("#task button").forEach((b) => b.addEventListener("click", () => {
  if (b.disabled || b.dataset.value === state.task) return;
  setTask(b.dataset.value);
  cam.tracks = [];
  reanalyze(0);
}));
$("detector").addEventListener("change", () => { cam.tracks = []; reanalyze(0); });
$("mode").addEventListener("change", () => { updateFields(); cam.tracks = []; reanalyze(0); });
$("confidence").addEventListener("input", () => {
  $("confidence-value").textContent = Number($("confidence").value).toFixed(2);
  reanalyze(250);
});
$("show-labels").addEventListener("change", () => state.data && !cam.on && render(state.data));
$("smooth").addEventListener("change", () => { cam.tracks = []; });
$("show-compare").addEventListener("change", () => state.data && renderFaces(state.data));

function reanalyze(delay) {
  if (cam.on || !state.file) return;   // con la cámara, el siguiente fotograma ya usa la nueva configuración
  clearTimeout(state.debounce);
  state.debounce = setTimeout(analyze, delay);
}

// ================================================================== carga de imagen
function setFile(file) {
  if (!file) return;
  if (cam.on) stopCamera();
  state.file = file;
  const img = new Image();
  img.onload = () => {
    state.image = img;
    state.data = null;
    drawImage();
    analyze();
  };
  img.onerror = () => showMessage("No se pudo abrir la imagen.", "error");
  img.src = URL.createObjectURL(file);
}

const drop = $("drop-zone");
$("file-input").addEventListener("change", (e) => setFile(e.target.files[0]));
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
// También se puede pegar una imagen con Ctrl+V.
document.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) setFile(item.getAsFile());
});

// ================================================================== predicción
function buildForm(image, name) {
  const form = new FormData();
  form.append("image", image, name);
  form.append("task", state.task);
  form.append("confidence", $("confidence").value);
  if (state.task !== "clasificacion") form.append("detector", $("detector").value);
  if (state.task !== "deteccion") form.append("mode", $("mode").value);
  return form;
}

async function analyze() {
  const myId = ++state.requestId;
  $("spinner").hidden = false;
  hideMessage();
  const form = buildForm(state.file, state.file.name || "imagen");
  try {
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (myId !== state.requestId) return; // llegó una respuesta más nueva
    if (!res.ok) {
      showMessage(typeof data.detail === "string" ? data.detail : "Error al analizar la imagen.", "error");
      return;
    }
    state.data = data;
    render(data);
  } catch (err) {
    if (myId === state.requestId) showMessage("No se pudo conectar con la API.", "error");
  } finally {
    if (myId === state.requestId) $("spinner").hidden = true;
  }
}

// ================================================================== dibujo
function drawImage() {
  canvas.width = state.image.naturalWidth;
  canvas.height = state.image.naturalHeight;
  ctx.drawImage(state.image, 0, 0);
  canvas.style.display = "block";
  $("placeholder").hidden = true;
  $("download").disabled = false;
}

const faceColor = (f) => (f.expression ? COLORS[f.expression] : DETECTION_ONLY);
const expressionName = (e) => state.classesEs[e] || e;

function render(data) {
  drawImage();
  drawOverlay(data);
  renderInfo(data);
}

// Cajas y etiquetas sobre lo que ya está dibujado en el canvas (imagen o fotograma de video).
function drawOverlay(data) {
  const sx = canvas.width / data.width;
  const sy = canvas.height / data.height;
  const line = Math.max(2, Math.round(Math.max(canvas.width, canvas.height) / 350));
  const font = Math.max(13, Math.round(Math.max(canvas.width, canvas.height) / 50));
  ctx.font = `600 ${font}px Inter, system-ui, sans-serif`;
  ctx.textBaseline = "middle";
  const showBoxes = data.task !== "clasificacion";
  data.faces.forEach((f, i) => {
    const [x1, y1, x2, y2] = f.box.map((v, k) => v * (k % 2 ? sy : sx));
    const color = faceColor(f);
    if (showBoxes) {
      ctx.lineWidth = line;
      ctx.strokeStyle = color;
      roundRect(x1, y1, x2 - x1, y2 - y1, line * 3);
      ctx.stroke();
    }
    if (!$("show-labels").checked) return;
    let text = `${i + 1}`;
    if (f.expression) text += ` · ${expressionName(f.expression)} ${(f.confidence * 100).toFixed(0)}%`;
    else if (f.detection_confidence != null) text += ` · rostro ${(f.detection_confidence * 100).toFixed(0)}%`;
    const pad = font * 0.45;
    const w = ctx.measureText(text).width + pad * 2;
    const h = font + pad * 1.4;
    const ty = showBoxes ? (y1 - h - line > 0 ? y1 - h - line : y1 + line) : pad;
    const tx = showBoxes ? Math.min(x1, canvas.width - w) : pad;
    ctx.fillStyle = color;
    roundRect(tx, ty, w, h, h / 3);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.fillText(text, tx + pad, ty + h / 2);
  });
}

// Resumen, tiempos y tarjetas de cada rostro.
function renderInfo(data) {
  const sum = $("summary");
  sum.innerHTML = "";
  const chip = (html) => { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = html; sum.appendChild(c); };
  if (data.task !== "clasificacion") chip(`${data.faces.length} rostro${data.faces.length === 1 ? "" : "s"}`);
  for (const [e, n] of Object.entries(data.summary || {})) {
    chip(`<i style="background:${COLORS[e]}"></i>${esc(expressionName(e))}${n > 1 || data.faces.length > 1 ? ` × ${n}` : ""}`);
  }
  if (data.faces.length === 0 && !cam.on) showMessage("No se detectó ningún rostro con este umbral. Pruebe a bajarlo.", "info");

  const t = data.timing_ms;
  const parts = [];
  if (data.detector) parts.push(`${prettyDetector(data.detector)} ${t.detection} ms`);
  if (data.mode) parts.push(`${MODE_SHORT[data.mode]} ${t.classification} ms`);
  if (cam.on) {
    const fps = cam.done.length > 1 ? (cam.done.length - 1) / ((cam.done.at(-1) - cam.done[0]) / 1000) : 0;
    $("timing").textContent = `Cámara · ${fps.toFixed(1)} fotogramas analizados/s · latencia ${Math.round(cam.latency)} ms ` +
      `(API ${Math.round(cam.api)} ms: ${parts.join(" · ")}) · ${data.width}×${data.height} px` +
      (data.mode && $("smooth").checked ? " · suavizado" : "");
  } else {
    $("timing").textContent = `${parts.join(" · ")} · total ${t.total} ms · ${data.width}×${data.height} px`;
  }
  renderFaces(data);
}

function roundRect(x, y, w, h, r) {
  ctx.beginPath();
  if (ctx.roundRect) ctx.roundRect(x, y, w, h, r);
  else ctx.rect(x, y, w, h);
}

function thumbnail(f, data) {
  const [x1, y1, x2, y2] = f.box;
  const src = cam.on ? cam.frame : state.image;
  const sx = (src.naturalWidth || src.width) / data.width;
  const sy = (src.naturalHeight || src.height) / data.height;
  const side = Math.max(x2 - x1, y2 - y1);
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;
  const c = document.createElement("canvas");
  c.width = c.height = 104;
  c.getContext("2d").drawImage(src, (cx - side / 2) * sx, (cy - side / 2) * sy, side * sx, side * sy, 0, 0, 104, 104);
  return c.toDataURL("image/jpeg", 0.85);
}

function renderFaces(data) {
  const list = $("faces");
  list.innerHTML = "";
  $("face-count").textContent = data.faces.length || "";
  if (!data.faces.length) {
    list.innerHTML = '<p class="empty">No hay rostros con este umbral.</p>';
    return;
  }
  data.faces.forEach((f, i) => {
    const card = document.createElement("div");
    card.className = "face-card";
    card.style.setProperty("--c", faceColor(f));
    const title = f.expression ? expressionName(f.expression) : "Rostro";
    const sub = f.expression ? `${pct(f.confidence)} de probabilidad` : "solo detección";
    const tags = [];
    if (f.detection_confidence != null) tags.push(`<span class="tag">detección ${pct(f.detection_confidence, 0)}</span>`);
    if (f.source) tags.push(`<span class="tag">${esc(MODE_SHORT[f.source] || f.source)}</span>`);
    if (f.landmarks_found === false) tags.push('<span class="tag warn" title="MediaPipe no encontró los puntos; se usó la CNN">sin puntos faciales</span>');
    if (f.source && data.mode && f.source !== data.mode) tags.push('<span class="tag warn">respaldo CNN</span>');
    if (f.smoothed) tags.push(`<span class="tag" title="Probabilidades promediadas en el tiempo (≈ ${SMOOTH_TAU_MS / 1000} s); rostro seguido en ${f.smoothed} fotogramas">suavizado</span>`);
    card.innerHTML = `
      <div class="face-head">
        <img class="face-thumb" src="${thumbnail(f, data)}" alt="Rostro ${i + 1}">
        <div><div class="face-title">${i + 1}. ${esc(title)}</div><div class="face-sub">${sub}</div></div>
      </div>
      <div class="tags">${tags.join("")}</div>`;
    if (f.probabilities) {
      Object.entries(f.probabilities).sort((a, b) => b[1] - a[1]).forEach(([cls, p], k) => {
        const row = document.createElement("div");
        row.className = "prob" + (k === 0 ? " top" : "");
        row.innerHTML = `<span>${esc(expressionName(cls))}</span>
          <div class="bar"><span style="width:${(p * 100).toFixed(1)}%;background:${COLORS[cls]}"></span></div>
          <span class="val">${(p * 100).toFixed(1)}%</span>`;
        card.appendChild(row);
      });
    }
    if ($("show-compare").checked && f.by_model) {
      const cmp = document.createElement("div");
      cmp.className = "compare";
      for (const m of ["fusion", "promedio", "cnn", "mlp"].filter((x) => f.by_model[x])) {
        const r = f.by_model[m];
        cmp.innerHTML += `<span class="m ${m === f.source ? "sel" : ""}">${MODE_SHORT[m]}</span>
          <span class="e"><i style="background:${COLORS[r.expression]}"></i>${esc(expressionName(r.expression))}</span>
          <span class="p">${pct(r.confidence, 0)}</span>`;
      }
      card.appendChild(cmp);
    }
    list.appendChild(card);
  });
}

$("download").addEventListener("click", () => {
  canvas.toBlob((blob) => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    const stamp = new Date().toISOString().slice(0, 19).replace(/[-:T]/g, "");
    a.download = cam.on ? `camara_${stamp}_analizada.png` : (state.file?.name || "imagen").replace(/\.[^.]+$/, "") + "_analizada.png";
    a.click();
  }, "image/png");
});

// ================================================================== cámara web
$("camera-btn").addEventListener("click", () => (cam.on ? stopCamera() : startCamera()));

async function startCamera() {
  hideMessage();
  if (!navigator.mediaDevices?.getUserMedia) {
    showMessage("Este navegador no permite usar la cámara (ábrala en http://127.0.0.1 o localhost).", "error");
    return;
  }
  try {
    cam.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
  } catch (err) {
    const why = err.name === "NotAllowedError" ? "se denegó el permiso" : err.name === "NotFoundError" ? "no se encontró ninguna cámara" : err.message;
    showMessage(`No se pudo abrir la cámara: ${why}.`, "error");
    return;
  }
  cam.video.srcObject = cam.stream;
  await cam.video.play();
  cam.on = true;
  cam.tracks = [];
  cam.done = [];
  cam.latency = cam.api = null;
  cam.lastBlob = null;
  state.data = null;
  ++state.requestId;                       // descarta una respuesta pendiente de una imagen
  $("spinner").hidden = true;
  $("camera-btn").classList.add("on");
  $("camera-label").textContent = "Detener cámara";
  $("download-label").textContent = "Capturar";
  $("live").hidden = false;
  $("placeholder").hidden = true;
  canvas.style.display = "block";
  $("download").disabled = false;
  updateFields();
  drawLoop();
  sendFrame();
}

function stopCamera() {
  cam.on = false;
  cancelAnimationFrame(cam.raf);
  cam.stream?.getTracks().forEach((t) => t.stop());
  cam.stream = null;
  cam.video.srcObject = null;
  $("camera-btn").classList.remove("on");
  $("camera-label").textContent = "Usar cámara web";
  $("download-label").textContent = "Descargar";
  $("live").hidden = true;
  updateFields();
  if (cam.lastBlob) {
    // El último fotograma queda como una imagen subida: se puede seguir cambiando modo o detector.
    setFile(new File([cam.lastBlob], "camara.jpg", { type: "image/jpeg" }));
  } else if (!state.image) {
    canvas.style.display = "none";
    $("placeholder").hidden = false;
    $("download").disabled = true;
  } else if (state.data) {
    render(state.data);
  }
}

// Fotograma espejado (como un espejo): lo que se ve, lo que se envía y lo que se descarga coinciden.
function drawMirrored(target, w, h) {
  const c = target.getContext("2d");
  c.save();
  c.translate(w, 0);
  c.scale(-1, 1);
  c.drawImage(cam.video, 0, 0, w, h);
  c.restore();
}

function drawLoop() {
  if (!cam.on) return;
  const w = cam.video.videoWidth, h = cam.video.videoHeight;
  if (w && h) {
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    drawMirrored(canvas, w, h);
    if (state.data) drawOverlay(state.data);
  }
  cam.raf = requestAnimationFrame(drawLoop);
}

async function sendFrame() {
  if (!cam.on) return;
  const vw = cam.video.videoWidth, vh = cam.video.videoHeight;
  if (!vw || !vh) { setTimeout(sendFrame, 100); return; }
  const k = Math.min(1, CAM_MAX_SIDE / Math.max(vw, vh));
  cam.frame.width = Math.round(vw * k);
  cam.frame.height = Math.round(vh * k);
  drawMirrored(cam.frame, cam.frame.width, cam.frame.height);
  const blob = await new Promise((r) => cam.frame.toBlob(r, "image/jpeg", 0.85));
  const myId = state.requestId;
  const t0 = performance.now();
  try {
    const res = await fetch("/api/predict", { method: "POST", body: buildForm(blob, "camara.jpg") });
    const data = await res.json();
    if (!cam.on || myId !== state.requestId) return;
    if (!res.ok) {
      showMessage(typeof data.detail === "string" ? data.detail : "Error al analizar el fotograma.", "error");
      setTimeout(sendFrame, 1000);
      return;
    }
    hideMessage();
    cam.lastBlob = blob;
    const now = performance.now();
    const ema = (old, v) => (old == null ? v : 0.8 * old + 0.2 * v);
    cam.latency = ema(cam.latency, now - t0);
    cam.api = ema(cam.api, data.timing_ms.total);
    cam.done.push(now);
    while (cam.done.length > 2 && now - cam.done[0] > 3000) cam.done.shift();
    state.data = smoothFaces(data, now);
    if (now - cam.lastInfo > INFO_EVERY_MS) { cam.lastInfo = now; renderInfo(state.data); }
  } catch (err) {
    if (cam.on) showMessage("No se pudo conectar con la API.", "error");
    await new Promise((r) => setTimeout(r, 1000));
  }
  sendFrame();
}

// ---------------------------------------------------------------- suavizado temporal
// Cada rostro se sigue entre fotogramas por solapamiento de cajas; sus probabilidades se promedian
// con las anteriores (media móvil exponencial con constante de tiempo SMOOTH_TAU_MS: el peso de la
// historia es exp(-Δt/τ), así que el efecto es el mismo a 5 o a 20 fotogramas por segundo) y la
// expresión mostrada es la de mayor promedio.
function iou(a, b, wa, ha, wb, hb) {
  const A = [a[0] / wa, a[1] / ha, a[2] / wa, a[3] / ha], B = [b[0] / wb, b[1] / hb, b[2] / wb, b[3] / hb];
  const iw = Math.max(0, Math.min(A[2], B[2]) - Math.max(A[0], B[0]));
  const ih = Math.max(0, Math.min(A[3], B[3]) - Math.max(A[1], B[1]));
  const inter = iw * ih;
  const area = (r) => (r[2] - r[0]) * (r[3] - r[1]);
  return inter / (area(A) + area(B) - inter || 1);
}

function smoothFaces(data, now) {
  if (!$("smooth").checked || data.task === "deteccion") { cam.tracks = []; return data; }
  const prev = cam.tracks;
  const used = new Set();
  const tracks = [];
  const faces = data.faces.map((f) => {
    if (!f.probabilities) return f;
    let best = null, bestIou = TRACK_IOU;
    prev.forEach((t, k) => {
      if (used.has(k)) return;
      const v = data.task === "clasificacion" ? 1 : iou(f.box, t.box, data.width, data.height, t.w, t.h);
      if (v >= bestIou) { best = k; bestIou = v; }
    });
    let probs = { ...f.probabilities }, n = 1, id = cam.nextTrack++;
    if (best != null) {
      used.add(best);
      const t = prev[best];
      const keep = Math.exp(-(now - t.time) / SMOOTH_TAU_MS);   // peso de la historia según el tiempo transcurrido
      for (const c of Object.keys(probs)) probs[c] = keep * (t.probs[c] ?? 0) + (1 - keep) * probs[c];
      n = t.n + 1;
      id = t.id;
    }
    tracks.push({ id, box: f.box, w: data.width, h: data.height, probs, n, time: now });
    const [expression, confidence] = Object.entries(probs).sort((a, b) => b[1] - a[1])[0];
    return { ...f, probabilities: probs, expression, confidence, smoothed: n > 1 ? n : 0 };
  });
  cam.tracks = tracks;
  const summary = {};
  faces.forEach((f) => { if (f.expression) summary[f.expression] = (summary[f.expression] || 0) + 1; });
  return { ...data, faces, summary };
}

// ================================================================== mensajes
function showMessage(text, kind) {
  const m = $("message");
  m.hidden = false;
  m.className = `message ${kind}`;
  m.textContent = text;
}
function hideMessage() { $("message").hidden = true; }

setTask("completo");
loadStatus();
