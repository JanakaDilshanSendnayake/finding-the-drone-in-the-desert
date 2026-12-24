// Full-resolution photo viewer: wheel or pinch zooms, drag pans, arrow keys step.
const A = window.ASSETS, $ = (id) => document.getElementById(id);
const dialog = $("viewer"), canvas = $("canvas"), ctx = canvas.getContext("2d");
let entries = [], at = 0, describe, item = null, spot = null;
let image = null, sharp = false, layer = null, turn = 0;
let scale = 1, ox = 0, oy = 0;
const pointers = new Map();

function draw() {
  const ratio = devicePixelRatio || 1;
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
  if (!item) return;
  const box = [ox, oy, item.width * scale, item.height * scale];
  if (image) { ctx.imageSmoothingEnabled = scale < 2; ctx.drawImage(image, ...box); }
  if (layer) { ctx.imageSmoothingEnabled = false; ctx.globalAlpha = Number($("v-fade").value); ctx.drawImage(layer, ...box); ctx.globalAlpha = 1; }
  if (spot) {
    const pad = Math.max(8, 30 * scale);
    ctx.lineWidth = 2; ctx.strokeStyle = "#ffdd00";
    ctx.strokeRect(ox + spot[0] * scale - pad, oy + spot[1] * scale - pad, spot[2] * scale + 2 * pad, spot[3] * scale + 2 * pad);
  }
  $("v-title").textContent = `${item.name} · ${Math.round(scale * 100)}%${sharp ? "" : " · loading full resolution…"}`;
}
const centre = (x, y, s) => { scale = s; ox = canvas.clientWidth / 2 - x * s; oy = canvas.clientHeight / 2 - y * s; draw(); };
const fit = () => centre(item.width / 2, item.height / 2, Math.min(canvas.clientWidth / item.width, canvas.clientHeight / item.height));
const toSpot = () => spot && centre(spot[0] + spot[2] / 2, spot[1] + spot[3] / 2, 2);
function zoom(factor, px = canvas.clientWidth / 2, py = canvas.clientHeight / 2) {
  const next = Math.min(16, Math.max(0.05, scale * factor));
  ox = px - ((px - ox) * next) / scale; oy = py - ((py - oy) * next) / scale; scale = next; draw();
}
const resize = () => { const r = devicePixelRatio || 1; canvas.width = canvas.clientWidth * r; canvas.height = canvas.clientHeight * r; };

/** Loads a picture, ignoring it if another photo has been opened since. */
function fetchImage(src, done, failed) {
  const mine = turn, img = new Image();
  img.onload = () => { if (mine === turn) done(img); };
  img.onerror = () => { if (mine === turn && failed) failed(); };
  img.src = src;
}
function showLayer() {
  layer = null; draw();
  const kind = $("v-heat").value, wanted = kind + item.key;
  if (kind && !item.thermal) fetchImage(`${A}heat/${kind}/${item.key}.webp`, (img) => { if (wanted === $("v-heat").value + item.key) { layer = img; draw(); } });
}
function show(p, mark) {
  turn += 1; item = p; spot = mark ?? null; image = layer = null; sharp = false;
  $("v-heat-label").hidden = p.thermal; $("v-spot").hidden = !spot;
  $("v-twin").hidden = p.twin === null && !p.thermal; $("v-twin").textContent = p.thermal ? "Colour" : "Thermal";
  $("v-facts").textContent = [p.capture, p.facts].filter(Boolean).join(" · ");
  $("v-prev").disabled = at <= 0; $("v-next").disabled = at >= entries.length - 1;
  fit();
  fetchImage(`${A}thumbs/${p.key}.webp`, (img) => { if (!sharp) { image = img; draw(); } });
  fetchImage(`${A}photos/${p.key}.webp`, (img) => { image = img; sharp = true; draw(); }, () => { $("v-title").textContent = `${p.name} · the full photo couldn't be loaded`; });
  showLayer();
}
const step = (by) => { if (entries[at + by]) { at += by; show(describe(entries[at].n), entries[at].spot); if (spot && entries[at].spot[2] === 16) toSpot(); } };

/** entries: [{n, spot?}]; describe turns a photo number into its details. */
export function openViewer(list, index, describePhoto) {
  entries = list; at = index; describe = describePhoto;
  dialog.showModal(); document.documentElement.style.overflow = "hidden";
  resize(); step(0); canvas.focus({ preventScroll: true });
}

$("v-prev").onclick = () => step(-1); $("v-next").onclick = () => step(1);
$("v-in").onclick = () => zoom(1.5); $("v-out").onclick = () => zoom(1 / 1.5);
$("v-fit").onclick = fit; $("v-spot").onclick = toSpot; $("v-close").onclick = () => dialog.close();
$("v-heat").onchange = showLayer; $("v-fade").oninput = draw;
$("v-twin").onclick = () => { if (item.thermal || item.twin === null) step(0); else { const t = describe(item.twin); show(t, null); } };
dialog.addEventListener("close", () => { turn += 1; item = image = layer = null; pointers.clear(); document.documentElement.style.overflow = ""; });
dialog.addEventListener("keydown", (e) => {
  if (e.target.matches("select, input")) return;
  if (e.key === "ArrowLeft") step(-1); else if (e.key === "ArrowRight") step(1);
});
canvas.addEventListener("wheel", (e) => { e.preventDefault(); zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY); }, { passive: false });
canvas.addEventListener("pointerdown", (e) => { pointers.set(e.pointerId, [e.offsetX, e.offsetY]); canvas.setPointerCapture(e.pointerId); });
canvas.addEventListener("pointermove", (e) => {
  const old = pointers.get(e.pointerId);
  if (!old) return;
  const now = [e.offsetX, e.offsetY], other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
  pointers.set(e.pointerId, now);
  if (other) zoom(Math.hypot(now[0] - other[0], now[1] - other[1]) / Math.max(1, Math.hypot(old[0] - other[0], old[1] - other[1])), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
  else { ox += now[0] - old[0]; oy += now[1] - old[1]; draw(); }
});
for (const t of ["pointerup", "pointercancel"]) canvas.addEventListener(t, (e) => pointers.delete(e.pointerId));
new ResizeObserver(() => { if (item) { resize(); draw(); } }).observe(canvas);
