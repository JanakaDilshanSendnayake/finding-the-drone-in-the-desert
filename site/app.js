import { openViewer } from "./viewer.js";
import { embedText } from "./words.js";

const A = window.ASSETS;
const $ = (id) => document.getElementById(id);
const make = (tag, cls = "", text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
};
const num = (n) => n.toLocaleString("en");
const problem = (text) => { $("problem").textContent = text; $("problem").hidden = false; };
const load = async (name) => {
  const r = await fetch(A + name);
  if (!r.ok) throw new Error(`${name}: ${r.status}`);
  return r;
};

const METHODS = {
  both: ["Classifier + CLIP", "Multiplies the two ranks, so a close-up has to do well on both"],
  words: ["CLIP", "Sorts the classifier's 6,000 best finds by how well they fit a description"],
  classifier: ["Classifier", "Trained on ten fake planes pasted onto desert, then on its own mistakes"],
  anomaly: ["Anomaly search", "Looks for whatever is least like the rest of the desert"],
};

let photos, bench, lists;

/** A photo in the form the viewer needs. */
export const photo = (n) => ({
  n, name: photos.id[n], key: `${photos.splits[photos.split[n]]}/${photos.id[n]}`,
  width: photos.size[0][n], height: photos.size[1][n], thermal: !!photos.thermal[n],
  twin: photos.twin[n], capture: photos.captures[photos.capture[n]],
  facts: photos.thermal[n] ? "" : `brightness ${photos.brightness[n]} · detail ${photos.detail[n]} · classifier ${photos.plane_score[n]} · anomaly ${photos.anomaly[n]}`,
});
const view = (entries, at) => openViewer(entries, at, photo);

/** Buttons of which exactly one is pressed. */
function choice(box, options, value, onChange) {
  const show = (v) => { for (const b of box.children) b.setAttribute("aria-pressed", b.value === v); };
  box.replaceChildren(...Object.entries(options).map(([key, label]) => {
    const b = make("button", "", label);
    b.type = "button"; b.value = key;
    b.onclick = () => { show(key); onChange(key); };
    return b;
  }));
  show(value);
  return show;
}

function pager(box, page, total, size, go) {
  const pages = Math.max(1, Math.ceil(total / size));
  const b = (label, to) => { const e = make("button", "", label); e.type = "button"; e.disabled = to < 0 || to >= pages; e.onclick = () => go(to); return e; };
  box.hidden = pages === 1;
  box.replaceChildren(b("Previous", page - 1), make("span", "", `Page ${page + 1} of ${num(pages)}`), b("Next", page + 1));
}

function shot(src, caption, onClick, ring) {
  const card = make("button", "shot"), frame = make("span", "frame"), img = make("img");
  card.type = "button";
  img.loading = "lazy"; img.src = src; img.alt = "";
  frame.append(img);
  if (ring) { const r = make("span", "ring"); r.style.left = `${ring[0]}%`; r.style.top = `${ring[1]}%`; frame.append(r); }
  card.append(frame, make("span", "", caption));
  card.onclick = onClick;
  return card;
}

// ---------------------------------------------------------------- benchmark

function drawRanks() {
  const box = $("rank-chart"), W = Math.max(320, box.clientWidth), narrow = W < 620;
  const left = narrow ? 14 : 170, right = 30, rowH = narrow ? 72 : 46, top = 30, H = top + rowH * 4 + 8;
  const x = (r) => left + (Math.log10(r) / 4) * (W - left - right);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Rank of the real plane by method; the table below has the same numbers">`;
  for (const r of [1, 10, 100, 1000, 10000])
    s += `<line x1="${x(r)}" x2="${x(r)}" y1="${top - 6}" y2="${H}" stroke="var(--line)"/><text x="${x(r)}" y="16" text-anchor="middle">${narrow && r >= 1000 ? r / 1000 + "k" : num(r)}</text>`;
  Object.keys(METHODS).forEach((key, i) => {
    const y = top + rowH * i + rowH / 2 + (narrow ? 4 : 0), r = bench.methods[key].rank, tim = bench.tim[key];
    s += `<text class="label" x="${narrow ? left : 0}" y="${narrow ? y - 18 : y + 5}">${METHODS[key][0]}</text>`;
    if (tim) s += `<line x1="${x(Math.min(r, tim))}" x2="${x(Math.max(r, tim))}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-width="2"/>`;
    if (tim) s += `<circle cx="${x(tim)}" cy="${y}" r="7" fill="var(--page)" stroke="var(--soft)" stroke-width="2"/><text x="${narrow ? x(tim) : x(tim) + (tim > r ? 13 : -13)}" y="${y + (narrow ? 24 : 5)}" text-anchor="${narrow ? "middle" : tim > r ? "start" : "end"}">Tim Fan, ${num(tim)}</text>`;
    const before = tim && tim > r;
    s += `<circle cx="${x(r)}" cy="${y}" r="8" fill="var(--plane)"/><text class="label" x="${x(r) + (before ? -14 : 14)}" y="${y + 5}" text-anchor="${before ? "end" : "start"}">${num(r)}</text>`;
  });
  box.innerHTML = s + "</svg>";
}

function drawTable() {
  const rows = Object.entries(METHODS).map(([key, [name, how]]) => ({ name, how, ...bench.methods[key], tim: bench.tim[key], best: key === "both" }));
  $("table").innerHTML = `<thead><tr><th>Method</th><th class="n">Real plane</th><th class="n">Later flight only</th><th class="n">Fake planes in first 100</th><th class="n">Tim Fan's rank</th></tr></thead><tbody>${
    rows.map((r) => `<tr class="${r.best ? "best" : ""}"><td>${r.name}<small>${r.how}</small></td><td class="n">#${num(r.rank)}</td><td class="n">#${num(r.later)}</td><td class="n">${r.fakes_in_100} of ${bench.fakes.length}</td><td class="n">${r.tim ? "#" + num(r.tim) : "–"}</td></tr>`).join("")}</tbody>`;
  $("table-note").innerHTML = `This is one real plane and one search, so it shows what worked here and not what will always work. “Fake planes” were hidden from the classifier during training, along with every plane of the same design. Tim Fan's ranks come from <a href="https://tim-fan.github.io/blog/plane_search/2026/06/21/plane-search.html">his write-up</a>; his setup differs in its details. The anomaly search was run on the later flight after the other results were known, with its settings unchanged.`;
}

const PER_PAGE = 48;
const walk = { method: "both", page: 0, budget: 24, custom: null };

/** Positions in the exported list, best first, for the chosen method. */
function ordered() {
  if (walk.method === "anomaly") return lists.anomaly.photo.map((_, i) => i);
  const L = lists.search, n = L.photo.length;
  if (walk.method === "classifier") return Array.from({ length: n }, (_, i) => i);
  const words = walk.custom ?? L.words;
  const key = walk.method === "words" ? words : words.map((w, i) => w * (i + 1));
  return Array.from({ length: n }, (_, i) => i).sort((a, b) => key[a] - key[b] || a - b);
}

function drawWalk() {
  const { method } = walk, anomaly = method === "anomaly", L = anomaly ? lists.anomaly : lists.search;
  const order = ordered(), planes = anomaly ? [] : lists.search.plane;
  const found = planes.length ? Math.min(...planes.map((p) => order.indexOf(p) + 1)) : null;
  const budget = Math.min(walk.budget, order.length), seen = found !== null && found <= budget;
  $("words").hidden = method !== "words" && method !== "both";
  $("budget").value = (100 * Math.log10(budget)) / Math.log10(order.length);
  $("budget-out").textContent = num(budget);
  const share = new Set(order.slice(0, budget).map((i) => L.photo[i])).size;
  $("verdict").className = `verdict${seen ? " found" : ""}`;
  $("verdict").textContent = seen
    ? `The plane is among these ${num(budget)} close-ups, at #${num(found)}. They come from ${num(share)} of the ${num(bench.photos)} photos.`
    : anomaly
      ? `The plane isn't here. This method puts it at #${num(bench.methods.anomaly.rank)}, and only the first ${num(order.length)} are shown.`
      : `The plane isn't among these ${num(budget)} close-ups yet. Try looking at more.`;
  walk.page = Math.min(walk.page, Math.ceil(budget / PER_PAGE) - 1);
  const entries = order.slice(0, budget).map((i) => ({ n: L.photo[i], spot: [L.x[i], L.y[i], 16, 16] }));
  const start = walk.page * PER_PAGE, folder = anomaly ? "anomaly" : "search";
  $("crops").replaceChildren(...order.slice(start, Math.min(budget, start + PER_PAGE)).map((i, k) => {
    const at = start + k, isPlane = $("reveal").checked && planes.includes(i);
    const card = shot(`${A}crops/${folder}/${i}.webp`, `#${num(at + 1)}${isPlane ? " the plane" : ""}`, () => view(entries, at));
    card.title = `${photos.id[L.photo[i]]}, score ${L.score[i]}`;
    card.classList.toggle("plane", isPlane);
    return card;
  }));
  pager($("crop-pager"), walk.page, budget, PER_PAGE, (p) => { walk.page = p; drawWalk(); $("walk-title").scrollIntoView(); });
}

let vectors;
async function sortByWords(text) {
  const note = $("words-note"), submit = $("words").querySelector("[type=submit]");
  submit.disabled = true;
  try {
    note.textContent = "Loading the language model. The first time, it downloads about 65 MB from Hugging Face…";
    if (!vectors) { // 512 scales, then 512 bytes per close-up
      const file = await (await load("clip_vectors.bin")).arrayBuffer();
      vectors = { scale: new Float32Array(file, 0, 512), bytes: new Int8Array(file, 2048) };
    }
    const t = (await embedText(text)).map((v, d) => v * vectors.scale[d]), n = lists.search.photo.length, match = new Float32Array(n);
    for (let i = 0; i < n; i++) { let s = 0; for (let d = 0; d < 512; d++) s += vectors.bytes[i * 512 + d] * t[d]; match[i] = s; }
    const rank = new Array(n);
    Array.from({ length: n }, (_, i) => i).sort((a, b) => match[b] - match[a] || a - b).forEach((i, r) => { rank[i] = r + 1; });
    walk.custom = rank; walk.page = 0;
    note.textContent = `Sorted by “${text}”. This runs in your browser with a smaller copy of the model, so ranks can be a few places off. The benchmark above still uses the original description.`;
    drawWalk();
  } catch (e) {
    console.error(e);
    note.textContent = "The language model couldn't be loaded, so the list still uses the previous description. Check your connection and try again.";
  } finally { submit.disabled = false; }
}

function startBenchmark() {
  drawRanks(); drawTable();
  new ResizeObserver(() => { if ($("rank-chart").clientWidth) drawRanks(); }).observe($("rank-chart"));
  choice($("methods"), Object.fromEntries(Object.entries(METHODS).map(([k, v]) => [k, v[0]])), walk.method, (m) => { walk.method = m; walk.page = 0; drawWalk(); });
  $("budget").oninput = (e) => {
    const n = walk.method === "anomaly" ? lists.anomaly.photo.length : lists.search.photo.length;
    walk.budget = Math.max(1, Math.round(10 ** ((e.target.value / 100) * Math.log10(n))));
    walk.page = 0; drawWalk();
  };
  $("reveal").onchange = drawWalk;
  $("prompt").value = bench.prompt;
  $("words").onsubmit = (e) => { e.preventDefault(); const t = $("prompt").value.trim(); if (t === bench.prompt) $("reset").click(); else if (t) sortByWords(t); };
  $("reset").onclick = () => { walk.custom = null; walk.page = 0; $("prompt").value = bench.prompt; $("words-note").textContent = ""; drawWalk(); };
  drawWalk();
}

// ------------------------------------------------------------------ explore

const NOTES = {
  scans: "The original search area. There is no plane here.",
  blind_test: "The later flight. One of these photos shows the real plane.",
  synthetic: "Scan photos with a fake plane edited in, circled in yellow.",
};
const RANGES = {
  brightness: ["Brightness", 1], detail: ["Detail (bare sand to scrub)", 0.1],
  plane_score: ["Highest classifier score", 0.1], anomaly: ["Highest anomaly score", 0.005],
};
const GRID = 60;
const find = { split: "scans", thermal: 0, page: 0, area: null, limits: {} };

function rangeControl(key, [label, step]) {
  const values = photos[key].filter((v) => v !== null);
  const low = Math.floor(values.reduce((a, b) => Math.min(a, b)) / step) * step, high = Math.ceil(values.reduce((a, b) => Math.max(a, b)) / step) * step;
  const digits = step < 0.01 ? 3 : step < 1 ? 1 : 0;
  const box = make("div", "range"), head = make("div"), out = make("output"), pair = make("div", "pair");
  head.append(make("span", "", label), out);
  const inputs = [low, high].map((v, side) => {
    const i = make("input"); i.type = "range"; i.min = low; i.max = high; i.step = step; i.value = v;
    i.setAttribute("aria-label", `${label}, ${side ? "highest" : "lowest"}`);
    return i;
  });
  const read = () => {
    const [a, b] = inputs.map((i) => Number(i.value));
    // Untouched ends don't filter, so photos without a value stay in.
    find.limits[key] = [a <= low + step / 2 ? -Infinity : a, b >= high - step / 2 ? Infinity : b];
    out.textContent = `${a.toFixed(digits)} to ${b.toFixed(digits)}`;
  };
  inputs.forEach((i, side) => { i.oninput = () => {
    const other = Number(inputs[1 - side].value);
    if (side ? Number(i.value) < other : Number(i.value) > other) i.value = other;
    read(); find.page = 0; drawGrid();
  }; });
  pair.append(...inputs); box.append(head, pair); read();
  return { box, reset() { inputs[0].value = low; inputs[1].value = high; read(); }, disable(v) { for (const i of inputs) i.disabled = v; } };
}

function matches() {
  const split = photos.splits.indexOf(find.split), name = $("name").value.trim().toLowerCase(), out = [];
  const limits = Object.entries(find.limits).filter(([k, [a, b]]) => (a !== -Infinity || b !== Infinity) && !(find.thermal && (k === "plane_score" || k === "anomaly")));
  for (let n = 0; n < photos.id.length; n++) {
    if (photos.split[n] !== split || photos.thermal[n] !== find.thermal) continue;
    if (name && !photos.id[n].toLowerCase().includes(name)) continue;
    if (limits.some(([k, [a, b]]) => photos[k][n] === null || photos[k][n] < a || photos[k][n] > b)) continue;
    if (find.area && find.split === "blind_test") {
      const [x0, y0, x1, y1] = find.area, e = photos.east[n], u = photos.north[n];
      if (e === null || e < x0 || e > x1 || u < y0 || u > y1) continue;
    }
    out.push(n);
  }
  const key = $("sort").value, sign = $("descending").checked ? -1 : 1;
  if (key === "name") { if (sign < 0) out.reverse(); }
  else out.sort((a, b) => sign * ((photos[key][a] ?? 0) - (photos[key][b] ?? 0)) || a - b);
  return out;
}

function drawGrid() {
  const all = matches(), start = find.page * GRID, entries = all.map((n) => ({ n, spot: find.split === "synthetic" ? photos.boxes[n] : undefined }));
  $("count").textContent = all.length ? `${num(all.length)} ${find.thermal ? "thermal" : "colour"} photo${all.length === 1 ? "" : "s"}` : "No photos match. Widen a slider or clear the filters.";
  const key = $("sort").value;
  $("grid").replaceChildren(...all.slice(start, start + GRID).map((n, k) => {
    const p = photo(n), b = entries[start + k].spot;
    return shot(`${A}thumbs/${p.key}.webp`, key === "name" ? p.name : `${photos[key][n] ?? "–"} · ${p.name}`, () => view(entries, start + k),
      b && [(100 * (b[0] + b[2] / 2)) / p.width, (100 * (b[1] + b[3] / 2)) / p.height]);
  }));
  pager($("grid-pager"), find.page, all.length, GRID, (p) => { find.page = p; drawGrid(); window.scrollTo({ top: 0 }); });
  $("map-box").hidden = find.split !== "blind_test";
  if (find.split === "blind_test") { const on = new Set(all.map((n) => `${photos.east[n]},${photos.north[n]}`)); for (const c of $("map").querySelectorAll("circle")) c.classList.toggle("off", !on.has(c.dataset.at)); }
}

function startMap() {
  const svg = $("map"), at = photos.id.map((_, n) => n).filter((n) => photos.split[n] === 1 && !photos.thermal[n] && photos.east[n] !== null);
  const W = Math.max(...at.map((n) => photos.east[n])), H = Math.max(...at.map((n) => photos.north[n])), pad = 40;
  svg.setAttribute("viewBox", `${-pad} ${-pad} ${W + 2 * pad} ${H + 2 * pad}`);
  svg.innerHTML = at.map((n) => `<circle cx="${photos.east[n]}" cy="${H - photos.north[n]}" r="9" data-at="${photos.east[n]},${photos.north[n]}"/>`).join("") + '<rect stroke-width="4" hidden/>';
  const rect = svg.querySelector("rect");
  let from = null;
  const where = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform(svg.getScreenCTM().inverse()); return [p.x, p.y]; };
  const clear = () => { find.area = null; rect.setAttribute("hidden", ""); rect.setAttribute("width", 0); $("map-clear").hidden = true; };
  svg.onpointerdown = (e) => { from = where(e); svg.setPointerCapture(e.pointerId); };
  svg.onpointermove = (e) => {
    if (!from) return;
    const to = where(e), x = Math.min(from[0], to[0]), y = Math.min(from[1], to[1]), w = Math.abs(from[0] - to[0]), h = Math.abs(from[1] - to[1]);
    rect.removeAttribute("hidden");
    for (const [k, v] of Object.entries({ x, y, width: w, height: h })) rect.setAttribute(k, v);
    find.area = [x, H - y - h, x + w, H - y];
  };
  svg.onpointerup = () => {
    from = null; find.page = 0;
    if (!find.area || Number(rect.getAttribute("width")) < 5) clear(); else $("map-clear").hidden = false;
    drawGrid();
  };
  $("map-clear").onclick = () => { clear(); find.page = 0; drawGrid(); };
  return clear;
}

function startExplore() {
  const ranges = Object.entries(RANGES).map(([k, v]) => [k, rangeControl(k, v)]), again = () => { find.page = 0; drawGrid(); };
  $("ranges").replaceChildren(...ranges.map(([, r]) => r.box));
  $("sort").replaceChildren(...Object.entries({ name: "Name", ...Object.fromEntries(Object.entries(RANGES).map(([k, v]) => [k, v[0]])) }).map(([k, v]) => { const o = make("option", "", v); o.value = k; return o; }));
  const clearMap = startMap();
  $("split-note").textContent = NOTES[find.split];
  choice($("split"), { scans: "Scans", blind_test: "Later flight", synthetic: "Fake planes" }, find.split, (s) => {
    find.split = s; $("split-note").textContent = NOTES[s];
    if (s === "synthetic" && find.thermal) { find.thermal = 0; showCamera("0"); scoresOff(false); } // there are no thermal fakes
    again();
  });
  const scoresOff = (v) => { for (const [k, r] of ranges) if (k === "plane_score" || k === "anomaly") r.disable(v); };
  const showCamera = choice($("camera"), { 0: "Colour", 1: "Thermal" }, "0", (c) => { find.thermal = Number(c); scoresOff(find.thermal === 1); again(); });
  $("name").oninput = $("sort").onchange = $("descending").onchange = again;
  $("filters").onsubmit = (e) => e.preventDefault();
  $("clear").onclick = () => { $("name").value = ""; $("sort").value = "name"; $("descending").checked = false; for (const [, r] of ranges) r.reset(); clearMap(); again(); };
  drawGrid();
}

// -------------------------------------------------------------------- story

async function startStory() {
  const r = await fetch("story.html");
  if (!r.ok) throw new Error(`story.html: ${r.status}`);
  $("story").innerHTML = await r.text();
  $("story").addEventListener("click", (e) => { // chapter links scroll; the address bar keeps the page
    const to = e.target.closest('a[href^="#"]');
    if (to) { e.preventDefault(); document.getElementById(decodeURIComponent(to.hash.slice(1)))?.scrollIntoView(); }
  });
}

// ------------------------------------------------------------------ routing

const started = {}, PAGES = { benchmark: startBenchmark, explore: startExplore, story: startStory };
async function route() {
  if (location.hash === "#main") return;
  const page = location.hash.slice(1) in PAGES ? location.hash.slice(1) : "benchmark";
  for (const key in PAGES) $(`page-${key}`).hidden = key !== page;
  for (const a of document.querySelectorAll("nav a")) a.hash === `#${page}` ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current");
  window.scrollTo({ top: 0, behavior: "instant" });
  try { await (started[page] ??= Promise.resolve(PAGES[page]())); } catch (e) { console.error(e); delete started[page]; problem("This page couldn't load. Try refreshing it."); }
}

try {
  [photos, bench, lists] = await Promise.all(["photos.json", "benchmark.json", "lists.json"].map(async (f) => (await load(f)).json()));
  addEventListener("hashchange", route);
  await route();
} catch (e) {
  console.error(e);
  problem("The photo data couldn't be loaded. Try refreshing the page.");
}
