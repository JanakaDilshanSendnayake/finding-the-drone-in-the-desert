const make = (tag, cls, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text !== undefined) el.textContent = text;
  return el;
};
const button = (text, label, onClick) => {
  const b = make("button", "", text);
  b.type = "button";
  b.setAttribute("aria-label", label);
  b.addEventListener("click", onClick);
  return b;
};

function render({ model, el }) {
  const root = make("div", "dg");
  root.tabIndex = 0;
  const bar = make("div", "dg-bar");
  const grid = make("div", "dg-grid");
  const viewer = make("div", "dg-viewer");
  viewer.hidden = true;
  root.append(bar, grid, viewer);
  el.append(root);

  const save = (key, value) => { model.set(key, value); model.save_changes(); };

  // ---- thumbnails ----
  const status = make("span", "dg-status");
  const turn = (step) => {
    const next = model.get("page") + step;
    if (next >= 0 && next < model.get("pages")) save("page", next);
  };
  const prevPage = button("‹ Prev", "Previous page", () => turn(-1));
  const nextPage = button("Next ›", "Next page", () => turn(1));
  bar.append(prevPage, status, nextPage);

  const drawGrid = () => {
    const items = model.get("items"), page = model.get("page"), pages = model.get("pages");
    status.textContent = `${model.get("total").toLocaleString()} images · page ${page + 1} of ${pages}`;
    prevPage.disabled = page <= 0;
    nextPage.disabled = page >= pages - 1;
    grid.replaceChildren(...items.map((it) => {
      const card = button("", `Open ${it.caption}`, () => open(it.id));
      card.className = "dg-card";
      const frame = make("div", "dg-frame");
      const img = make("img");
      img.src = it.src;
      img.alt = it.caption;
      frame.append(img);
      for (const [x, y, w, h] of it.boxes) {
        const box = make("div", "dg-box");
        box.style.left = `${(100 * (x + w / 2)) / it.width}%`;
        box.style.top = `${(100 * (y + h / 2)) / it.height}%`;
        frame.append(box);
      }
      card.append(frame, make("span", "dg-caption", it.caption));
      return card;
    }));
    if (!items.length) grid.append(make("p", "", "No images match these filters."));
  };

  // ---- full-resolution viewer: wheel zooms at the cursor, drag pans ----
  const head = make("div", "dg-bar");
  const title = make("span", "dg-status");
  const canvas = make("canvas");
  viewer.append(head, canvas);
  const ctx = canvas.getContext("2d");
  let item = null, image = null, sharp = false;
  let layer = null, opacity = 0.6, point = null;
  let scale = 1, ox = 0, oy = 0, drag = null, showBoxes = true;

  const draw = () => {
    const ratio = window.devicePixelRatio || 1;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, canvas.clientWidth, canvas.clientHeight);
    if (!item || !image) return;
    ctx.imageSmoothingEnabled = scale < 2;
    ctx.drawImage(image, ox, oy, item.width * scale, item.height * scale);
    if (layer) {
      ctx.imageSmoothingEnabled = false;
      ctx.globalAlpha = opacity;
      ctx.drawImage(layer, ox, oy, item.width * scale, item.height * scale);
      ctx.globalAlpha = 1;
    }
    if (point) {
      const size = Math.max(16 * scale, 8);
      const px = ox + (Math.floor(point[0] / 16) * 16 + 8) * scale;
      const py = oy + (Math.floor(point[1] / 16) * 16 + 8) * scale;
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ff2d95";
      ctx.strokeRect(px - size / 2, py - size / 2, size, size);
    }
    if (showBoxes) {
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffdd00";
      const pad = 6;
      for (const [x, y, w, h] of item.boxes)
        ctx.strokeRect(ox + x * scale - pad, oy + y * scale - pad, w * scale + 2 * pad, h * scale + 2 * pad);
    }
    title.textContent = `${item.caption} · ${Math.round(scale * 100)}%${sharp ? "" : " · loading full resolution…"}`;
  };
  const resize = () => {
    const ratio = window.devicePixelRatio || 1;
    canvas.width = canvas.clientWidth * ratio;
    canvas.height = canvas.clientHeight * ratio;
  };
  const center = (x, y, s) => {
    scale = s;
    ox = canvas.clientWidth / 2 - x * s;
    oy = canvas.clientHeight / 2 - y * s;
    draw();
  };
  const fit = () => item && center(item.width / 2, item.height / 2,
    Math.min(canvas.clientWidth / item.width, canvas.clientHeight / item.height));
  const toBox = () => {
    if (!item?.boxes.length) return;
    const [x, y, w, h] = item.boxes[0];
    center(x + w / 2, y + h / 2, 2);
  };
  const zoom = (factor, px = canvas.clientWidth / 2, py = canvas.clientHeight / 2) => {
    const next = Math.min(16, Math.max(0.05, scale * factor));
    ox = px - ((px - ox) * next) / scale;
    oy = py - ((py - oy) * next) / scale;
    scale = next;
    draw();
  };

  const load = (src, isSharp) => {
    const wanted = item.id, img = new Image();
    img.onload = () => {
      if (item?.id !== wanted || (sharp && !isSharp)) return; // user moved on
      image = img; sharp = isSharp; draw();
    };
    img.src = src;
  };
  const showFull = () => {
    const full = model.get("full");
    if (item && full?.id === item.id) load(full.src, true);
  };
  const showLayer = () => {
    const next = model.get("layer");
    if (!item || next?.id !== item.id) { layer = null; draw(); return; }
    const wanted = item.id, img = new Image();
    img.onload = () => { if (item?.id === wanted) { layer = img; draw(); } };
    img.src = next.src;
  };
  const pick = (x, y) => {
    if (!model.get("clickable") || !item) return;
    const at = [(x - ox) / scale, (y - oy) / scale];
    if (at[0] < 0 || at[1] < 0 || at[0] >= item.width || at[1] >= item.height) return;
    point = at;
    draw();
    save("point", at);
  };
  const open = (id) => {
    item = model.get("items").find((it) => it.id === id);
    if (!item) return;
    image = layer = point = null; sharp = false;
    viewer.hidden = false;
    boxButton.hidden = toBoxButton.hidden = !item.boxes.length;
    resize(); fit();
    load(item.src, false); // blurry preview now, sharp version when it arrives
    if (model.get("selected") === id) { showFull(); showLayer(); } else save("selected", id);
    viewer.scrollIntoView({ block: "nearest" });
    root.focus({ preventScroll: true });
  };
  const step = (by) => {
    const items = model.get("items");
    const next = items[items.findIndex((it) => it.id === item?.id) + by];
    if (next) open(next.id);
  };
  const close = () => { viewer.hidden = true; item = image = layer = point = null; save("selected", ""); };
  const boxButton = button("Boxes", "Show or hide boxes", () => { showBoxes = !showBoxes; draw(); });
  const toBoxButton = button("Zoom to box", "Zoom to box", toBox);
  const fade = make("input");
  fade.type = "range"; fade.min = 0; fade.max = 1; fade.step = 0.05; fade.value = opacity;
  fade.setAttribute("aria-label", "Overlay strength");
  fade.addEventListener("input", () => { opacity = Number(fade.value); draw(); });
  const clearPoint = button("Clear click", "Back to feature colours", () => { point = null; draw(); save("point", []); });
  const overlayTools = make("span", "dg-overlay", "Overlay ");
  overlayTools.append(fade, clearPoint);
  clearPoint.hidden = !model.get("clickable");
  overlayTools.hidden = !model.get("has_overlay");
  head.append(
    button("‹", "Previous image", () => step(-1)), button("›", "Next image", () => step(1)), title,
    button("−", "Zoom out", () => zoom(1 / 1.5)), button("+", "Zoom in", () => zoom(1.5)),
    button("Fit", "Fit image", fit),
    overlayTools, button("100%", "Actual size", () => zoom(1 / scale)), toBoxButton, boxButton,
    button("✕", "Close viewer", close));

  let pressed = null;
  const onWheel = (e) => { e.preventDefault(); zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY); };
  canvas.addEventListener("wheel", onWheel, { passive: false });
  canvas.addEventListener("pointerdown", (e) => {
    drag = [e.clientX - ox, e.clientY - oy];
    pressed = [e.clientX, e.clientY];
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener("pointermove", (e) => {
    if (drag) { ox = e.clientX - drag[0]; oy = e.clientY - drag[1]; draw(); }
  });
  canvas.addEventListener("pointerup", (e) => { // a click, not the end of a drag
    if (pressed && Math.hypot(e.clientX - pressed[0], e.clientY - pressed[1]) < 4) pick(e.offsetX, e.offsetY);
    pressed = null;
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, () => { drag = null; });
  root.addEventListener("keydown", (e) => {
    if (viewer.hidden || e.target === fade) return;
    const action = { ArrowLeft: () => step(-1), ArrowRight: () => step(1), Escape: close }[e.key];
    if (action) { e.preventDefault(); e.stopPropagation(); action(); }
  });

  const observer = new ResizeObserver(() => { if (!viewer.hidden) { resize(); draw(); } });
  observer.observe(canvas);
  model.on("change:items", drawGrid);
  model.on("change:full", showFull);
  model.on("change:layer", showLayer);
  drawGrid();
  return () => {
    observer.disconnect();
    model.off("change:items", drawGrid);
    model.off("change:full", showFull);
    model.off("change:layer", showLayer);
  };
}

export default { render };
