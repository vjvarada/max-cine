// Placement and calibration: the projector frame drawn to scale, with the TV quad and the wall
// corners as draggable handles. Every change goes to the wall live through roomWriter (about 20
// PATCHes a second, the final value always sent on release).

import {
  CORNER_NAMES,
  centroid,
  clamp,
  cloneQuad,
  fitRect,
  pointInQuad,
  round1,
  roundQuad,
  translateQuad,
  wrapDeg,
} from "../geometry.js";
import { leaveCalibrate, modeInfo, onModeInfo, setMode } from "../mode.js";
import { roomWriter, store, subscribe } from "../store.js";
import { el, rangeField, segmented, switchControl } from "../ui.js";
import { applyProfilePatch, readProfile, rectPayload } from "../wire.js";

const pad = (w) => (w < 520 ? 14 : 22); // css px around the frame, so a handle on the edge stays grabbable
const SNAP_PX = 8; // snap distance, in css px
const font = () => getComputedStyle(document.documentElement).getPropertyValue("--font").trim() || "system-ui, sans-serif";
const MOVE_ICON =
  '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M10 2v16M2 10h16M10 2 7.5 4.5M10 2l2.5 2.5M10 18l-2.5-2.5M10 18l2.5-2.5M2 10l2.5-2.5M2 10l2.5 2.5M18 10l-2.5-2.5M18 10l-2.5 2.5"/></svg>';

let model = null; // readProfile(room_profile)
let view = null; // {cssW, cssH, scale, ox, oy}
let edit = "tv"; // tv | wall
let unit = "px"; // px | %
let guides = { x: null, y: null };
let drag = null;
let readoutText = "";

const dom = {};

export const placementPage = { mount, show };

// ── Build ─────────────────────────────────────────────────────────────────────────────────

function mount(body) {
  dom.canvas = el("canvas", { "aria-hidden": "true" });
  dom.handles = el("div", { class: "handles", role: "group", "aria-label": "Placement handles" });
  dom.stage = el("div", { class: "stage", dataset: { edit } }, dom.canvas, dom.handles);

  dom.tv = CORNER_NAMES.map((name, i) => handle("handle-tv", `TV ${name} corner`, { kind: "tv", index: i }));
  dom.move = handle("handle-move", "Move the whole TV", { kind: "move", index: -1 });
  dom.move.innerHTML = MOVE_ICON;
  dom.wall = CORNER_NAMES.map((name, i) => handle("handle-wall", `Wall ${name} corner`, { kind: "wall", index: i }));
  dom.handles.append(...dom.tv, dom.move, ...dom.wall);

  const editSwitch = segmented({
    label: "What to drag",
    options: [
      ["tv", "TV"],
      ["wall", "Wall corners"],
    ],
    value: edit,
    onChange: (v) => {
      edit = v;
      dom.stage.dataset.edit = v;
      setReadout(v === "tv" ? "Drag a TV corner, or drag inside the TV to move it." : "Drag the amber corners to the edges of the wall.");
      draw();
    },
  });
  dom.readout = el("p", { class: "stage-readout", "aria-live": "polite" });

  const stageWrap = el(
    "div",
    { class: "stage-wrap" },
    el("div", { class: "stage-tools" }, editSwitch.root, dom.readout),
    dom.stage,
    el(
      "p",
      { class: "stage-hint" },
      "Arrow keys move the focused handle 10 px, Shift + arrow 1 px. Hold Alt while dragging to turn snapping off.",
    ),
  );

  const side = el("div", { class: "side" }, tvPanel(), calibratePanel(), wallPanel());
  body.append(el("div", { class: "placement" }, stageWrap, side));

  dom.stage.addEventListener("pointerdown", onStagePointerDown);
  dom.stage.addEventListener("pointermove", onPointerMove);
  dom.stage.addEventListener("pointerup", endDrag);
  dom.stage.addEventListener("pointercancel", endDrag);
  dom.stage.addEventListener("lostpointercapture", endDrag);

  new ResizeObserver(() => layout()).observe(dom.stage);
  window.addEventListener("resize", () => layout());
  subscribe(onState);
  onModeInfo(renderCalibrate);
  if (store.state) onState(store.state, "state");
}

function handle(cls, label, data) {
  const b = el("button", {
    type: "button",
    class: `handle ${cls}`,
    "aria-label": label,
    dataset: { kind: data.kind, index: String(data.index) },
  });
  b.dataset.label = label;
  b.addEventListener("keydown", onHandleKey);
  b.addEventListener("keyup", (e) => {
    if (e.key.startsWith("Arrow")) roomWriter.flush();
  });
  b.addEventListener("focus", () => describeHandle(b));
  return b;
}

function tvPanel() {
  const unitSwitch = segmented({
    label: "Units",
    options: [
      ["px", "px"],
      ["%", "%"],
    ],
    value: unit,
    onChange: (v) => {
      unit = v;
      renderFields(true);
    },
  });
  const field = (key, label) => {
    const input = el("input", { type: "number", id: `tv-${key}`, step: "any", inputmode: "decimal" });
    input.addEventListener("input", onFieldInput);
    input.addEventListener("change", () => roomWriter.flush());
    dom[`f_${key}`] = input;
    return el("div", { class: "num" }, el("label", { for: input.id }, label), input);
  };
  dom.rotation = rangeField({
    label: "Rotation",
    min: -45,
    max: 45,
    step: 0.1,
    inputMin: -180,
    inputMax: 180,
    unit: "°",
    hint: "Clockwise. Use the box for angles past 45°.",
    onInput: (deg) => sendRect({ ...currentRect(), rot: wrapDeg(deg) }),
    onCommit: () => roomWriter.flush(),
  });
  dom.rotation.root.classList.add("rotation");
  dom.freeNote = el(
    "p",
    { class: "hint", hidden: true },
    "You placed the corners one by one, so these numbers show the nearest rectangle. Typing a value squares the TV up again.",
  );
  return el(
    "section",
    { class: "panel", "aria-labelledby": "tv-pos-h" },
    el("div", { class: "unit-row" }, el("h2", { id: "tv-pos-h" }, "TV position"), unitSwitch.root),
    el("div", { class: "num-grid" }, field("cx", "Centre x"), field("cy", "Centre y"), field("w", "Width"), field("h", "Height")),
    dom.rotation.root,
    dom.freeNote,
  );
}

function calibratePanel() {
  dom.calSwitch = switchControl({
    label: "Show the grid and TV outline on the wall",
    onChange: async (on) => {
      if (on) await setMode("calibrate");
      else await leaveCalibrate();
      renderCalibrate(modeInfo());
    },
  });
  return el(
    "section",
    { class: "panel", "aria-labelledby": "cal-h" },
    el("h2", { id: "cal-h", class: "panel-head" }, "Calibrate"),
    el("p", { class: "panel-desc" }, "The projector draws a grid and the TV's outline, so you can match them by eye."),
    dom.calSwitch.root,
  );
}

function wallPanel() {
  const reset = el("button", { type: "button", class: "btn btn-small" }, "Reset to the full frame");
  reset.addEventListener("click", () => {
    if (!model) return;
    const { w, h } = model.res;
    push({
      wall_warp_quad: [
        [0, 0],
        [w, 0],
        [w, h],
        [0, h],
      ],
    });
    roomWriter.flush();
  });
  return el(
    "section",
    { class: "panel", "aria-labelledby": "wall-h" },
    el("h2", { id: "wall-h", class: "panel-head" }, "Wall corners"),
    el("p", { class: "panel-desc" }, "Where the wall ends inside the projector's picture. Choose “Wall corners” above to drag them."),
    reset,
  );
}

// ── State ─────────────────────────────────────────────────────────────────────────────────

function onState(state, reason) {
  if (!state || reason === "stats" || reason === "connection") return;
  if (reason === "state" || reason === "room_profile") {
    model = readProfile(state.room_profile);
    renderFields(false);
    if (!view || view.res !== `${model.res.w}x${model.res.h}`) layout();
    else draw();
  }
  if (reason === "state") renderCalibrate(modeInfo());
}

function show() {
  layout();
}

function renderCalibrate(info) {
  if (dom.calSwitch) dom.calSwitch.set(info.mode === "calibrate");
}

const currentRect = () => (model.rect ? { ...model.rect } : fitRect(model.quad));

const toShown = (key, px) => {
  if (unit === "px") return round1(px);
  const base = key === "cx" || key === "w" ? model.res.w : model.res.h;
  return Math.round((px / base) * 10000) / 100;
};

const fromShown = (key, v) => {
  if (unit === "px") return v;
  const base = key === "cx" || key === "w" ? model.res.w : model.res.h;
  return (v / 100) * base;
};

function renderFields(force) {
  if (!model) return;
  const r = currentRect();
  for (const key of ["cx", "cy", "w", "h"]) {
    const input = dom[`f_${key}`];
    if (force || document.activeElement !== input) input.value = String(toShown(key, r[key]));
    input.removeAttribute("aria-invalid");
  }
  dom.rotation.set(round1(r.rot));
  dom.freeNote.hidden = !!model.rect;
}

function onFieldInput() {
  if (!model) return;
  const r = currentRect();
  for (const key of ["cx", "cy", "w", "h"]) {
    const input = dom[`f_${key}`];
    const v = Number(input.value);
    const ok = input.value !== "" && Number.isFinite(v) && (key === "cx" || key === "cy" || v > 0);
    input.setAttribute("aria-invalid", String(!ok));
    if (!ok) return;
    r[key] = fromShown(key, v);
  }
  sendRect(r);
}

// ── Sending ───────────────────────────────────────────────────────────────────────────────

function push(patch) {
  if (!store.state) return;
  roomWriter.push(patch, applyProfilePatch(store.state.room_profile, patch));
}

function sendRect(r) {
  push({ tv_rect: rectPayload({ cx: round1(r.cx), cy: round1(r.cy), w: round1(r.w), h: round1(r.h), rot: round1(r.rot) }) });
}

const sendQuad = (q) => push({ tv_quad: roundQuad(q) });
const sendWall = (q) => push({ wall_warp_quad: roundQuad(q) });

/** Move the TV so its centre lands on (cx, cy), keeping its shape. */
function moveTv(base, cx, cy) {
  if (base.rect) {
    sendRect({ ...base.rect, cx, cy });
  } else {
    const [x0, y0] = centroid(base.quad);
    sendQuad(translateQuad(base.quad, cx - x0, cy - y0));
  }
}

// ── Pointer and keys ──────────────────────────────────────────────────────────────────────

function toProj(e) {
  const r = dom.canvas.getBoundingClientRect();
  return [(e.clientX - r.left - view.ox) / view.scale, (e.clientY - r.top - view.oy) / view.scale];
}

function onStagePointerDown(e) {
  if (!model || !view || drag || e.button > 0) return;
  const target = e.target.closest(".handle");
  if (target) {
    startDrag(target.dataset.kind, Number(target.dataset.index), e, target);
  } else if (edit === "tv" && pointInQuad(toProj(e), model.quad)) {
    startDrag("move", -1, e, dom.move);
  }
}

function startDrag(kind, index, e, node) {
  e.preventDefault();
  node.focus({ preventScroll: true });
  try {
    dom.stage.setPointerCapture(e.pointerId);
  } catch {
    /* the pointer is already gone */
  }
  drag = {
    kind,
    index,
    node,
    pointerId: e.pointerId,
    start: toProj(e),
    rect: model.rect ? { ...model.rect } : null,
    quad: cloneQuad(model.quad),
    wall: cloneQuad(model.wall),
  };
  node.classList.add("is-dragging");
  roomWriter.begin();
}

function onPointerMove(e) {
  if (!drag || e.pointerId !== drag.pointerId || !model) return;
  const p = toProj(e);
  const { w: W, h: H } = model.res;
  const snap = !e.altKey;
  const near = (a, b) => snap && Math.abs(a - b) * view.scale < SNAP_PX;
  guides = { x: null, y: null };

  if (drag.kind === "tv") {
    const q = cloneQuad(model.quad);
    q[drag.index] = [clamp(p[0], 0, W), clamp(p[1], 0, H)];
    sendQuad(q);
  } else if (drag.kind === "move") {
    const [x0, y0] = drag.rect ? [drag.rect.cx, drag.rect.cy] : centroid(drag.quad);
    let cx = clamp(x0 + p[0] - drag.start[0], 0, W);
    let cy = clamp(y0 + p[1] - drag.start[1], 0, H);
    if (near(cx, W / 2)) guides.x = cx = W / 2;
    if (near(cy, H / 2)) guides.y = cy = H / 2;
    moveTv(drag, cx, cy);
  } else if (drag.kind === "wall") {
    let x = clamp(p[0], 0, W);
    let y = clamp(p[1], 0, H);
    for (const edge of [0, W]) if (near(x, edge)) guides.x = x = edge;
    for (const edge of [0, H]) if (near(y, edge)) guides.y = y = edge;
    const q = cloneQuad(model.wall);
    q[drag.index] = [x, y];
    sendWall(q);
  }
  describeHandle(drag.node);
}

function endDrag(e) {
  if (!drag || (e && e.pointerId !== undefined && e.pointerId !== drag.pointerId)) return;
  drag.node.classList.remove("is-dragging");
  const node = drag.node;
  drag = null;
  guides = { x: null, y: null };
  draw();
  roomWriter.end();
  describeHandle(node);
}

function onHandleKey(e) {
  const dirs = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  if (!(e.key in dirs) || !model) return;
  e.preventDefault();
  const step = e.shiftKey ? 1 : 10;
  const [dx, dy] = dirs[e.key].map((d) => d * step);
  const { w: W, h: H } = model.res;
  const kind = e.currentTarget.dataset.kind;
  const i = Number(e.currentTarget.dataset.index);
  if (kind === "tv") {
    const q = cloneQuad(model.quad);
    q[i] = [clamp(q[i][0] + dx, 0, W), clamp(q[i][1] + dy, 0, H)];
    sendQuad(q);
  } else if (kind === "move") {
    const base = { rect: model.rect, quad: model.quad };
    const [x0, y0] = model.rect ? [model.rect.cx, model.rect.cy] : centroid(model.quad);
    moveTv(base, clamp(x0 + dx, 0, W), clamp(y0 + dy, 0, H));
  } else if (kind === "wall") {
    const q = cloneQuad(model.wall);
    q[i] = [clamp(q[i][0] + dx, 0, W), clamp(q[i][1] + dy, 0, H)];
    sendWall(q);
  }
  describeHandle(e.currentTarget);
}

function handlePoint(node) {
  const kind = node.dataset.kind;
  const i = Number(node.dataset.index);
  if (kind === "tv") return model.quad[i];
  if (kind === "wall") return model.wall[i];
  return model.rect ? [model.rect.cx, model.rect.cy] : centroid(model.quad);
}

function describeHandle(node) {
  if (!model || !node) return;
  const [x, y] = handlePoint(node);
  const what = node.dataset.kind === "move" ? "TV centre" : node.dataset.label;
  setReadout(`${what}: x ${Math.round(x)}, y ${Math.round(y)} px`);
}

function setReadout(text) {
  if (text !== readoutText && dom.readout) {
    readoutText = text;
    dom.readout.textContent = text;
  }
}

// ── Drawing ───────────────────────────────────────────────────────────────────────────────

function layout() {
  if (!model || !dom.stage) return;
  const wrapW = dom.stage.clientWidth;
  if (!wrapW) return;
  const { w: W, h: H } = model.res;
  const PAD = pad(wrapW);
  let scale = (wrapW - 2 * PAD) / W;
  const maxH = Math.max(260, window.innerHeight * 0.66);
  if (H * scale + 2 * PAD > maxH) scale = (maxH - 2 * PAD) / H;
  const cssH = Math.round(H * scale + 2 * PAD);
  view = { cssW: wrapW, cssH, scale, ox: (wrapW - W * scale) / 2, oy: PAD, res: `${W}x${H}` };
  const dpr = window.devicePixelRatio || 1;
  dom.canvas.style.height = `${cssH}px`;
  dom.canvas.width = Math.round(wrapW * dpr);
  dom.canvas.height = Math.round(cssH * dpr);
  draw();
}

function tracePath(ctx, quad) {
  ctx.beginPath();
  quad.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}

function draw() {
  if (!model || !view) return;
  const ctx = dom.canvas.getContext("2d");
  const dpr = dom.canvas.width / view.cssW;
  const { scale, ox, oy } = view;
  const S = ([x, y]) => [ox + x * scale, oy + y * scale];
  const { w: W, h: H } = model.res;
  const quad = model.quad.map(S);
  const wall = model.wall.map(S);
  const fw = W * scale;
  const fh = H * scale;

  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, view.cssW, view.cssH);

  // The projector frame, with a faint eighths grid.
  ctx.fillStyle = "#151622";
  ctx.fillRect(ox, oy, fw, fh);
  ctx.strokeStyle = "rgba(163,166,185,0.07)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 1; i < 8; i++) {
    ctx.moveTo(ox + (fw * i) / 8, oy);
    ctx.lineTo(ox + (fw * i) / 8, oy + fh);
    ctx.moveTo(ox, oy + (fh * i) / 8);
    ctx.lineTo(ox + fw, oy + (fh * i) / 8);
  }
  ctx.stroke();
  ctx.strokeStyle = "rgba(163,166,185,0.35)";
  ctx.strokeRect(ox + 0.5, oy + 0.5, fw - 1, fh - 1);

  // The lit wall, and a preview of the glow around the TV, kept inside the wall.
  tracePath(ctx, wall);
  ctx.fillStyle = "rgba(243,181,98,0.06)";
  ctx.fill();
  ctx.save();
  tracePath(ctx, wall);
  ctx.clip();
  const tvSize = Math.hypot(quad[1][0] - quad[0][0], quad[1][1] - quad[0][1]);
  ctx.shadowColor = "rgba(243,181,98,0.8)";
  ctx.shadowBlur = Math.max(12, tvSize * 0.22) * dpr;
  ctx.fillStyle = "rgba(243,181,98,0.9)";
  tracePath(ctx, quad);
  ctx.fill();
  ctx.fill();
  ctx.restore();

  // Centre lines, and the snap guide while one is active.
  ctx.save();
  ctx.setLineDash([4, 6]);
  ctx.strokeStyle = "rgba(163,166,185,0.28)";
  ctx.beginPath();
  ctx.moveTo(ox + fw / 2, oy);
  ctx.lineTo(ox + fw / 2, oy + fh);
  ctx.moveTo(ox, oy + fh / 2);
  ctx.lineTo(ox + fw, oy + fh / 2);
  ctx.stroke();
  ctx.restore();

  // The TV.
  tracePath(ctx, quad);
  ctx.fillStyle = "#07080c";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = edit === "tv" ? "rgba(236,235,228,0.9)" : "rgba(236,235,228,0.45)";
  ctx.stroke();
  const tvH = Math.hypot(quad[3][0] - quad[0][0], quad[3][1] - quad[0][1]);
  const size = clamp(tvH * 0.2, 11, 28);
  const [cx, cy] = centroid(quad);
  ctx.font = `600 ${size}px ${font()}`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillStyle = "rgba(236,235,228,0.55)";
  const tvW = tvSize;
  if (edit !== "tv" && tvH > 22) {
    ctx.fillText("TV", cx, cy);
  } else if (tvH > 120) {
    ctx.fillText("TV", cx, cy - Math.max(32, size * 1.5)); // above the move handle
  } else if (tvW > size * 2 + 90) {
    ctx.textAlign = "right";
    ctx.fillText("TV", cx - 28, cy); // beside the move handle
  }

  // The wall outline.
  ctx.save();
  if (edit !== "wall") ctx.setLineDash([6, 5]);
  ctx.strokeStyle = edit === "wall" ? "rgba(243,181,98,0.95)" : "rgba(243,181,98,0.45)";
  ctx.lineWidth = edit === "wall" ? 1.5 : 1;
  tracePath(ctx, wall);
  ctx.stroke();
  ctx.restore();

  if (guides.x !== null || guides.y !== null) {
    ctx.strokeStyle = "#f3b562";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    if (guides.x !== null) {
      const gx = ox + guides.x * scale;
      ctx.moveTo(gx, oy - 6);
      ctx.lineTo(gx, oy + fh + 6);
    }
    if (guides.y !== null) {
      const gy = oy + guides.y * scale;
      ctx.moveTo(ox - 6, gy);
      ctx.lineTo(ox + fw + 6, gy);
    }
    ctx.stroke();
  }

  // Handles sit over the canvas as real buttons.
  const place = (node, [x, y]) => {
    node.style.transform = `translate(${x}px, ${y}px)`;
    node.setAttribute("aria-label", `${node.dataset.label}, at x ${Math.round((x - ox) / scale)}, y ${Math.round((y - oy) / scale)}`);
  };
  dom.tv.forEach((node, i) => place(node, quad[i]));
  dom.wall.forEach((node, i) => place(node, wall[i]));
  const centre = S(model.rect ? [model.rect.cx, model.rect.cy] : centroid(model.quad));
  dom.move.style.transform = `translate(${centre[0]}px, ${centre[1]}px)`;
}
