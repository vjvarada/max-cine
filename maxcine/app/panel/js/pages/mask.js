// Mask: how far the dark zone reaches past the TV's edge (dilation) and how soft its edge is
// (feather). Both go to the wall live through the shared room-profile writer.

import { roomWriter, store, subscribe } from "../store.js";
import { el, rangeField } from "../ui.js";
import { applyProfilePatch, maskPayload, readProfile } from "../wire.js";

const dom = {};
let mask = { dilation: 0, feather: 0 };

export const maskPage = { mount, show };

function mount(body) {
  dom.dilation = rangeField({
    label: "Dark margin",
    min: 0,
    max: 64,
    step: 1,
    inputMax: 500,
    unit: "px",
    hint: "Dilation: how far past the TV's edge the projector stays dark. Raise it if light spills onto the TV's frame.",
    onInput: (v) => send({ ...mask, dilation: v }),
    onCommit: () => roomWriter.flush(),
  });
  dom.feather = rangeField({
    label: "Soft edge",
    min: 0,
    max: 128,
    step: 1,
    inputMax: 500,
    unit: "px",
    hint: "Feather: how gradually the light fades in beyond the margin. Higher hides the seam better.",
    onInput: (v) => send({ ...mask, feather: v }),
    onCommit: () => roomWriter.flush(),
  });
  dom.canvas = el("canvas", { "aria-hidden": "true", width: 560, height: 300 });
  dom.caption = el("p", { class: "mask-caption" });
  body.append(
    el(
      "div",
      { class: "cols" },
      el("section", { class: "panel", "aria-label": "Mask settings" }, dom.dilation.root, dom.feather.root),
      el("figure", { class: "mask-preview", style: "margin:0" }, dom.canvas, el("figcaption", {}, dom.caption)),
    ),
  );
  new ResizeObserver(() => draw()).observe(dom.canvas);
  subscribe((state, reason) => {
    if (state && (reason === "state" || reason === "room_profile")) render();
  });
  if (store.state) render();
}

function send(next) {
  if (!store.state) return;
  const patch = { mask: maskPayload({ dilation: Math.max(0, next.dilation), feather: Math.max(0, next.feather) }) };
  roomWriter.push(patch, applyProfilePatch(store.state.room_profile, patch));
}

function render() {
  mask = readProfile(store.state.room_profile).mask;
  dom.dilation.set(mask.dilation);
  dom.feather.set(mask.feather);
  draw();
}

function show() {
  draw();
}

/** A close-up of the TV's top-left corner: the TV, the dark margin, then the light fading in. */
function draw() {
  const c = dom.canvas;
  const dpr = window.devicePixelRatio || 1;
  const cssW = c.clientWidth || 560;
  const cssH = Math.round(cssW * 0.54);
  if (c.width !== Math.round(cssW * dpr)) {
    c.width = Math.round(cssW * dpr);
    c.height = Math.round(cssH * dpr);
    c.style.height = `${cssH}px`;
  }
  const ctx = c.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const span = 220; // projector px shown across the preview
  const k = cssW / span;
  const tvX = cssW * 0.42;
  const tvY = cssH * 0.42;
  const d = mask.dilation * k;
  const f = mask.feather * k;

  // The lit wall.
  const wall = ctx.createLinearGradient(0, 0, cssW, cssH);
  wall.addColorStop(0, "#5a4426");
  wall.addColorStop(1, "#3b2d1c");
  ctx.fillStyle = wall;
  ctx.fillRect(0, 0, cssW, cssH);

  // The dark zone: TV plus margin, blurred by the feather.
  ctx.save();
  ctx.fillStyle = "#0c0d14";
  ctx.shadowColor = "#0c0d14";
  ctx.shadowBlur = f * dpr;
  for (let i = 0; i < 3; i++) ctx.fillRect(tvX - d, tvY - d, cssW * 2, cssH * 2);
  ctx.restore();

  // The TV.
  ctx.fillStyle = "#07080c";
  ctx.fillRect(tvX, tvY, cssW, cssH);
  ctx.strokeStyle = "rgba(236,235,228,0.85)";
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(tvX, cssH);
  ctx.lineTo(tvX, tvY);
  ctx.lineTo(cssW, tvY);
  ctx.stroke();

  // Margin outline.
  if (d > 1) {
    ctx.save();
    ctx.setLineDash([3, 4]);
    ctx.strokeStyle = "rgba(243,181,98,0.7)";
    ctx.beginPath();
    ctx.moveTo(tvX - d, cssH);
    ctx.lineTo(tvX - d, tvY - d);
    ctx.lineTo(cssW, tvY - d);
    ctx.stroke();
    ctx.restore();
  }
  ctx.fillStyle = "rgba(236,235,228,0.6)";
  ctx.font = `600 14px ${getComputedStyle(document.documentElement).getPropertyValue("--font").trim() || "system-ui"}`;
  ctx.fillText("TV", tvX + 14, tvY + 24);

  dom.caption.textContent = `Close-up of the TV's top-left corner. Dark margin ${Math.round(mask.dilation)} px, soft edge ${Math.round(mask.feather)} px.`;
}
