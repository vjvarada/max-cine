// Effects: overall strength, and the glow and edge-extension layers (on or off, intensity,
// smoothing). `layers.*` arrives with a later slice; until the service knows it, a PATCH is
// refused with a 422 and the page says so gently, keeping what the member set on screen.

import { api } from "../api.js";
import { configWriter, createWriter, serverState, store, subscribe } from "../store.js";
import { el, note, rangeField, switchControl } from "../ui.js";
import { LAYER_DEFAULTS, readConfig } from "../wire.js";

const LAYERS = [
  {
    key: "glow",
    title: "Glow",
    desc: "Soft light that spills from the TV onto the wall, in the picture's colours.",
  },
  {
    key: "edge_extend",
    title: "Edge extension",
    desc: "Stretches the picture's own edges outward, so the image seems to carry on past the TV.",
  },
];

const dom = { layers: {} };
let unsupported = false;
let draft = null; // what the member set while the service could not take it

const layersWriter = createWriter("config", api.patchConfig, {
  describe: "That effect setting",
  onError: (err) => {
    if (err.isUnknownKey && err.isUnknownKey("layers")) {
      unsupported = true;
      render();
      return true;
    }
    return false;
  },
});

export const effectsPage = { mount };

function mount(body) {
  dom.intensity = rangeField({
    label: "Overall strength",
    min: 0,
    max: 100,
    step: 1,
    scale: 100,
    unit: "%",
    hint: "Scales every effect on the wall at once.",
    onInput: (v) => {
      const intensity = Math.round(v * 100) / 100;
      configWriter.push({ intensity }, { ...store.state.config, intensity });
    },
    onCommit: () => configWriter.flush(),
  });
  dom.note = el("div");

  const panels = LAYERS.map((layer) => layerPanel(layer));
  body.append(
    el(
      "div",
      { class: "stack" },
      el("section", { class: "panel", "aria-label": "Overall strength" }, dom.intensity.root),
      dom.note,
      el("div", { class: "cols" }, panels),
    ),
  );
  subscribe((state, reason) => {
    if (state && (reason === "state" || reason === "config")) render();
  });
  if (store.state) render();
}

function layerPanel({ key, title, desc }) {
  const headId = `layer-${key}-h`;
  const toggle = switchControl({ label: `${title} on`, onChange: (on) => change(key, { enabled: on }, true) });
  toggle.root.setAttribute("aria-label", `${title}`);
  toggle.root.querySelector(".switch-label").classList.add("visually-hidden");
  const intensity = rangeField({
    label: "Intensity",
    min: 0,
    max: 100,
    step: 1,
    scale: 100,
    unit: "%",
    onInput: (v) => change(key, { intensity: Math.round(v * 100) / 100 }),
    onCommit: commit,
  });
  const smoothing = rangeField({
    label: "Smoothing",
    min: 0,
    max: 1000,
    step: 10,
    inputMax: 5000,
    unit: "ms",
    hint: "Higher is calmer. Lower follows the picture faster.",
    onInput: (v) => change(key, { smoothing_ms: Math.round(v) }),
    onCommit: commit,
  });
  intensity.input.setAttribute("aria-label", `${title} intensity`);
  intensity.range.setAttribute("aria-label", `${title} intensity slider`);
  smoothing.input.setAttribute("aria-label", `${title} smoothing`);
  smoothing.range.setAttribute("aria-label", `${title} smoothing slider`);
  const root = el(
    "section",
    { class: "panel", "aria-labelledby": headId },
    el("div", { class: "panel-head" }, el("h2", { id: headId }, title), toggle.root),
    el("p", { class: "panel-desc" }, desc),
    intensity.root,
    smoothing.root,
  );
  dom.layers[key] = { root, toggle, intensity, smoothing };
  return root;
}

function currentLayers() {
  if (unsupported && draft) return structuredClone(draft);
  const cfg = readConfig(store.state && store.state.config);
  return { ...structuredClone(cfg.rawLayers), glow: cfg.layers.glow, edge_extend: cfg.layers.edge_extend };
}

/** Change one layer. While the service cannot take layers, only a release (commit) retries. */
function change(key, partial, commit = false) {
  if (!store.state) return;
  const layers = currentLayers();
  layers[key] = { ...LAYER_DEFAULTS[key], ...layers[key], ...partial };
  draft = layers;
  if (unsupported) {
    render();
    if (commit) {
      layersWriter.push({ layers });
      layersWriter.flush();
    }
    return;
  }
  layersWriter.push({ layers }, { ...store.state.config, layers });
  if (commit) layersWriter.flush();
}

function commit() {
  if (unsupported && draft) {
    layersWriter.push({ layers: structuredClone(draft) });
  }
  layersWriter.flush();
}

function render() {
  if (!store.state) return;
  const cfg = readConfig(store.state.config);
  const server = serverState();
  if (server && readConfig(server.config).hasLayers) unsupported = false; // the service knows layers now
  dom.intensity.set(cfg.intensity);
  const layers = unsupported && draft ? draft : cfg.layers;
  for (const { key } of LAYERS) {
    const l = { ...LAYER_DEFAULTS[key], ...layers[key] };
    const d = dom.layers[key];
    d.toggle.set(l.enabled);
    d.intensity.set(l.intensity);
    d.smoothing.set(l.smoothing_ms);
    d.root.classList.toggle("is-off", !l.enabled);
  }
  dom.note.hidden = !unsupported;
  dom.note.replaceChildren(
    ...(unsupported
      ? [
          note(
            "Glow and edge extension settings aren't available on this Max Cine service yet. They arrive with a later update; until then these controls are not saved.",
          ),
        ]
      : []),
  );
}
