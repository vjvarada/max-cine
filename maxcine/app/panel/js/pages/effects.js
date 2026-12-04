// Effects: overall strength, and one panel per effect layer, built from js/layers.js.
//
// Each layer saves on its own: one writer and one PATCH per layer, carrying only that layer's
// changed keys ({"layers": {"motion_grid": {"intensity": 0.3}}}; the service deep-merges). So a
// layer the service's schema does not know yet (a 422 naming it) fails alone: that panel shows
// a calm note and keeps the member's values on screen, and the other layers keep saving.

import { api } from "../api.js";
import { LAYERS } from "../layers.js";
import { configWriter, createWriter, deepMerge, serverState, store, subscribe } from "../store.js";
import { colorInput, el, note, pairField, rangeField, segmented, switchControl } from "../ui.js";
import { readConfig } from "../wire.js";

const dom = { layers: {} };
const unsupported = new Set(); // layer keys the service refused as unknown
const drafts = {}; // layer key -> what the member set, kept on screen while the service can't take it
const writers = {};

export const effectsPage = { mount };

const fix = (v) => +Number(v).toFixed(6); // drop float noise from scaling (0.15 * 100)
const defaultsOf = (layer) => Object.fromEntries(layer.controls.map((c) => [c.key, structuredClone(c.default)]));

function writerFor(layer) {
  if (!writers[layer.key]) {
    writers[layer.key] = createWriter("config", api.patchConfig, {
      merge: deepMerge,
      describe: `The ${layer.title.toLowerCase()} setting`,
      onError: (err) => {
        // Unknown to this service: the layer itself, or (an older service) the whole `layers` key.
        if (err.isUnknownKey && (err.isUnknownKey(layer.key) || err.isUnknownKey("layers"))) {
          unsupported.add(layer.key);
          render();
          return true;
        }
        return false;
      },
    });
  }
  return writers[layer.key];
}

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

  body.append(
    el(
      "div",
      { class: "stack" },
      el("section", { class: "panel", "aria-label": "Overall strength" }, dom.intensity.root),
      el(
        "div",
        { class: "cols layers" },
        LAYERS.map((layer) => layerPanel(layer)),
      ),
    ),
  );
  subscribe((state, reason) => {
    if (state && (reason === "state" || reason === "config")) render();
  });
  if (store.state) render();
}

// ── Building ──────────────────────────────────────────────────────────────────────────────

function layerPanel(layer) {
  const headId = `layer-${layer.key}-h`;
  const controls = {};
  const main = [];
  const more = [];
  let toggle = null;
  for (const c of layer.controls) {
    if (c.kind === "switch") {
      toggle = switchControl({ label: layer.title, onChange: (on) => change(layer, { [c.key]: on }, true) });
      toggle.root.setAttribute("aria-label", layer.title);
      toggle.root.querySelector(".switch-label").classList.add("visually-hidden");
      controls[c.key] = toggle;
      continue;
    }
    const ctl = buildControl(layer, c);
    controls[c.key] = ctl;
    (c.advanced ? more : main).push(ctl.root);
  }
  const noteBox = el("div", { hidden: true });
  const details = more.length
    ? el("details", { class: "more" }, el("summary", {}, "More settings"), el("div", { class: "more-body" }, more))
    : null;
  const root = el(
    "section",
    { class: "panel layer", "aria-labelledby": headId, dataset: { layer: layer.key } },
    el("div", { class: "panel-head" }, el("h2", { id: headId }, layer.title), toggle && toggle.root),
    el("p", { class: "panel-desc" }, layer.desc),
    noteBox,
    main,
    details,
  );
  dom.layers[layer.key] = { root, controls, noteBox };
  return root;
}

function buildControl(layer, c) {
  const name = `${layer.title} ${c.label.toLowerCase()}`;
  if (c.kind === "number") {
    const s = c.scale || 1;
    const toStored = (v) => fix(c.integer ? Math.round(v) : Math.round(v / c.step) * c.step);
    const f = rangeField({
      label: c.label,
      min: fix(c.min * s),
      max: fix(c.max * s),
      step: fix(c.step * s),
      inputMin: fix((c.inputMin ?? c.min) * s),
      inputMax: fix((c.inputMax ?? c.max) * s),
      unit: c.unit,
      scale: s,
      hint: c.hint,
      onInput: (v) => change(layer, { [c.key]: toStored(v) }),
      onCommit: (v) => change(layer, { [c.key]: toStored(v) }, true),
    });
    f.input.setAttribute("aria-label", name);
    f.range.setAttribute("aria-label", `${name} slider`);
    return f;
  }
  if (c.kind === "choice") {
    const seg = segmented({
      label: name,
      options: c.options,
      value: c.default,
      onChange: (v) => change(layer, { [c.key]: v }, true),
    });
    const root = el(
      "div",
      { class: "field" },
      el("div", { class: "field-head" }, el("span", { class: "field-label", "aria-hidden": "true" }, c.label), seg.root),
    );
    return { root, set: seg.set };
  }
  if (c.kind === "color") {
    const well = colorInput({
      label: name,
      onInput: (rgb) => change(layer, { [c.key]: rgb }),
      onCommit: (rgb) => change(layer, { [c.key]: rgb }, true),
    });
    const root = el(
      "div",
      { class: "field" },
      el("div", { class: "field-head" }, el("span", { class: "field-label", "aria-hidden": "true" }, c.label), well.root),
      c.hint ? el("p", { class: "hint" }, c.hint) : null,
    );
    return { root, set: well.set };
  }
  if (c.kind === "pair") {
    const p = pairField({
      label: c.label,
      labels: c.labels,
      min: c.min,
      max: c.max,
      step: c.step,
      unit: c.unit,
      hint: c.hint,
      onInput: (v) => change(layer, { [c.key]: v }),
      onCommit: (v) => change(layer, { [c.key]: v }, true),
    });
    p.inputs.forEach((i, k) => i.setAttribute("aria-label", `${name}, ${c.labels[k].toLowerCase()}`));
    return p;
  }
  if (c.kind === "palette") return paletteControl(layer, c, name);
  throw new Error(`unknown control kind ${c.kind}`);
}

/** One colour well per palette entry. The palette's length comes from the saved value. */
function paletteControl(layer, c, name) {
  const wells = el("div", { class: "palette", role: "group", "aria-label": name });
  let current = [];
  const send = (commit) => change(layer, { [c.key]: structuredClone(current) }, commit);
  function build(colors) {
    wells.replaceChildren(
      ...colors.map((rgb, i) => {
        const w = colorInput({
          label: `${name}, colour ${i + 1}`,
          onInput: (v) => {
            current[i] = v;
            send(false);
          },
          onCommit: (v) => {
            current[i] = v;
            send(true);
          },
        });
        w.set(rgb);
        return w.root;
      }),
    );
  }
  const root = el(
    "div",
    { class: "field" },
    el("div", { class: "field-head" }, el("span", { class: "field-label", "aria-hidden": "true" }, c.label), wells),
    c.hint ? el("p", { class: "hint" }, c.hint) : null,
  );
  return {
    root,
    set(colors) {
      const list = Array.isArray(colors) && colors.length ? colors : c.default;
      if (wells.contains(document.activeElement) && list.length === current.length) return;
      current = structuredClone(list);
      build(current);
    },
  };
}

// ── Saving ────────────────────────────────────────────────────────────────────────────────

/** Change some keys of one layer. While the service can't take the layer, only a commit retries. */
function change(layer, partial, commit = false) {
  if (!store.state) return;
  const k = layer.key;
  drafts[k] = { ...(drafts[k] || {}), ...structuredClone(partial) };
  const w = writerFor(layer);
  if (unsupported.has(k)) {
    render();
    if (commit) {
      w.push({ layers: { [k]: structuredClone(drafts[k]) } });
      w.flush();
    }
    return;
  }
  const patch = { layers: { [k]: partial } };
  w.push(patch, deepMerge(store.state.config, patch));
  if (commit) w.flush();
}

// ── Showing ───────────────────────────────────────────────────────────────────────────────

function render() {
  if (!store.state) return;
  const cfg = readConfig(store.state.config);
  const known = readConfig(serverState() && serverState().config).layers;
  dom.intensity.set(cfg.intensity);
  for (const layer of LAYERS) {
    const k = layer.key;
    if (k in known) unsupported.delete(k); // the service has saved this layer, so it knows it
    const off = unsupported.has(k);
    const values = { ...defaultsOf(layer), ...(cfg.layers[k] || {}), ...(off ? drafts[k] : {}) };
    const d = dom.layers[k];
    for (const c of layer.controls) {
      d.controls[c.key].set(values[c.key]);
      if (c.showIf) {
        const show = Object.entries(c.showIf).every(([key, want]) => values[key] === want);
        d.controls[c.key].root.hidden = !show;
      }
    }
    d.root.classList.toggle("is-off", values.enabled === false);
    d.root.classList.toggle("is-unavailable", off);
    d.noteBox.hidden = !off;
    d.noteBox.replaceChildren(
      ...(off
        ? [
            note(
              `${layer.title} isn't available on this Max Cine service yet. It arrives with a later update; until then changes here are not saved.`,
            ),
          ]
        : []),
    );
  }
}
