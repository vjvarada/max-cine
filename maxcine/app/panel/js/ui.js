// Small DOM helpers and the panel's shared controls. No dependency on the store.

let uid = 0;
export const nextId = (prefix = "f") => `${prefix}-${++uid}`;

/** el("div", {class: "x", onclick: fn}, child, "text") */
export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k === "html") node.innerHTML = v;
    else if (k.startsWith("on") && typeof v === "function") node.addEventListener(k.slice(2), v);
    else if (k === "dataset") Object.assign(node.dataset, v);
    else node.setAttribute(k, v === true ? "" : String(v));
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return node;
}

const SVG_NS = "http://www.w3.org/2000/svg";
export function svg(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) node.setAttribute(k, String(v));
  for (const c of children.flat()) if (c) node.append(c instanceof Node ? c : document.createTextNode(String(c)));
  return node;
}

// ── Toasts ────────────────────────────────────────────────────────────────────────────────

let lastToast = { text: "", at: 0 };

/** A short message in the corner. kind: info | ok | error. Repeats within 2 s are dropped. */
export function toast(text, kind = "info") {
  const host = document.getElementById("toasts");
  if (!host) return;
  const now = Date.now();
  if (text === lastToast.text && now - lastToast.at < 2000) return;
  lastToast = { text, at: now };
  const node = el("div", { class: "toast", role: kind === "error" ? "alert" : "status", dataset: { kind } }, text);
  host.append(node);
  while (host.children.length > 3) host.firstElementChild.remove();
  setTimeout(() => node.remove(), kind === "error" ? 7000 : 3500);
}

// ── Formatting ────────────────────────────────────────────────────────────────────────────

export function fmt(v, digits = 0) {
  if (typeof v !== "number" || !Number.isFinite(v)) return "–";
  return v.toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function fmtTime(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) return "–:––";
  const s = Math.max(0, Math.floor(seconds));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const ss = String(s % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${m}:${ss}`;
}

const decimals = (step) => (String(step).includes(".") ? String(step).split(".")[1].length : 0);

function setFill(range) {
  const min = Number(range.min);
  const max = Number(range.max);
  const pct = max > min ? ((Number(range.value) - min) / (max - min)) * 100 : 0;
  range.style.setProperty("--fill", `${Math.min(100, Math.max(0, pct))}%`);
}

// ── Slider + number field ─────────────────────────────────────────────────────────────────

/**
 * A labelled slider with a number box, both in sync.
 * `scale` maps the stored value to what is shown (100 shows 0..1 as a percentage).
 * onInput(value) fires while it moves; onCommit(value) when it is released or the box is left.
 */
export function rangeField({ label, min, max, step = 1, unit = "", scale = 1, hint, inputMax, inputMin, onInput, onCommit }) {
  const id = nextId("range");
  const digits = decimals(step);
  const numBox = el("input", {
    type: "number",
    id: `${id}-n`,
    min: inputMin ?? min,
    max: inputMax ?? max,
    step,
    inputmode: digits ? "decimal" : "numeric",
  });
  const range = el("input", { type: "range", id, min, max, step, "aria-label": `${label} slider` });
  const hintNode = hint ? el("p", { class: "hint", id: `${id}-h` }, hint) : null;
  if (hintNode) {
    range.setAttribute("aria-describedby", hintNode.id);
    numBox.setAttribute("aria-describedby", hintNode.id);
  }
  const root = el(
    "div",
    { class: "field" },
    el("div", { class: "field-head" }, el("label", { for: numBox.id }, label), el("span", { class: "field-value" }, numBox, unit)),
    range,
    hintNode,
  );

  const toStored = (shown) => shown / scale;
  const clampShown = (v) => Math.min(Number(numBox.max), Math.max(Number(numBox.min), v));

  range.addEventListener("input", () => {
    const shown = Number(range.value);
    numBox.value = shown.toFixed(digits);
    setFill(range);
    if (onInput) onInput(toStored(shown));
  });
  range.addEventListener("change", () => onCommit && onCommit(toStored(Number(range.value))));
  numBox.addEventListener("input", () => {
    if (numBox.value === "" || !Number.isFinite(Number(numBox.value))) {
      numBox.setAttribute("aria-invalid", "true");
      return;
    }
    numBox.removeAttribute("aria-invalid");
    const shown = clampShown(Number(numBox.value));
    range.value = String(shown);
    setFill(range);
    if (onInput) onInput(toStored(shown));
  });
  numBox.addEventListener("change", () => {
    if (numBox.value === "" || !Number.isFinite(Number(numBox.value))) return;
    const shown = clampShown(Number(numBox.value));
    numBox.value = shown.toFixed(digits);
    numBox.removeAttribute("aria-invalid");
    if (onCommit) onCommit(toStored(shown));
  });

  return {
    root,
    range,
    input: numBox,
    /** Show a stored value. A box the member is typing in is left alone. */
    set(value) {
      const shown = value * scale;
      if (document.activeElement !== numBox) numBox.value = Number(shown).toFixed(digits);
      range.value = String(shown);
      setFill(range);
    },
  };
}

// ── Switch ────────────────────────────────────────────────────────────────────────────────

export function switchControl({ label, onChange }) {
  const button = el(
    "button",
    { type: "button", class: "switch", role: "switch", "aria-checked": "false" },
    el("span", { class: "switch-track", "aria-hidden": "true" }),
    el("span", { class: "switch-label" }, label),
  );
  button.addEventListener("click", () => {
    const next = button.getAttribute("aria-checked") !== "true";
    button.setAttribute("aria-checked", String(next));
    if (onChange) onChange(next);
  });
  return {
    root: button,
    set(on) {
      button.setAttribute("aria-checked", String(!!on));
    },
  };
}

// ── Segmented control (a group of pressed / unpressed buttons) ───────────────────────────

export function segmented({ label, options, value, onChange }) {
  const group = el("div", { class: "segmented", role: "group", "aria-label": label });
  const buttons = options.map(([key, text]) => {
    const b = el("button", { type: "button", "aria-pressed": String(key === value), dataset: { value: key } }, text);
    b.addEventListener("click", () => {
      set(key);
      if (onChange) onChange(key);
    });
    group.append(b);
    return b;
  });
  function set(key) {
    for (const b of buttons) b.setAttribute("aria-pressed", String(b.dataset.value === key));
  }
  return { root: group, set };
}

export function note(text) {
  return el("p", { class: "note", role: "status" }, text);
}

// ── Colours: the service stores [r, g, b] in 0..1 ───────────────────────────────────────

export function rgbToHex(rgb) {
  const c = Array.isArray(rgb) && rgb.length === 3 ? rgb : [1, 1, 1];
  const byte = (v) => Math.round(Math.min(1, Math.max(0, Number(v) || 0)) * 255);
  return `#${c.map((v) => byte(v).toString(16).padStart(2, "0")).join("")}`;
}

export function hexToRgb(hex) {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex || "");
  if (!m) return [1, 1, 1];
  return m.slice(1).map((h) => Math.round((parseInt(h, 16) / 255) * 1000) / 1000);
}

/** A colour well. onInput(rgb) while it changes; onCommit(rgb) when the picker closes. */
export function colorInput({ label, onInput, onCommit }) {
  const input = el("input", { type: "color", class: "swatch", "aria-label": label });
  input.addEventListener("input", () => onInput && onInput(hexToRgb(input.value)));
  input.addEventListener("change", () => onCommit && onCommit(hexToRgb(input.value)));
  return {
    root: input,
    set(rgb) {
      input.value = rgbToHex(rgb);
    },
  };
}

// ── A [low, high] pair of numbers ───────────────────────────────────────────────────────

/** Two number boxes that must stay in order. onInput / onCommit get [low, high] when valid. */
export function pairField({ label, labels = ["Low", "High"], min, max, step, unit = "", hint, onInput, onCommit }) {
  const id = nextId("pair");
  const hintNode = hint ? el("p", { class: "hint", id: `${id}-h` }, hint) : null;
  const error = el("p", { class: "field-error", id: `${id}-e`, "aria-live": "polite" });
  const box = (i) =>
    el("input", {
      type: "number",
      id: `${id}-${i}`,
      min,
      max,
      step,
      inputmode: "decimal",
      "aria-describedby": hintNode ? hintNode.id : null,
      "aria-errormessage": error.id,
    });
  const inputs = [box(0), box(1)];
  const read = () => {
    const v = inputs.map((i) => Number(i.value));
    const filled = inputs.every((i) => i.value !== "" && Number.isFinite(Number(i.value)));
    const inRange = filled && v.every((x) => x >= Number(min) && x <= Number(max));
    const ok = inRange && v[0] <= v[1];
    for (const i of inputs) i.setAttribute("aria-invalid", String(!ok));
    error.textContent = ok
      ? ""
      : !inRange
        ? `Use numbers from ${min} to ${max}.`
        : `${labels[0]} can't be more than ${labels[1].toLowerCase()}.`;
    return ok ? v : null;
  };
  for (const i of inputs) {
    i.addEventListener("input", () => {
      const v = read();
      if (v && onInput) onInput(v);
    });
    i.addEventListener("change", () => {
      const v = read();
      if (v && onCommit) onCommit(v);
    });
  }
  const cell = (i) =>
    el(
      "div",
      { class: "num" },
      el("label", { for: inputs[i].id }, labels[i]),
      el("span", { class: "field-value" }, inputs[i], unit),
    );
  const root = el(
    "div",
    { class: "field pair", role: "group", "aria-labelledby": `${id}-l` },
    el("div", { class: "field-head" }, el("span", { class: "field-label", id: `${id}-l` }, label)),
    el("div", { class: "pair-grid" }, cell(0), cell(1)),
    error,
    hintNode,
  );
  return {
    root,
    inputs,
    set(pair) {
      if (inputs.includes(document.activeElement)) return;
      const p = Array.isArray(pair) ? pair : [];
      inputs.forEach((i, k) => {
        i.value = p[k] === undefined ? "" : String(p[k]);
        i.removeAttribute("aria-invalid");
      });
      error.textContent = "";
    },
  };
}
