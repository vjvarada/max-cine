// Presets: save the current settings under a name, apply one, delete one.
// A preset holds the config (effects, sync, displays), never the placement.

import { api, describeError } from "../api.js";
import { patchState, refresh, socketDown, store, subscribe } from "../store.js";
import { el, toast } from "../ui.js";
import { readPresetNames } from "../wire.js";

const NAME_RE = /^[A-Za-z0-9][A-Za-z0-9 _-]{0,63}$/;
const dom = {};
let confirmDelete = null; // name awaiting a second click
let confirmTimer = null;
let busy = false;
let keepFocus = null; // the button to refocus once a re-render enables it again

export const presetsPage = { mount };

function mount(body) {
  dom.input = el("input", {
    type: "text",
    id: "preset-name",
    maxlength: 64,
    autocomplete: "off",
    placeholder: "Movie night",
    "aria-describedby": "preset-help preset-error",
  });
  dom.save = el("button", { type: "submit", class: "btn" }, "Save preset");
  dom.error = el("p", { class: "preset-error", id: "preset-error", "aria-live": "polite" });
  dom.input.addEventListener("input", () => {
    dom.error.textContent = "";
    dom.input.removeAttribute("aria-invalid");
    renderSaveLabel();
  });
  const form = el(
    "form",
    { class: "preset-form", novalidate: true },
    el("div", { class: "num" }, el("label", { for: "preset-name" }, "Name")),
    dom.input,
    dom.save,
  );
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    save();
  });
  dom.list = el("ul", { class: "preset-list", "aria-label": "Saved presets" });
  body.append(
    el(
      "div",
      { class: "cols" },
      el(
        "section",
        { class: "panel", "aria-labelledby": "preset-save-h" },
        el("h2", { id: "preset-save-h", class: "panel-head" }, "Save the current settings"),
        el(
          "p",
          { class: "panel-desc", id: "preset-help" },
          "A preset keeps your effects, sync and display choices. Placement and the mask stay as they are. Use letters, numbers, spaces, - and _.",
        ),
        form,
        dom.error,
      ),
      el("section", { class: "panel", "aria-labelledby": "preset-list-h" }, el("h2", { id: "preset-list-h", class: "panel-head" }, "Saved"), dom.list),
    ),
  );
  subscribe((state, reason) => {
    if (state && reason === "state") render();
  });
  if (store.state) render();
}

const names = () => readPresetNames(store.state && store.state.presets);

function renderSaveLabel() {
  const name = dom.input.value.trim();
  dom.save.textContent = name && names().includes(name) ? "Replace preset" : "Save preset";
}

function render() {
  renderSaveLabel();
  const active = document.activeElement;
  const focusKey = (active && active.dataset && active.dataset.key) || (active === document.body ? keepFocus : null);
  renderList();
  keepFocus = focusKey;
  if (focusKey) {
    const again = [...dom.list.querySelectorAll("[data-key]")].find((b) => b.dataset.key === focusKey);
    if (again && !again.disabled) {
      again.focus();
      keepFocus = null;
    } else if (!again) {
      keepFocus = null;
      dom.input.focus();
    }
  }
}

function renderList() {
  const list = names();
  if (!list.length) {
    dom.list.replaceChildren(el("li", { class: "empty" }, "No presets yet. Set things up the way you like, then save them here."));
    return;
  }
  dom.list.replaceChildren(
    ...list.map((name) => {
      const apply = el("button", { type: "button", class: "btn btn-small", disabled: busy, dataset: { key: `apply:${name}` } }, "Apply");
      apply.setAttribute("aria-label", `Apply ${name}`);
      apply.addEventListener("click", () => applyPreset(name));
      const confirming = confirmDelete === name;
      const del = el(
        "button",
        { type: "button", class: "btn btn-small btn-danger", disabled: busy, dataset: { confirm: String(confirming), key: `delete:${name}` } },
        confirming ? "Confirm delete" : "Delete",
      );
      del.setAttribute("aria-label", confirming ? `Confirm deleting ${name}` : `Delete ${name}`);
      del.addEventListener("click", () => deletePreset(name));
      return el(
        "li",
        {},
        el("span", { class: "preset-name" }, name),
        el("span", { class: "preset-actions" }, apply, del),
      );
    }),
  );
}

async function run(action, fn) {
  busy = true;
  render();
  try {
    await fn();
    if (socketDown()) await refresh();
    return true;
  } catch (err) {
    toast(describeError(err, action), "error");
    return false;
  } finally {
    busy = false;
    render();
  }
}

async function save() {
  const name = dom.input.value.trim();
  if (!NAME_RE.test(name)) {
    dom.input.setAttribute("aria-invalid", "true");
    dom.error.textContent = name
      ? "Use up to 64 letters, numbers, spaces, - or _, starting with a letter or number."
      : "Give the preset a name.";
    dom.input.focus();
    return;
  }
  const replacing = names().includes(name);
  const ok = await run("Saving the preset", async () => {
    await api.savePreset(name);
    if (!names().includes(name)) patchState({ presets: [...names(), name].sort() });
  });
  if (ok) {
    dom.input.value = "";
    renderSaveLabel();
    toast(replacing ? `Replaced “${name}”.` : `Saved “${name}”.`, "ok");
  }
}

async function applyPreset(name) {
  const ok = await run("Applying the preset", async () => {
    const config = await api.applyPreset(name);
    if (config && typeof config === "object" && "delay_frames" in config) patchState({ config });
  });
  if (ok) toast(`Applied “${name}”.`, "ok");
}

async function deletePreset(name) {
  if (confirmDelete !== name) {
    confirmDelete = name;
    clearTimeout(confirmTimer);
    confirmTimer = setTimeout(() => {
      confirmDelete = null;
      render();
    }, 4000);
    render();
    return;
  }
  confirmDelete = null;
  clearTimeout(confirmTimer);
  const ok = await run("Deleting the preset", async () => {
    await api.deletePreset(name);
    patchState({ presets: names().filter((n) => n !== name) });
  });
  if (ok) toast(`Deleted “${name}”.`, "ok");
}
