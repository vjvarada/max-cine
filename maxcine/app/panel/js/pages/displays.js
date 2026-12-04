// Displays: list the outputs and pick which is the TV and which is the projector.
// Saves with PUT /api/config/display_roles as soon as both roles point at different outputs.

import { api, describeError } from "../api.js";
import { patchState, refresh, socketDown, store, subscribe } from "../store.js";
import { el, note, svg, toast } from "../ui.js";
import { connectorLabel, describeMatch, displayName, matchFor, readConfig, readDisplay, roleMatches } from "../wire.js";

const ROLE_TEXT = { tv: "TV", projector: "Projector" };
const dom = {};
let pick = null; // {tv: index | null, projector: index | null} while unsaved, else null
let saving = false;

export const displaysPage = { mount };

function mount(body) {
  dom.map = el("div", { class: "arrangement", "aria-hidden": "true" });
  dom.notes = el("div", { class: "stack" });
  dom.list = el("div", { class: "outputs" });
  dom.refresh = el("button", { type: "button", class: "btn btn-small" }, "Look for displays again");
  dom.refresh.addEventListener("click", reload);
  dom.status = el("p", { class: "hint", "aria-live": "polite" });
  body.append(
    el("div", { class: "stack" }, dom.map, dom.notes),
    dom.list,
    el("div", { class: "displays-foot" }, dom.status, dom.refresh),
  );
  subscribe((state, reason) => {
    if (state && (reason === "state" || reason === "config")) render();
  });
  if (store.state) render();
}

const outputs = () => ((store.state && store.state.displays) || []).map(readDisplay);

/** Which output each saved role picks: an index, or null with the reason. */
function savedRoles(list) {
  const roles = readConfig(store.state && store.state.config).roles;
  const out = {};
  for (const role of ["tv", "projector"]) {
    const found = list.map((d, i) => (roleMatches(roles[role], d) ? i : -1)).filter((i) => i >= 0);
    out[role] = found.length === 1 ? found[0] : null;
    out[`${role}Problem`] = !roles[role]
      ? ""
      : found.length === 0
        ? `The saved ${ROLE_TEXT[role].toLowerCase()} (${describeMatch(roles[role])}) isn't connected.`
        : found.length > 1
          ? `The saved ${ROLE_TEXT[role].toLowerCase()} (${describeMatch(roles[role])}) matches more than one display.`
          : "";
  }
  return out;
}

function render() {
  const list = outputs();
  const saved = savedRoles(list);
  const roles = pick || { tv: saved.tv, projector: saved.projector };

  const problems = pick ? [] : [saved.tvProblem, saved.projectorProblem].filter(Boolean);
  dom.notes.hidden = problems.length === 0;
  dom.notes.replaceChildren(...problems.map((t) => note(`${t} Pick one below.`)));
  renderMap(list, roles);

  if (!list.length) {
    dom.list.replaceChildren(el("p", { class: "empty" }, "No displays found. Check the cables, then look again."));
  } else {
    dom.list.replaceChildren(...list.map((d, i) => card(d, i, roles)));
  }
  if (pick && (pick.tv === null || pick.projector === null)) {
    dom.status.textContent = pick.tv === null ? "Now pick the TV." : "Now pick the projector.";
  } else if (!pick) {
    dom.status.textContent = "";
  }
}

function card(d, i, roles) {
  const isTv = roles.tv === i;
  const isProj = roles.projector === i;
  const facts = [
    `${connectorLabel(d.connector)}, ${d.native.w} × ${d.native.h}${d.native.hz ? ` at ${Math.round(d.native.hz)} Hz` : ""}`,
    `Scale ${Math.round(d.scale * 100)}%${d.rotation ? `, rotated ${d.rotation}°` : ""}`,
    d.device.replace(/^\\\\\.\\/, ""),
  ];
  const button = (role, pressed) => {
    const b = el(
      "button",
      { type: "button", class: "btn btn-small", "aria-pressed": String(pressed), dataset: { role }, disabled: saving },
      role === "tv" ? "Use as TV" : "Use as projector",
    );
    b.addEventListener("click", () => assign(role, i));
    return b;
  };
  const name = displayName(d);
  return el(
    "article",
    { class: `panel output${isTv ? " is-tv" : ""}${isProj ? " is-projector" : ""}`, "aria-label": name },
    el(
      "h2",
      { class: "output-name" },
      name,
      isTv ? el("span", { class: "role-tag", dataset: { role: "tv" } }, "TV") : null,
      isProj ? el("span", { class: "role-tag", dataset: { role: "projector" } }, "Projector") : null,
    ),
    el("div", { class: "output-facts" }, facts.map((f) => el("span", {}, f))),
    d.hint ? el("p", { class: "hint" }, `Hint: ${d.hint}`) : null,
    el("div", { class: "role-buttons", role: "group", "aria-label": `Role of ${name}` }, button("tv", isTv), button("projector", isProj)),
  );
}

function renderMap(list, roles) {
  if (!list.length) {
    dom.map.hidden = true;
    return;
  }
  dom.map.hidden = false;
  const minX = Math.min(...list.map((d) => d.bounds.x));
  const minY = Math.min(...list.map((d) => d.bounds.y));
  const maxX = Math.max(...list.map((d) => d.bounds.x + d.bounds.w));
  const maxY = Math.max(...list.map((d) => d.bounds.y + d.bounds.h));
  const gap = (maxX - minX) * 0.012;
  const groups = list.map((d, i) => {
    const cls = `out${roles.tv === i ? " is-tv" : ""}${roles.projector === i ? " is-projector" : ""}`;
    const label = roles.tv === i ? "TV" : roles.projector === i ? "Projector" : displayName(d);
    const fontSize = Math.max((maxX - minX) / 60, Math.min(d.bounds.w, d.bounds.h) / 9);
    return svg(
      "g",
      { class: cls },
      svg("rect", {
        x: d.bounds.x - minX + gap / 2,
        y: d.bounds.y - minY + gap / 2,
        width: Math.max(d.bounds.w - gap, 1),
        height: Math.max(d.bounds.h - gap, 1),
        rx: gap,
      }),
      svg(
        "text",
        {
          x: d.bounds.x - minX + d.bounds.w / 2,
          y: d.bounds.y - minY + d.bounds.h / 2,
          "text-anchor": "middle",
          "dominant-baseline": "middle",
          style: `font-size:${fontSize}px`,
        },
        label,
      ),
    );
  });
  dom.map.replaceChildren(
    svg("svg", { viewBox: `0 0 ${maxX - minX} ${maxY - minY}`, preserveAspectRatio: "xMidYMid meet" }, groups),
  );
}

async function assign(role, i) {
  if (saving) return;
  const list = outputs();
  const saved = savedRoles(list);
  const next = pick ? { ...pick } : { tv: saved.tv, projector: saved.projector };
  const other = role === "tv" ? "projector" : "tv";
  if (next[role] === i) return;
  if (next[other] === i) next[other] = next[role]; // swap
  next[role] = i;
  pick = next;
  render();
  if (next.tv === null || next.projector === null || next.tv === next.projector) return;

  // Keep the saved match of a role that still points at the same output; write a new one otherwise.
  const savedMatch = readConfig(store.state.config).roles;
  const keep = (r) => (saved[r] === next[r] && savedMatch[r] ? savedMatch[r] : matchFor(list[next[r]], list));
  const body = { tv: keep("tv"), projector: keep("projector") };
  saving = true;
  dom.status.textContent = "Saving…";
  try {
    const config = await api.putDisplayRoles(body);
    pick = null;
    if (config && typeof config === "object" && config.display_roles) patchState({ config });
    dom.status.textContent = "";
    toast(`Saved. ${displayName(list[next.tv])} is the TV and ${displayName(list[next.projector])} is the projector.`, "ok");
    if (socketDown()) refresh();
  } catch (err) {
    pick = null;
    toast(describeError(err, "Saving the displays"), "error");
    refresh(["config"]);
  } finally {
    saving = false;
    render();
  }
}

async function reload() {
  dom.refresh.setAttribute("aria-busy", "true");
  try {
    const displays = await api.displays();
    if (Array.isArray(displays)) patchState({ displays });
    dom.status.textContent = `Found ${displays.length} display${displays.length === 1 ? "" : "s"}.`;
  } catch (err) {
    toast(describeError(err, "Looking for displays"), "error");
  } finally {
    dom.refresh.removeAttribute("aria-busy");
  }
}
