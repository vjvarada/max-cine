// The frame around the pages: hash routing, the sidebar, the status strip and the mode control.

import { leaveCalibrate, modeInfo, onModeInfo, setMode } from "./mode.js";
import { store, subscribe } from "./store.js";
import { fmt } from "./ui.js";
import { readNowPlaying, readStats } from "./wire.js";

export const PAGES = ["status", "displays", "placement", "mask", "effects", "sync", "presets"];
const TITLES = {
  status: "Status",
  displays: "Displays",
  placement: "Placement",
  mask: "Mask",
  effects: "Effects",
  sync: "Sync",
  presets: "Presets",
};
const MODE_LABEL = { idle: "Idle", live: "Live", calibrate: "Calibrating" };

const $ = (id) => document.getElementById(id);
let pages = {};
let current = null;

export function initShell(pageModules) {
  pages = pageModules;
  for (const id of PAGES) {
    const body = document.querySelector(`#page-${id} .page-body`);
    if (pages[id] && body) pages[id].mount(body);
  }

  $("btn-live").addEventListener("click", () => setMode(modeInfo().mode === "live" ? "idle" : "live"));
  $("btn-calibrate").addEventListener("click", () =>
    modeInfo().mode === "calibrate" ? leaveCalibrate() : setMode("calibrate"),
  );

  window.addEventListener("hashchange", () => route(true));
  route(false);
  subscribe(render);
  onModeInfo(renderMode);
  render(store.state, "state");
}

function route(focusHeading) {
  const wanted = (location.hash.match(/^#\/([a-z]+)/) || [])[1];
  const page = PAGES.includes(wanted) ? wanted : "status";
  if (page === current) return;
  if (current && pages[current] && pages[current].hide) pages[current].hide();
  current = page;
  for (const section of document.querySelectorAll(".page")) section.hidden = section.dataset.page !== page;
  for (const a of document.querySelectorAll(".nav a")) {
    if (a.dataset.page === page) {
      a.setAttribute("aria-current", "page");
      const nav = a.closest(".nav");
      if (nav && nav.scrollWidth > nav.clientWidth) {
        nav.scrollLeft = Math.max(0, a.offsetLeft - (nav.clientWidth - a.offsetWidth) / 2);
      }
    } else a.removeAttribute("aria-current");
  }
  document.title = `${TITLES[page]} – Max Cine`;
  if (pages[page] && pages[page].show) pages[page].show();
  if (focusHeading) {
    window.scrollTo(0, 0);
    const h = $(`h-${page}`);
    if (h) h.focus({ preventScroll: true });
  }
  updateOffline();
}

function updateOffline() {
  const offline = store.reachable === false && !store.state;
  $("offline").hidden = !offline;
  for (const section of document.querySelectorAll(".page")) {
    if (offline) section.hidden = true;
    else section.hidden = section.dataset.page !== current;
  }
}

function render(state, reason) {
  if (reason === "connection" || reason === "state") renderConnection();
  if (!state) {
    updateOffline();
    return;
  }
  if (reason === "state") updateOffline();
  renderMode(modeInfo());
  const stats = readStats(state.stats);
  $("strip-fps").innerHTML = `<b>${fmt(stats.render, 1)}</b> fps`;
  const np = readNowPlaying(state.now_playing, store.npReceivedAt);
  const npNode = $("strip-np");
  npNode.hidden = !np;
  if (np) {
    const text = np.artist ? `${np.title}, ${np.artist}` : np.title;
    npNode.querySelector(".strip-np-text").textContent = text;
    npNode.title = `Now playing: ${text}`;
  }
}

function renderConnection() {
  const node = $("connection");
  const text = node.querySelector(".connection-text");
  if (store.connection === "open") {
    node.dataset.state = "open";
    text.textContent = "Connected";
  } else if (store.reachable === false) {
    node.dataset.state = "closed";
    text.textContent = "Service offline, retrying";
  } else if (store.connection === "closed") {
    node.dataset.state = "closed";
    text.textContent = "Live updates paused, retrying";
  } else {
    node.dataset.state = "connecting";
    text.textContent = "Connecting";
  }
}

function renderMode(info) {
  const mode = info.mode;
  const pill = $("strip-mode");
  pill.dataset.mode = mode;
  pill.querySelector(".mode-label").textContent = MODE_LABEL[mode] || mode;
  pill.setAttribute("aria-label", `Mode: ${MODE_LABEL[mode] || mode}`);

  const live = $("btn-live");
  live.dataset.action = mode === "live" ? "stop" : "live";
  live.textContent = mode === "live" ? "Stop" : "Start live";
  live.setAttribute("aria-busy", String(info.busy));
  live.disabled = !store.state;

  const cal = $("btn-calibrate");
  cal.setAttribute("aria-pressed", String(mode === "calibrate"));
  cal.setAttribute("aria-busy", String(info.busy));
  cal.disabled = !store.state;

  const note = $("mode-note");
  note.hidden = !info.unavailable;
  note.textContent = info.unavailable
    ? `Live output isn't available in this build yet, so the projector stays as it was. Everything else still saves. The service said: ${info.unavailable}.`
    : "";
}
