// Status: now playing, and how smoothly the wall keeps up. Live over the WebSocket.

import { store, subscribe } from "../store.js";
import { el, fmt, fmtTime, svg } from "../ui.js";
import { positionNow, readNowPlaying, readStats } from "../wire.js";

const HISTORY = 60; // samples: 30 s at 2 Hz
const MODE_TEXT = {
  idle: "Idle. The projector is dark until you start live or calibrate.",
  live: "Live. The wall follows what plays on the TV.",
  calibrate: "Calibrating. The wall shows a grid and the TV's outline.",
};
const STATUS_TEXT = {
  playing: "Playing",
  paused: "Paused",
  stopped: "Stopped",
  changing: "Changing",
  opened: "Opened",
  closed: "Closed",
  unknown: "Now playing",
};

const dom = {};
const history = { render: [], capture: [] };
let np = null;
let ticker = null;

export const statusPage = { mount, show, hide };

function mount(body) {
  dom.kicker = el("p", { class: "now-kicker" });
  dom.title = el("h2", { class: "now-title" });
  dom.artist = el("p", { class: "now-artist" });
  dom.bar = el("span");
  dom.pos = el("span");
  dom.dur = el("span");
  dom.progress = el(
    "div",
    { class: "now-progress" },
    el("div", { class: "bar", role: "presentation" }, dom.bar),
    el("div", { class: "now-times" }, dom.pos, dom.dur),
  );
  dom.now = el("section", { class: "now", "aria-label": "Now playing" }, dom.kicker, dom.title, dom.artist, dom.progress);

  dom.metrics = {
    render: metric("Wall frames per second", "fps", true),
    capture: metric("TV capture rate", "fps", true),
    p99: metric("Slowest frames (99th percentile)", "ms", false),
    dropped: metric("Dropped frames", "", false),
  };
  dom.mode = el("p", { class: "mode-summary" });

  body.append(
    dom.now,
    el(
      "section",
      { class: "metrics", "aria-label": "Performance" },
      Object.values(dom.metrics).map((m) => m.root),
    ),
    dom.mode,
  );
  subscribe(onState);
  if (store.state) onState(store.state, "state");
}

function metric(label, unit, withSpark) {
  const value = el("span", { class: "metric-value" });
  const line = withSpark ? svg("polyline", { points: "" }) : null;
  const spark = withSpark
    ? svg("svg", { viewBox: `0 0 ${HISTORY - 1} 30`, preserveAspectRatio: "none", "aria-hidden": "true" }, line)
    : null;
  const root = el("div", { class: "metric" }, el("span", { class: "metric-label" }, label), value, spark);
  return {
    root,
    set(v, digits) {
      value.textContent = fmt(v, digits);
      if (unit) value.append(el("small", {}, unit));
    },
    spark(values, max) {
      if (!line) return;
      const top = Math.max(max, 1);
      const pts = values.map((v, i) => `${i + (HISTORY - values.length)},${(30 - (v / top) * 27).toFixed(1)}`);
      line.setAttribute("points", pts.join(" "));
    },
  };
}

function onState(state, reason) {
  if (!state || reason === "connection" || reason === "config" || reason === "room_profile") return;
  const s = readStats(state.stats);
  if (reason === "stats") {
    for (const key of ["render", "capture"]) {
      history[key].push(s[key]);
      if (history[key].length > HISTORY) history[key].shift();
    }
  }
  dom.metrics.render.set(s.render, 1);
  dom.metrics.capture.set(s.capture, 1);
  dom.metrics.p99.set(s.p99, 1);
  dom.metrics.dropped.set(s.dropped, 0);
  dom.metrics.render.spark(history.render, 65);
  dom.metrics.capture.spark(history.capture, 65);
  dom.mode.textContent = MODE_TEXT[state.mode] || "";
  if (reason === "state") {
    np = readNowPlaying(state.now_playing, store.npReceivedAt);
    renderNowPlaying();
  }
}

function renderNowPlaying() {
  dom.now.classList.toggle("now-empty", !np);
  if (!np) {
    dom.kicker.textContent = "Nothing playing";
    dom.title.textContent = "Start something on the TV";
    dom.artist.textContent = "A film or video playing in a browser or app shows up here.";
    dom.progress.hidden = true;
    return;
  }
  dom.kicker.replaceChildren(
    el("span", {}, STATUS_TEXT[np.status] || np.status),
    np.app ? el("span", { class: "now-badge" }, np.app) : null,
    np.youtubeId ? el("span", { class: "now-badge" }, "YouTube") : null,
  );
  dom.title.textContent = np.title;
  dom.artist.textContent = np.artist;
  dom.artist.hidden = !np.artist;
  dom.progress.hidden = false;
  tick();
}

function tick() {
  if (!np) return;
  const pos = positionNow(np);
  dom.pos.textContent = fmtTime(pos);
  dom.dur.textContent = np.duration ? fmtTime(np.duration) : "Live";
  dom.bar.style.width = np.duration ? `${(pos / np.duration) * 100}%` : "0";
}

function show() {
  if (!ticker) ticker = setInterval(tick, 500);
}

function hide() {
  clearInterval(ticker);
  ticker = null;
}
