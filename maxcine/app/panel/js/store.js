// The panel's copy of the service state, kept live over the WebSocket, plus the write path.
//
// While the member edits a section (a drag, a slider), that section is "held": the local value
// wins over state echoes from the server, so handles never jump back mid-drag. When the writes
// settle, the panel takes the server's answer again.

import { api, describeError } from "./api.js";
import { createSender } from "./sender.js";
import { toast } from "./ui.js";

const QUIET_MS = 400;
const SECTIONS = ["config", "room_profile"];
const RECONNECT_MS = [500, 1000, 2000, 4000];
const POLL_MS = 3000;

export const store = {
  state: null,
  connection: "connecting", // connecting | open | closed (the WebSocket)
  reachable: null, // null until the first answer, then true / false (HTTP)
  npReceivedAt: Date.now(),
};

const listeners = new Set();

/** fn(state, reason) on every change. reason: state | stats | connection | config | room_profile. */
export function subscribe(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

function emit(reason) {
  for (const fn of listeners) {
    try {
      fn(store.state, reason);
    } catch (err) {
      console.error(err);
    }
  }
}

// ── Holds ─────────────────────────────────────────────────────────────────────────────────

const holds = { config: 0, room_profile: 0 };
const quietUntil = { config: 0, room_profile: 0 };
const idleAt = { config: 0, room_profile: 0 };
let latestServer = null;
let latestServerAt = 0;

const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

const isPlainObject = (v) => v !== null && typeof v === "object" && !Array.isArray(v);

/** Merge `patch` into `base` as the service's PATCH /api/config does: objects merge, all else replaces. */
export function deepMerge(base, patch) {
  const out = { ...(isPlainObject(base) ? base : {}) };
  for (const [k, v] of Object.entries(patch || {})) {
    out[k] = isPlainObject(v) && isPlainObject(out[k]) ? deepMerge(out[k], v) : structuredClone(v);
  }
  return out;
}

export function isHeld(section) {
  return holds[section] > 0 || performance.now() < quietUntil[section];
}

function hold(section) {
  holds[section] += 1;
  let released = false;
  return () => {
    if (released) return;
    released = true;
    holds[section] -= 1;
    if (holds[section] === 0) {
      idleAt[section] = performance.now();
      quietUntil[section] = idleAt[section] + QUIET_MS;
      setTimeout(() => settle(section), QUIET_MS + 20);
    }
  };
}

/** After the quiet window, adopt a server echo that arrived after the writes finished. */
function settle(section) {
  if (isHeld(section) || !latestServer || !store.state) return;
  if (latestServerAt >= idleAt[section] && !same(store.state[section], latestServer[section])) {
    store.state = { ...store.state, [section]: latestServer[section] };
    emit(section);
  }
}

function applyServer(next, force = []) {
  latestServer = next;
  latestServerAt = performance.now();
  const merged = { ...next };
  if (store.state) {
    for (const s of SECTIONS) {
      if (isHeld(s) && !force.includes(s)) merged[s] = store.state[s];
    }
    if (!("stats" in next)) merged.stats = store.state.stats;
  }
  if ("now_playing" in next) store.npReceivedAt = Date.now();
  store.state = merged;
  emit("state");
}

/** The last state the server sent, without local edits (to ask what the service supports). */
export const serverState = () => latestServer;

/** Optimistic local update of one section. */
export function setLocal(section, value) {
  if (!store.state) return;
  store.state = { ...store.state, [section]: value };
  emit(section);
}

/** Patch a non-held part of the state locally (e.g. displays after a refresh). */
export function patchState(partial) {
  if (!store.state) return;
  store.state = { ...store.state, ...partial };
  emit("state");
}

/** Reload the whole state over HTTP. `force` lists sections to take even while held. */
export async function refresh(force = []) {
  try {
    const next = await api.state();
    setReachable(true);
    applyServer(next, force);
    return true;
  } catch (err) {
    if (err && err.status === 0) setReachable(false);
    return false;
  }
}

// ── Writers ───────────────────────────────────────────────────────────────────────────────

/**
 * A throttled, serial writer for one state section ("config" or "room_profile").
 *   push(payload, optimisticSection)  send soon (about 20 a second at most)
 *   begin() / end()                   bracket a drag: end() sends the final value at once
 * `onError(err, payload)` may return true to say it showed its own message.
 */
export function createWriter(section, send, { interval = 50, merge, describe = "That change", onError } = {}) {
  let release = null;
  let dragRelease = null;
  let lastResult;
  let failed = false;

  const sender = createSender(send, {
    interval,
    merge,
    onResult: (result) => {
      lastResult = result;
    },
    onError: (err, payload) => {
      lastResult = undefined;
      failed = true;
      const handled = onError ? onError(err, payload) : false;
      if (!handled) toast(describeError(err, describe), "error");
    },
    onIdle: () => {
      if (!dragRelease) finish();
    },
  });

  function finish() {
    if (!release) return;
    const mineOnly = holds[section] === 1;
    if (!failed && mineOnly && lastResult && typeof lastResult === "object" && store.state) {
      if (!same(store.state[section], lastResult)) {
        store.state = { ...store.state, [section]: lastResult };
        emit(section);
      }
    }
    lastResult = undefined;
    release();
    release = null;
    if (failed) {
      failed = false;
      refresh([section]);
    }
  }

  return {
    push(payload, optimistic) {
      if (!release) release = hold(section);
      if (optimistic !== undefined) setLocal(section, optimistic);
      sender.push(payload);
    },
    begin() {
      if (!dragRelease) dragRelease = hold(section);
    },
    async end() {
      await sender.flush();
      if (dragRelease) {
        dragRelease();
        dragRelease = null;
      }
      if (!sender.busy) finish();
    },
    flush: () => sender.flush(),
    get busy() {
      return sender.busy || !!dragRelease;
    },
  };
}

function mergeProfilePatch(a, b) {
  const out = { ...a, ...b };
  if ("tv_rect" in b) delete out.tv_quad;
  if ("tv_quad" in b) delete out.tv_rect;
  return out;
}

/** The one writer for the room profile, shared by Placement and Mask so writes stay in order. */
export const roomWriter = createWriter("room_profile", api.patchRoomProfile, {
  merge: mergeProfilePatch,
  describe: "That placement change",
});

/** The writer for today's config keys (intensity, delay_frames). */
export const configWriter = createWriter("config", api.patchConfig, { describe: "That setting" });

// ── Connection ────────────────────────────────────────────────────────────────────────────

let ws = null;
let retry = 0;
let pollTimer = null;

function setConnection(c) {
  if (store.connection !== c) {
    store.connection = c;
    emit("connection");
  }
}

function setReachable(r) {
  if (store.reachable !== r) {
    store.reachable = r;
    emit("connection");
  }
}

function handleMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  const { type, ...rest } = msg;
  if (type === "state") {
    setReachable(true);
    applyServer(rest);
  } else if (type === "stats" && store.state) {
    const stats = rest.stats && typeof rest.stats === "object" ? rest.stats : rest;
    const next = { ...store.state, stats };
    if ("now_playing" in rest) {
      next.now_playing = rest.now_playing;
      store.npReceivedAt = Date.now();
    }
    store.state = next;
    emit("stats");
  }
}

function connectSocket() {
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  try {
    ws = new WebSocket(`${scheme}://${location.host}/api/events`);
  } catch {
    scheduleReconnect();
    return;
  }
  ws.onopen = () => {
    retry = 0;
    stopPolling();
    setConnection("open");
  };
  ws.onmessage = (ev) => {
    try {
      handleMessage(JSON.parse(ev.data));
    } catch (err) {
      console.error("bad event", err);
    }
  };
  ws.onclose = () => {
    ws = null;
    setConnection("closed");
    startPolling();
    scheduleReconnect();
  };
}

function scheduleReconnect() {
  const delay = RECONNECT_MS[Math.min(retry, RECONNECT_MS.length - 1)];
  retry += 1;
  setTimeout(connectSocket, delay);
}

function startPolling() {
  if (pollTimer === null) pollTimer = setInterval(() => refresh(), POLL_MS);
}

function stopPolling() {
  if (pollTimer !== null) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

/** True when the WebSocket is down, so a caller should reload the state itself after a write. */
export const socketDown = () => !ws || ws.readyState !== WebSocket.OPEN;

export async function start() {
  await refresh();
  if (store.reachable === false) startPolling();
  connectSocket();
}
