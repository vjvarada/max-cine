// Sync: delay the wall by whole frames so it lines up with the TV, and delay the sound-driven
// effects. `audio.delay_ms` arrives with a later slice; until then a 422 shows a gentle note.

import { api } from "../api.js";
import { configWriter, createWriter, serverState, store, subscribe } from "../store.js";
import { el, fmt, note, rangeField } from "../ui.js";
import { readConfig, readDisplay, roleMatches } from "../wire.js";

const dom = {};
let audioUnsupported = false;
let audioDraft = null;

const audioWriter = createWriter("config", api.patchConfig, {
  describe: "The audio delay",
  onError: (err) => {
    if (err.isUnknownKey && err.isUnknownKey("audio")) {
      audioUnsupported = true;
      render();
      return true;
    }
    return false;
  },
});

export const syncPage = { mount };

function mount(body) {
  dom.frames = rangeField({
    label: "Wall delay",
    min: 0,
    max: 30,
    step: 1,
    inputMax: 240,
    unit: "frames",
    hint: "If the wall reacts before the TV does, add frames until they move together.",
    onInput: (v) => {
      const delay_frames = Math.round(v);
      configWriter.push({ delay_frames }, { ...store.state.config, delay_frames });
      showFrameTime(delay_frames);
    },
    onCommit: () => configWriter.flush(),
  });
  dom.framesMs = el("p", { class: "hint", "aria-live": "polite" });
  dom.audio = rangeField({
    label: "Sound delay",
    min: 0,
    max: 1000,
    step: 5,
    inputMax: 5000,
    unit: "ms",
    hint: "Delays effects that follow the sound, such as pulses on a beat.",
    onInput: (v) => setAudio(Math.round(v), false),
    onCommit: (v) => setAudio(Math.round(v), true),
  });
  dom.note = el("div");
  body.append(
    el(
      "div",
      { class: "cols" },
      el("section", { class: "panel", "aria-labelledby": "sync-pic-h" }, el("h2", { id: "sync-pic-h", class: "panel-head" }, "Picture"), dom.frames.root, dom.framesMs),
      el(
        "section",
        { class: "panel", "aria-labelledby": "sync-snd-h" },
        el("h2", { id: "sync-snd-h", class: "panel-head" }, "Sound"),
        dom.audio.root,
        dom.note,
      ),
    ),
  );
  subscribe((state, reason) => {
    if (state && (reason === "state" || reason === "config")) render();
  });
  if (store.state) render();
}

function projectorHz() {
  const state = store.state;
  const roles = readConfig(state.config).roles;
  const d = (state.displays || []).map(readDisplay).find((o) => roleMatches(roles.projector, o));
  return d && d.native.hz ? d.native.hz : 60;
}

function showFrameTime(frames) {
  const hz = projectorHz();
  dom.framesMs.textContent = `${fmt(frames, 0)} frames is about ${fmt((frames * 1000) / hz, 0)} ms at ${fmt(hz, 0)} Hz.`;
}

function setAudio(ms, commit) {
  if (!store.state) return;
  const cfg = store.state.config || {};
  const audio = { ...(cfg.audio || {}), delay_ms: Math.max(0, ms) };
  audioDraft = audio;
  if (audioUnsupported && !commit) return;
  audioWriter.push({ audio }, audioUnsupported ? undefined : { ...cfg, audio });
  if (commit) audioWriter.flush();
}

function render() {
  if (!store.state) return;
  const cfg = readConfig(store.state.config);
  const server = serverState();
  if (server && readConfig(server.config).hasAudio) audioUnsupported = false; // the service knows audio now
  dom.frames.set(cfg.delayFrames);
  showFrameTime(cfg.delayFrames);
  dom.audio.set(audioUnsupported && audioDraft ? audioDraft.delay_ms : cfg.audioDelay);
  dom.note.replaceChildren(
    ...(audioUnsupported
      ? [note("The sound delay isn't available on this Max Cine service yet. It arrives with a later update; until then this setting is not saved.")]
      : []),
  );
}
