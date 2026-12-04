// Switching the projector between idle, live and calibrate. Shared by the top bar and Placement.

import { api, describeError } from "./api.js";
import { patchState, store } from "./store.js";
import { toast } from "./ui.js";

const listeners = new Set();
let unavailable = ""; // the 503 detail, while the live pipeline is missing
let busy = false;
let beforeCalibrate = "idle";

export const modeInfo = () => ({ unavailable, busy, mode: (store.state && store.state.mode) || "idle" });

export function onModeInfo(fn) {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

const notify = () => listeners.forEach((fn) => fn(modeInfo()));

const LABEL = { live: "Live", calibrate: "Calibrate", idle: "Stop" };

/** POST /api/mode. A 503 (live pipeline not installed yet) is shown calmly, and nothing changes. */
export async function setMode(mode) {
  if (busy) return false;
  const current = modeInfo().mode;
  if (mode === "calibrate" && current !== "calibrate") beforeCalibrate = current;
  busy = true;
  notify();
  try {
    const res = await api.setMode(mode);
    unavailable = "";
    patchState({ mode: (res && res.mode) || mode });
    return true;
  } catch (err) {
    if (err.status === 503) {
      unavailable = err.detail || "the live pipeline is not installed yet";
      toast("Live output isn't available in this build yet. Your settings still save.", "info");
    } else {
      toast(describeError(err, LABEL[mode] || "That mode"), "error");
    }
    return false;
  } finally {
    busy = false;
    notify();
  }
}

/** Leave calibrate for the mode the member was in before it (live or idle). */
export const leaveCalibrate = () => setMode(beforeCalibrate === "live" ? "live" : "idle");
