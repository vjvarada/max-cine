// The only place that knows the wire shapes of the MC-6.1 API. Reads are lenient; writes use the
// pinned shapes: projector_resolution and tv_rect use width / height, display bounds use w / h.

import { rectToQuad } from "./geometry.js";

const num = (v, fallback = 0) => (typeof v === "number" && Number.isFinite(v) ? v : fallback);

/** Defaults for config keys that later slices add (layers.*, audio.delay_ms). */
export const LAYER_DEFAULTS = {
  glow: { enabled: true, intensity: 0.6, smoothing_ms: 200 },
  edge_extend: { enabled: false, intensity: 0.5, smoothing_ms: 120 },
};
export const AUDIO_DEFAULTS = { delay_ms: 0 };

function readSize(res) {
  if (Array.isArray(res)) return { w: num(res[0], 1920), h: num(res[1], 1080) };
  if (res && typeof res === "object") {
    return { w: num(res.width ?? res.w, 1920), h: num(res.height ?? res.h, 1080) };
  }
  return { w: 1920, h: 1080 };
}

function readRect(r) {
  if (!r || typeof r !== "object") return null;
  return {
    cx: num(r.cx),
    cy: num(r.cy),
    w: num(r.width ?? r.w, 1),
    h: num(r.height ?? r.h, 1),
    rot: num(r.rotation_deg ?? r.rotation, 0),
  };
}

const readQuad = (q) => (Array.isArray(q) && q.length === 4 ? q.map((p) => [num(p[0]), num(p[1])]) : null);

/**
 * The room profile as the panel uses it:
 * {res: {w, h}, rect: {cx, cy, w, h, rot} | null, quad, wall, mask: {dilation, feather}}.
 * `rect` is null when the TV was placed corner by corner (the server dropped tv_rect).
 */
export function readProfile(p) {
  const res = readSize(p && p.projector_resolution);
  const rect = readRect(p && p.tv_rect);
  const quad =
    readQuad(p && p.tv_quad) ||
    (rect ? rectToQuad(rect) : rectToQuad({ cx: res.w / 2, cy: res.h / 2, w: res.w / 2, h: res.h / 2, rot: 0 }));
  const wall = readQuad(p && p.wall_warp_quad) || [
    [0, 0],
    [res.w, 0],
    [res.w, res.h],
    [0, res.h],
  ];
  const m = (p && p.mask) || {};
  return { res, rect, quad, wall, mask: { dilation: num(m.dilation_px), feather: num(m.feather_px) } };
}

/** The wire form of a tv_rect (pinned: width / height). */
export const rectPayload = (r) => ({ cx: r.cx, cy: r.cy, width: r.w, height: r.h, rotation_deg: r.rot });

export const maskPayload = (m) => ({ dilation_px: m.dilation, feather_px: m.feather });

/** Apply a PATCH body to a local copy of the profile, as the server will (optimistic update). */
export function applyProfilePatch(profile, patch) {
  const out = { ...profile, ...structuredClone(patch) };
  if (patch.tv_rect) {
    out.tv_quad = rectToQuad(readRect(patch.tv_rect));
  } else if (patch.tv_quad) {
    delete out.tv_rect;
  }
  return out;
}

/** A display output, normalised. */
export function readDisplay(d) {
  const b = d.bounds;
  const bounds = Array.isArray(b)
    ? { x: num(b[0]), y: num(b[1]), w: num(b[2], 1), h: num(b[3], 1) }
    : { x: num(b && b.x), y: num(b && b.y), w: num(b && (b.w ?? b.width), 1), h: num(b && (b.h ?? b.height), 1) };
  const n = d.native || {};
  const nr = d.native_resolution;
  return {
    raw: d,
    device: String(d.device_name || ""),
    edid: String(d.edid_name || ""),
    manufacturer: String(d.manufacturer || ""),
    connector: String(d.connector || ""),
    adapter: String(d.adapter_name || ""),
    bounds,
    native: {
      w: num(n.w ?? (nr && nr[0]), bounds.w),
      h: num(n.h ?? (nr && nr[1]), bounds.h),
      hz: num(n.hz ?? d.refresh_hz, 0),
    },
    rotation: num(d.rotation),
    scale: num(d.dpi_scale, 1),
    hint: String(d.role_hint || ""),
  };
}

const CONNECTORS = {
  internal: "Built-in",
  hdmi: "HDMI",
  displayport: "DisplayPort",
  displayport_embedded: "Built-in (eDP)",
  dvi: "DVI",
  vga: "VGA",
  miracast: "Wireless (Miracast)",
  indirect_wired: "USB display",
  indirect_virtual: "Virtual display",
};

export const connectorLabel = (c) => CONNECTORS[c] || (c ? c.toUpperCase() : "Unknown connector");

export function displayName(d) {
  if (d.edid) return d.edid;
  if (d.connector === "internal" || d.connector.endsWith("embedded")) return "Built-in screen";
  return d.device.replace(/^\\\\\.\\/, "") || "Display";
}

/** maxcine.displays.role_matches: every given key equals the output's, ignoring case. */
export function roleMatches(match, d) {
  if (!match || typeof match !== "object") return false;
  const fields = { edid_name: d.edid, connector: d.connector, device_name: d.device };
  const keys = Object.keys(match);
  return (
    keys.length > 0 &&
    keys.every((k) => k in fields && String(fields[k]).toLowerCase() === String(match[k]).toLowerCase())
  );
}

/** The most stable match that picks out exactly this output: its EDID name if unique, else its device name. */
export function matchFor(d, all) {
  if (d.edid) {
    const same = all.filter((o) => o.edid.toLowerCase() === d.edid.toLowerCase());
    if (same.length === 1) return { edid_name: d.edid };
  }
  return { device_name: d.device };
}

const MATCH_WORDS = { edid_name: "name", device_name: "device", connector: "connector" };

export function describeMatch(match) {
  if (!match) return "";
  return Object.entries(match)
    .map(([k, v]) => `${MATCH_WORDS[k] || k} “${String(v).replace(/^\\\\\.\\/, "")}”`)
    .join(", ");
}

/** The config as the panel uses it, with defaults for keys the server does not have yet. */
export function readConfig(c) {
  const cfg = c || {};
  const layers = cfg.layers || {};
  const read = (name) => ({ ...LAYER_DEFAULTS[name], ...(layers[name] || {}) });
  return {
    intensity: num(cfg.intensity, 0.5),
    delayFrames: Math.round(num(cfg.delay_frames, 0)),
    audioDelay: num(cfg.audio && cfg.audio.delay_ms, AUDIO_DEFAULTS.delay_ms),
    hasAudio: !!(cfg.audio && typeof cfg.audio === "object"),
    hasLayers: !!(cfg.layers && typeof cfg.layers === "object"),
    layers: { glow: read("glow"), edge_extend: read("edge_extend") },
    rawLayers: layers,
    roles: cfg.display_roles || {},
  };
}

export function readStats(s) {
  const o = s || {};
  return {
    render: num(o.render_fps),
    capture: num(o.capture_fps),
    p99: num(o.frame_ms_p99),
    dropped: Math.round(num(o.dropped)),
  };
}

/** Now playing, or null. Position is extrapolated by the caller from `at` (ms, local clock). */
export function readNowPlaying(n, receivedAt = Date.now()) {
  if (!n || typeof n !== "object" || !n.title) return null;
  const rate = num(n.playback_rate ?? n.rate, 1);
  let at = receivedAt;
  if (typeof n.updated_at === "number" && Math.abs(receivedAt / 1000 - n.updated_at) < 10) {
    at = n.updated_at * 1000; // same machine: trust the service's clock
  }
  return {
    app: String(n.app_id || ""),
    title: String(n.title),
    artist: String(n.artist || ""),
    position: num(n.position_s),
    duration: typeof n.duration_s === "number" && n.duration_s > 0 ? n.duration_s : null,
    rate,
    status: String(n.status || "unknown"),
    youtubeId: n.youtube_id || null,
    at,
  };
}

/** The current playback position in seconds. */
export function positionNow(np, now = Date.now()) {
  if (!np) return 0;
  let p = np.position;
  if (np.status === "playing") p += ((now - np.at) / 1000) * np.rate;
  if (np.duration) p = Math.min(Math.max(p, 0), np.duration);
  return Math.max(p, 0);
}

/** GET /api/presets is a plain array of names; tolerate an object wrapper too. */
export const readPresetNames = (v) => (Array.isArray(v) ? v : (v && v.presets) || []).map(String);
