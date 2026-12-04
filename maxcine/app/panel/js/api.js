// HTTP client for the Max Cine control service (MC-6.1). Same origin, relative URLs only.

export class ApiError extends Error {
  constructor(status, code, detail) {
    super(detail || code || `HTTP ${status}`);
    this.status = status;
    this.code = code || "";
    this.detail = detail || "";
  }

  /** True when the server's config schema does not know `key` yet (a later slice adds it). */
  isUnknownKey(key) {
    if (this.status !== 422) return false;
    const d = this.detail;
    return d.includes(`'${key}'`) && /unexpected|Additional properties|not allowed|unknown/i.test(d);
  }
}

async function request(method, path, body) {
  const init = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    init.headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(body);
  }
  let res;
  try {
    res = await fetch(path, init);
  } catch (err) {
    throw new ApiError(0, "network", "The Max Cine service did not answer.");
  }
  const text = await res.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = null;
    }
  }
  if (!res.ok) {
    const code = data && typeof data === "object" ? data.error : "";
    const detail = data && typeof data === "object" ? data.detail : text.slice(0, 200);
    throw new ApiError(res.status, code, detail);
  }
  return data;
}

const enc = encodeURIComponent;

export const api = {
  state: () => request("GET", "/api/state"),
  displays: () => request("GET", "/api/displays"),
  putDisplayRoles: (roles) => request("PUT", "/api/config/display_roles", roles),
  patchConfig: (partial) => request("PATCH", "/api/config", partial),
  roomProfile: () => request("GET", "/api/room-profile"),
  patchRoomProfile: (partial) => request("PATCH", "/api/room-profile", partial),
  setMode: (mode) => request("POST", "/api/mode", { mode }),
  presets: () => request("GET", "/api/presets"),
  savePreset: (name) => request("POST", "/api/presets", { name }),
  applyPreset: (name) => request("POST", `/api/presets/${enc(name)}/apply`),
  deletePreset: (name) => request("DELETE", `/api/presets/${enc(name)}`),
};

/** A short sentence for a failed request, in the panel's voice. */
export function describeError(err, action = "That change") {
  if (!(err instanceof ApiError)) return `${action} failed: ${err && err.message ? err.message : err}`;
  if (err.status === 0) return "The Max Cine service did not answer. Check that it is running.";
  if (err.status === 422) return `${action} was not accepted: ${err.detail}`;
  if (err.status === 404) return `${action} failed: ${err.detail || "it no longer exists."}`;
  if (err.status === 409) return `${action} clashed with another change. The panel has reloaded the latest settings.`;
  if (err.status === 503) return `${action} is not available yet: ${err.detail}`;
  return `${action} failed (${err.status}${err.code ? `, ${err.code}` : ""}): ${err.detail}`;
}
