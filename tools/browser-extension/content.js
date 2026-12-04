// Reports the current video id (or null) to the local Max Cine app. Localhost only.
const ENDPOINT = "http://127.0.0.1:8765/youtube";
let lastSent;

function currentId() {
  const u = new URL(location.href);
  if (u.pathname === "/watch") return u.searchParams.get("v");
  const m = u.pathname.match(/^\/(?:shorts|live)\/([A-Za-z0-9_-]{11})/);
  return m ? m[1] : null;
}

function report() {
  const id = currentId();
  if (id === lastSent) return;
  lastSent = id;
  fetch(ENDPOINT, {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ id }),
  }).catch(() => { lastSent = undefined; }); // app not running: retry on next tick
}

// YouTube is a single-page app; its own event fires on navigation, and a timer covers the rest.
window.addEventListener("yt-navigate-finish", report);
setInterval(report, 1000);
report();
