// Quad and rect maths in projector output pixels. y points down; rotation is clockwise on screen.
// Corner order everywhere: top-left, top-right, bottom-right, bottom-left (as maxcine.profile).

export const CORNER_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"];

/** Same as maxcine.profile.tv_rect_to_quad. rect = {cx, cy, w, h, rot} (rot in degrees). */
export function rectToQuad({ cx, cy, w, h, rot }) {
  const a = (rot * Math.PI) / 180;
  const c = Math.cos(a);
  const s = Math.sin(a);
  return [
    [-w / 2, -h / 2],
    [w / 2, -h / 2],
    [w / 2, h / 2],
    [-w / 2, h / 2],
  ].map(([dx, dy]) => [cx + dx * c - dy * s, cy + dx * s + dy * c]);
}

export function centroid(quad) {
  const x = quad.reduce((t, p) => t + p[0], 0) / quad.length;
  const y = quad.reduce((t, p) => t + p[1], 0) / quad.length;
  return [x, y];
}

const dist = (a, b) => Math.hypot(b[0] - a[0], b[1] - a[1]);

/** The rotated rectangle closest to a free quad: centre, mean edge lengths, mean top/bottom angle. */
export function fitRect(quad) {
  const [tl, tr, br, bl] = quad;
  const [cx, cy] = centroid(quad);
  const w = (dist(tl, tr) + dist(bl, br)) / 2;
  const h = (dist(tl, bl) + dist(tr, br)) / 2;
  const vx = tr[0] - tl[0] + (br[0] - bl[0]);
  const vy = tr[1] - tl[1] + (br[1] - bl[1]);
  const rot = (Math.atan2(vy, vx) * 180) / Math.PI;
  return { cx, cy, w, h, rot };
}

export function translateQuad(quad, dx, dy) {
  return quad.map(([x, y]) => [x + dx, y + dy]);
}

export function cloneQuad(quad) {
  return quad.map(([x, y]) => [x, y]);
}

/** Even-odd point-in-polygon test. */
export function pointInQuad([x, y], quad) {
  let inside = false;
  for (let i = 0, j = quad.length - 1; i < quad.length; j = i++) {
    const [xi, yi] = quad[i];
    const [xj, yj] = quad[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

export function quadsClose(a, b, tol = 0.5) {
  return a.length === b.length && a.every((p, i) => dist(p, b[i]) <= tol);
}

export const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

/** Round to 0.1 px so the wire stays readable and the server's 0.5 px tolerance always holds. */
export const round1 = (v) => Math.round(v * 10) / 10;

export const roundQuad = (quad) => quad.map(([x, y]) => [round1(x), round1(y)]);

/** Normalise an angle to (-180, 180]. */
export function wrapDeg(d) {
  let a = ((d + 180) % 360 + 360) % 360 - 180;
  if (a === -180) a = 180;
  return a;
}
