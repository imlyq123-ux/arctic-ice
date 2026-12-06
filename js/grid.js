// Grid geometry and land mask for the north polar stereographic model domain.

export const R_EARTH = 6371000;
const DEG = Math.PI / 180;

export function makeGridSpec(N = 512, L = 5000e3) {
  return { N, L, dx: (2 * L) / N, latMin: 40 };
}

export function latLonToXY(lat, lon) {
  const r = 2 * R_EARTH * Math.tan(Math.PI / 4 - (lat * DEG) / 2);
  return [r * Math.sin(lon * DEG), -r * Math.cos(lon * DEG)];
}

export function xyToLatLon(x, y) {
  const r = Math.hypot(x, y);
  return [90 - (2 * Math.atan(r / (2 * R_EARTH))) / DEG, Math.atan2(x, -y) / DEG];
}

export function scaleFactor(lat) {
  return 2 / (1 + Math.sin(lat * DEG));
}

// Decode a TopoJSON "land" object into rings of [lon, lat].
function topoRings(topo) {
  const [sx, sy] = topo.transform.scale;
  const [tx, ty] = topo.transform.translate;
  const arcs = topo.arcs.map((arc) => {
    let x = 0, y = 0;
    return arc.map(([dx, dy]) => { x += dx; y += dy; return [x * sx + tx, y * sy + ty]; });
  });
  const ring = (ids) => {
    const pts = [];
    for (const id of ids) {
      const a = id >= 0 ? arcs[id] : arcs[~id].slice().reverse();
      pts.push(...(pts.length ? a.slice(1) : a));
    }
    return pts;
  };
  const rings = [];
  const addGeom = (g) => {
    if (g.type === 'GeometryCollection') g.geometries.forEach(addGeom);
    else if (g.type === 'Polygon') g.arcs.forEach((r) => rings.push(ring(r)));
    else if (g.type === 'MultiPolygon') g.arcs.forEach((p) => p.forEach((r) => rings.push(ring(r))));
  };
  Object.values(topo.objects).forEach(addGeom);
  return rings;
}

// Rasterise land onto the model grid. Returns Uint8Array (1 = land).
async function landMask(spec, url) {
  const topo = await (await fetch(url)).json();
  const { N, L, dx } = spec;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = N;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  // canvas pixel (col, row) == grid cell (i, j)
  ctx.setTransform(1 / dx, 0, 0, 1 / dx, L / dx, L / dx);
  const path = new Path2D();
  for (const r of topoRings(topo)) {
    let minLat = 90, maxLat = -90;
    for (const p of r) { minLat = Math.min(minLat, p[1]); maxLat = Math.max(maxLat, p[1]); }
    // Antarctica contains the projection point; far-southern rings are irrelevant
    if (minLat < -60 || maxLat < 25) continue;
    r.forEach(([lon, lat], k) => {
      const [x, y] = latLonToXY(lat, lon);
      k ? path.lineTo(x, y) : path.moveTo(x, y);
    });
    path.closePath();
  }
  ctx.fillStyle = '#fff';
  ctx.fill(path, 'evenodd');
  const img = ctx.getImageData(0, 0, N, N).data;
  const mask = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) mask[i] = img[i * 4 + 3] > 127 ? 1 : 0;
  return mask;
}

// Per-cell static geometry: (lat, lon, k, ocean)
export async function buildGeo(spec, landUrl) {
  const { N, L, dx, latMin } = spec;
  const land = await landMask(spec, landUrl);
  const geo = new Float32Array(N * N * 4);
  for (let j = 0; j < N; j++) {
    for (let i = 0; i < N; i++) {
      const c = j * N + i;
      const x = (i + 0.5) * dx - L;
      const y = (j + 0.5) * dx - L;
      const [lat, lon] = xyToLatLon(x, y);
      geo[c * 4] = lat;
      geo[c * 4 + 1] = lon;
      geo[c * 4 + 2] = scaleFactor(lat);
      geo[c * 4 + 3] = !land[c] && lat > latMin + 1 ? 1 : 0;
    }
  }
  return geo;
}

// Initial state: thick pack in the central Arctic, open water elsewhere.
export function initialState(spec, geo) {
  const { N } = spec;
  const s = new Float32Array(N * N * 4);
  for (let c = 0; c < N * N; c++) {
    const lat = geo[c * 4], ocean = geo[c * 4 + 3];
    if (!ocean) continue;
    const ice = lat > 72;
    s[c * 4] = ice ? 2.5 : 0;
    s[c * 4 + 1] = ice ? 1 : 0;
    s[c * 4 + 2] = Math.min(Math.max(-1.8 + (75 - lat) * 0.5, -1.8), 12);
    s[c * 4 + 3] = ice ? -20 : s[c * 4 + 2];
  }
  return s;
}
