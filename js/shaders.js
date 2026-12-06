// WGSL compute shaders for the sea-ice model.
//
// Grid: N x N cells on a north polar stereographic plane (spherical Earth),
// covering [-L, L] in both map axes. Map +x points east at the 90°E meridian,
// +y points toward 180°. Locally the frame is (east, north) and right-handed.
//
// Per-cell buffers (array<vec4f>):
//   geo   : (lat°, lon°, map scale factor k, ocean mask 0/1)        static
//   state : (V ice volume per area [m], A concentration [0-1],
//            To mixed-layer temp [°C], Ts surface temp [°C])
//   aux   : (u, v ice drift [m/s, map axes], Ta air temp [°C], SLP anomaly [hPa])

export const COMMON = /* wgsl */ `
struct Params {
  N: f32, dt: f32, day: f32, warming: f32,
  oceanHeat: f32, windScale: f32, tau: f32, albIce: f32,
  albMelt: f32, L: f32, dx: f32, nStorms: f32,
  brushX: f32, brushY: f32, brushR: f32, brushMode: f32,
  brushStrength: f32, seed: f32, vizDt: f32, pad0: f32,
  storms: array<vec4f, 8>,   // (x, y, depth hPa, radius m)
};

const PI: f32 = 3.14159265;
const DEG: f32 = 0.0174532925;
const R_E: f32 = 6371000.0;
const TF: f32 = -1.8;          // freezing point of sea water
const SIGMA: f32 = 5.67e-8;
const RHO_L: f32 = 306278000.0; // rho_ice * latent heat [J/m3]
const K_ICE: f32 = 2.03;
const C_ML: f32 = 122692500.0;  // rho_w * c_w * 30 m mixed layer [J/m2/K]
const CH: f32 = 12.0;           // bulk sensible-heat coefficient [W/m2/K]
const GAMMA: f32 = 40.0;        // ocean-to-ice heat transfer [W/m2/K]
const H0_NEW: f32 = 0.5;        // lead-closing thickness for new ice [m]

fn cellXY(i: u32, j: u32) -> vec2f {
  return vec2f((f32(i) + 0.5) * P.dx - P.L, (f32(j) + 0.5) * P.dx - P.L);
}

fn latLonOf(p: vec2f) -> vec2f {
  let r = length(p);
  let lat = 90.0 - 2.0 * atan(r / (2.0 * R_E)) / DEG;
  let lon = atan2(p.x, -p.y) / DEG;
  return vec2f(lat, lon);
}

// Gaussian of great-circle distance (degrees) — smooth everywhere, including the pole
fn bump(lat: f32, lon: f32, lat0: f32, lon0: f32, s: f32) -> f32 {
  let sp = sin((lat - lat0) * DEG * 0.5);
  let sl = sin((lon - lon0) * DEG * 0.5);
  let a = sp * sp + cos(lat * DEG) * cos(lat0 * DEG) * sl * sl;
  let dd = 2.0 * asin(sqrt(clamp(a, 0.0, 1.0))) / DEG;
  return exp(-(dd / s) * (dd / s));
}

fn atlantic(lat: f32, lon: f32) -> f32 {
  return max(max(bump(lat, lon, 64.0, -5.0, 12.0), 0.8 * bump(lat, lon, 72.0, 25.0, 7.0)),
             bump(lat, lon, 52.0, -35.0, 12.0));
}
fn pacific(lat: f32, lon: f32) -> f32 { return bump(lat, lon, 51.0, -168.0, 10.0); }

// +1 in late January, -1 in late July
fn season(day: f32) -> f32 { return cos(2.0 * PI * (day - 20.0) / 365.0); }

fn stormWeight(p: vec2f) -> f32 {
  var w = 0.0;
  for (var s = 0u; s < u32(P.nStorms); s++) {
    let sm = P.storms[s];
    let d = length(p - sm.xy) / sm.w;
    w = max(w, exp(-d * d) * clamp(sm.z / 30.0, 0.0, 1.5));
  }
  return w;
}

fn airTemp(lat: f32, lon: f32, day: f32) -> f32 {
  let s = season(day);
  let dl = clamp(90.0 - lat, 0.0, 50.0);
  let tann = -17.0 + dl * 0.5;
  let amp = 16.0 - dl * 0.2;
  return tann - amp * s + P.warming * (1.0 + 0.6 * s)
       + 9.0 * atlantic(lat, lon) * (0.5 + 0.5 * s) + 5.0 * pacific(lat, lon);
}

// Daily-mean top-of-atmosphere insolation [W/m2]
fn insolation(lat: f32, day: f32) -> f32 {
  let dec = 23.44 * DEG * sin(2.0 * PI * (284.0 + day) / 365.0);
  let phi = lat * DEG;
  let x = clamp(-tan(phi) * tan(dec), -1.0, 1.0);
  let h0 = acos(x);
  return max(1361.0 / PI * (h0 * sin(phi) * sin(dec) + cos(phi) * cos(dec) * sin(h0)), 0.0);
}

// Sea-level pressure anomaly [hPa]: climatological centres of action + user storms
fn slp(p: vec2f, day: f32) -> f32 {
  let ll = latLonOf(p);
  let s = season(day);
  var v = 11.0 * bump(ll.x, ll.y, 80.0, -150.0, 13.0) * (0.7 + 0.3 * s)   // Beaufort High
        + 10.0 * bump(ll.x, ll.y, 58.0, 100.0, 16.0) * max(s, 0.0)      // Siberian High
        + 14.0 * bump(ll.x, ll.y, 75.0, -40.0, 10.0)                    // Greenland High
        - 15.0 * bump(ll.x, ll.y, 63.0, -25.0, 8.0)  * (0.6 + 0.4 * s)  // Icelandic Low
        - 12.0 * bump(ll.x, ll.y, 71.0, 12.0, 12.0) * (0.5 + 0.5 * s)   // Norwegian Sea trough
        - 12.0 * bump(ll.x, ll.y, 52.0, -178.0, 13.0) * (0.5 + 0.5 * s); // Aleutian Low
  for (var i = 0u; i < u32(P.nStorms); i++) {
    let sm = P.storms[i];
    let d = length(p - sm.xy) / sm.w;
    v -= sm.z * exp(-d * d);
  }
  return v;
}

fn cellIdx(i: i32, j: i32) -> u32 {
  let n = i32(P.N);
  return u32(clamp(j, 0, n - 1) * n + clamp(i, 0, n - 1));
}

fn inside(i: i32, j: i32) -> bool {
  let n = i32(P.N);
  return i >= 0 && j >= 0 && i < n && j < n;
}
`;

// ---------------------------------------------------------------------------
// 1. Wind + free-drift ice velocity
export const VELOCITY = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> aux: array<vec4f>;

const P_KAPPA: f32 = 400.0;   // m2/s

fn icePressure(i: i32, j: i32, self_: vec4f) -> f32 {
  // land and domain edges reflect the local value (no push toward/away from walls)
  var q = self_;
  if (inside(i, j)) {
    let c = cellIdx(i, j);
    if (geo[c].w > 0.5) { q = st[c]; }
  }
  return min(q.x, 6.0) * exp(-20.0 * (1.0 - min(q.y, 1.0)));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = u32(P.N);
  if (id.x >= n || id.y >= n) { return; }
  let c = id.y * n + id.x;
  let g = geo[c];
  let p = cellXY(id.x, id.y);
  let sw = stormWeight(p);
  let ta = airTemp(g.x, g.y, P.day) + 6.0 * sw;
  let pc = slp(p, P.day);
  if (g.w < 0.5) { aux[c] = vec4f(0.0, 0.0, ta, pc); return; }

  // geostrophic wind from the pressure gradient (map metres -> physical metres via k)
  let d = 25000.0;
  let dpdx = (slp(p + vec2f(d, 0.0), P.day) - slp(p - vec2f(d, 0.0), P.day)) / (2.0 * d) * g.z * 100.0;
  let dpdy = (slp(p + vec2f(0.0, d), P.day) - slp(p - vec2f(0.0, d), P.day)) / (2.0 * d) * g.z * 100.0;
  let f = max(2.0 * 7.292e-5 * sin(g.x * DEG), 2e-5);
  let ug = vec2f(-dpdy, dpdx) / (1.3 * f);

  // free drift: ~1.8% of geostrophic wind, turned ~10° to the right
  let a = -10.0 * DEG;
  var v = 0.018 * P.windScale * vec2f(ug.x * cos(a) - ug.y * sin(a), ug.x * sin(a) + ug.y * cos(a));

  // crude internal stress: compact, thick pack resists motion
  let s = st[c];
  let h = s.x / max(s.y, 0.01);
  v *= 1.0 - 0.4 * smoothstep(0.85, 1.0, s.y) * clamp(h / 3.0, 0.0, 1.0);

  // ice "pressure" (Hibler-like strength V*exp(-20(1-A))) pushes ice away from
  // ridged, compact areas so convergence against coasts saturates
  let i = i32(id.x); let j = i32(id.y);
  let pe = icePressure(i + 1, j, s); let pw = icePressure(i - 1, j, s);
  let pn = icePressure(i, j + 1, s); let ps = icePressure(i, j - 1, s);
  var vr = -P_KAPPA * g.z * vec2f(pe - pw, pn - ps) / (2.0 * P.dx);
  let vrl = length(vr);
  if (vrl > 0.3) { vr *= 0.3 / vrl; }
  v += vr;
  let sp = length(v);
  if (sp > 0.6) { v *= 0.6 / sp; }
  aux[c] = vec4f(v, ta, pc);
}
`;

// ---------------------------------------------------------------------------
// 2. Conservative upwind advection of ice volume and concentration
export const ADVECT = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> outSt: array<vec4f>;

// Flux of (V, A) across the face between cell a (minus side) and cell b (plus side),
// positive toward +axis, per unit map length. Land or out-of-domain faces are closed.
fn faceFlux(ia: i32, ja: i32, ib: i32, jb: i32, comp: u32) -> vec2f {
  if (!inside(ia, ja) || !inside(ib, jb)) { return vec2f(0.0); }
  let a = cellIdx(ia, ja);
  let b = cellIdx(ib, jb);
  if (geo[a].w < 0.5 || geo[b].w < 0.5) { return vec2f(0.0); }
  let u = 0.5 * (aux[a][comp] + aux[b][comp]);
  let kf = 0.5 * (geo[a].z + geo[b].z);
  let src = select(st[b], st[a], u > 0.0);
  let dst = select(st[a], st[b], u > 0.0);
  // heavily ridged, compact ice downstream blocks further convergence
  let block = smoothstep(0.9, 1.0, dst.y) * smoothstep(4.0, 8.0, dst.x / max(dst.y, 1e-3));
  return u * src.xy / kf * (1.0 - block);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = u32(P.N);
  if (id.x >= n || id.y >= n) { return; }
  let i = i32(id.x); let j = i32(id.y);
  let c = id.y * n + id.x;
  let s = st[c];
  let g = geo[c];
  if (g.w < 0.5) { outSt[c] = vec4f(0.0, 0.0, 0.0, 0.0); return; }

  let fe = faceFlux(i, j, i + 1, j, 0u);
  let fw = faceFlux(i - 1, j, i, j, 0u);
  let fno = faceFlux(i, j, i, j + 1, 1u);
  let fs = faceFlux(i, j - 1, i, j, 1u);
  let div = (fe - fw) + (fno - fs);
  let va = max(s.xy - P.dt * g.z * g.z / P.dx * div, vec2f(0.0));
  outSt[c] = vec4f(va, s.z, s.w);
}
`;

// ---------------------------------------------------------------------------
// 3. Thermodynamics: surface energy balance, growth/melt, mixed layer, user tools
export const THERMO = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> outSt: array<vec4f>;

fn k4(t: f32) -> f32 { let k = t + 273.15; return k * k * k * k; }

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let n = u32(P.N);
  if (id.x >= n || id.y >= n) { return; }
  let c = id.y * n + id.x;
  let g = geo[c];
  if (g.w < 0.5) { outSt[c] = vec4f(0.0); return; }
  let p = cellXY(id.x, id.y);
  let s = st[c];
  var V = s.x;
  var A = min(s.y, 1.0);           // ridging: convergence beyond 100% thickens ice
  let To = s.z;
  if (A < 1e-4 || V < 1e-5) { A = 0.0; V = 0.0; }
  let h = select(0.0, V / max(A, 1e-4), A > 0.0);

  // user brush (physical distance)
  var brush = 0.0;
  if (P.brushMode > 0.5) {
    let d = length(p - vec2f(P.brushX, P.brushY)) / g.z / P.brushR;
    brush = P.brushStrength * exp(-d * d * 2.0);
  }
  let sw = stormWeight(p);

  var ta = aux[c].z;
  if (P.brushMode > 2.5 && P.brushMode < 3.5) { ta -= 25.0 * brush; }
  let taE = ta + (1.0 - A) * max(To - ta, 0.0) * 0.25;   // open water warms the air
  let SW = insolation(g.x, P.day) * P.tau;
  let LWd = 0.86 * SIGMA * k4(taE);
  let heff = h + 0.25;                                  // snow-insulation proxy

  // surface temperature from energy balance (Newton iterations)
  var T = min(taE, -2.0);
  for (var it = 0; it < 4; it++) {
    let alb = select(P.albMelt, P.albIce, T < -1.0);
    let f = (1.0 - alb) * SW + LWd - 0.98 * SIGMA * k4(T) + CH * (taE - T) + K_ICE * (TF - T) / heff;
    let tk = T + 273.15;
    let fp = -4.0 * 0.98 * SIGMA * tk * tk * tk - CH - K_ICE / heff;
    T = T - f / fp;
  }
  T = min(T, 0.0);
  let alb = select(P.albMelt, P.albIce, T < -1.0);
  let fsurf = (1.0 - alb) * SW + LWd - 0.98 * SIGMA * k4(T) + CH * (taE - T);
  let Fc = K_ICE * (TF - T) / heff;
  let topmelt = max(fsurf + Fc, 0.0);
  let Fio = GAMMA * max(To - TF, 0.0) * (1.0 + 2.0 * sw);   // storms stir up ocean heat

  var dh = select(0.0, (-topmelt + Fc - Fio) / RHO_L * P.dt, A > 0.0);
  dh = max(dh, -h);
  let dV = A * dh;

  // ocean mixed layer
  let Fo = 0.93 * SW + LWd - 0.98 * SIGMA * k4(To) + CH * (taE - To);
  var Fdeep = P.oceanHeat * (5.0 + 70.0 * atlantic(g.x, g.y) + 45.0 * pacific(g.x, g.y)
              + 40.0 * clamp((62.0 - g.x) / 20.0, 0.0, 1.0));
  if (P.brushMode > 1.5 && P.brushMode < 2.5) { Fdeep += 900.0 * brush; }
  var To2 = To + ((1.0 - A) * Fo + Fdeep - A * Fio) / C_ML * P.dt;
  let newV = max(TF - To2, 0.0) * C_ML / RHO_L;   // supercooling -> frazil ice
  To2 = clamp(To2, TF, 18.0);

  var Vn = max(V + dV + newV, 0.0);
  var An = A + min(newV / H0_NEW, 1.0 - A);
  if (dV < 0.0 && h > 0.0) { An += A / (2.0 * max(h, 0.1)) * dV; }  // lateral melt

  if (P.brushMode > 0.5 && P.brushMode < 1.5) {       // add ice: relax toward 100% cover, 3 m thick
    let r = min(brush * P.dt / 86400.0, 1.0);
    An = mix(An, 1.0, r);
    Vn = mix(Vn, max(Vn, 3.0 * An), r);
    To2 = mix(To2, TF, r);
  }
  An = clamp(An, 0.0, 1.0);
  if (Vn < 1e-4 || An < 1e-4) { Vn = 0.0; An = 0.0; }
  let ts = select(To2, T, An > 0.15);
  outSt[c] = vec4f(Vn, An, To2, ts);
}
`;

// ---------------------------------------------------------------------------
// 4. Statistics reduction: per-workgroup partial sums, then a final pass
export const STATS1 = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> partials: array<vec4f>;
var<workgroup> sh: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32,
        @builtin(workgroup_id) wg: vec3u) {
  let n = u32(P.N);
  var v = vec4f(0.0);
  if (gid.x < n * n) {
    let g = geo[gid.x];
    if (g.w > 0.5) {
      let area = (P.dx / g.z) * (P.dx / g.z) * 1e-12;     // million km2
      let s = st[gid.x];
      let h = s.x / max(s.y, 1e-4);
      v = vec4f(select(0.0, area, s.y > 0.15),               // extent
                s.y * area,                                    // ice area
                s.x * area,                                    // volume (1000 km3)
                select(0.0, s.y * area, h > 2.0));             // thick (>2 m) ice area
    }
  }
  sh[li] = v;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (li < o) { sh[li] += sh[li + o]; }
    workgroupBarrier();
  }
  if (li == 0u) { partials[wg.x] = sh[0]; }
}
`;

export const STATS2 = /* wgsl */ `
@group(0) @binding(0) var<storage, read> partials: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> result: array<vec4f>;
var<workgroup> sh: array<vec4f, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var v = vec4f(0.0);
  let m = arrayLength(&partials);
  for (var i = li; i < m; i += 256u) { v += partials[i]; }
  sh[li] = v;
  workgroupBarrier();
  for (var o = 128u; o > 0u; o >>= 1u) {
    if (li < o) { sh[li] += sh[li + o]; }
    workgroupBarrier();
  }
  if (li == 0u) { result[0] = sh[0]; }
}
`;

// ---------------------------------------------------------------------------
// 5. Drift-streak particles (visualisation only) — splat into a trail field
export const TRAIL_DECAY = /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> trail: array<atomic<u32>>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&trail)) { return; }
  let v = atomicLoad(&trail[id.x]);
  atomicStore(&trail[id.x], (v * 220u) >> 8u);
}
`;

export const PARTICLES = COMMON + /* wgsl */ `
@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
@group(0) @binding(4) var<storage, read_write> parts: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> trail: array<atomic<u32>>;

fn pcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
fn rnd(seed: ptr<function, u32>) -> f32 {
  *seed = pcg(*seed);
  return f32(*seed) / 4294967296.0;
}

fn sampleVel(p: vec2f) -> vec2f {
  let f = (p + vec2f(P.L)) / P.dx - 0.5;
  let i0 = vec2i(floor(f));
  let t = fract(f);
  let a = aux[cellIdx(i0.x, i0.y)].xy;
  let b = aux[cellIdx(i0.x + 1, i0.y)].xy;
  let c = aux[cellIdx(i0.x, i0.y + 1)].xy;
  let d = aux[cellIdx(i0.x + 1, i0.y + 1)].xy;
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

fn valid(p: vec2f) -> bool {
  if (abs(p.x) >= P.L || abs(p.y) >= P.L) { return false; }
  let f = vec2i(floor((p + vec2f(P.L)) / P.dx));
  let c = cellIdx(f.x, f.y);
  return geo[c].w > 0.5 && st[c].y > 0.15;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= arrayLength(&parts)) { return; }
  var q = parts[id.x];
  var seed = pcg(id.x * 9781u + u32(P.seed));
  if (q.z > q.w || !valid(q.xy)) {
    q = vec4f((rnd(&seed) * 2.0 - 1.0) * P.L, (rnd(&seed) * 2.0 - 1.0) * P.L, 0.0, 30.0 + rnd(&seed) * 70.0);
    parts[id.x] = q;
    return;
  }
  let f = vec2i(floor((q.xy + vec2f(P.L)) / P.dx));
  let k = geo[cellIdx(f.x, f.y)].z;
  let v = sampleVel(q.xy);
  q = vec4f(q.xy + v * k * P.vizDt, q.z + 1.0, q.w);
  parts[id.x] = q;
  if (valid(q.xy)) {
    let tn = i32(P.N) * 2;
    let t = vec2i(floor((q.xy + vec2f(P.L)) / (P.dx * 0.5)));
    let fade = 1.0 - abs(q.z / q.w * 2.0 - 1.0);   // fade in & out over lifetime
    atomicMax(&trail[u32(clamp(t.y, 0, tn - 1) * tn + clamp(t.x, 0, tn - 1))], u32(60.0 + 195.0 * fade));
  }
}
`;

// ---------------------------------------------------------------------------
// 6. Resample the polar grid to an equirectangular RGBA image for Cesium
export const COLORIZE = /* wgsl */ `
struct CP {
  W: f32, H: f32, latMin: f32, mode: f32,
  trails: f32, shading: f32, day: f32, N: f32,
  L: f32, dx: f32, pad0: f32, pad1: f32,
};
@group(0) @binding(0) var<uniform> C: CP;
@group(0) @binding(1) var<storage, read> geo: array<vec4f>;
@group(0) @binding(2) var<storage, read> st: array<vec4f>;
@group(0) @binding(3) var<storage, read> aux: array<vec4f>;
@group(0) @binding(4) var<storage, read> trail: array<u32>;
@group(0) @binding(5) var<storage, read_write> outImg: array<u32>;

const PI: f32 = 3.14159265;
const DEG: f32 = 0.0174532925;
const R_E: f32 = 6371000.0;

fn hex(c: u32) -> vec3f {
  return vec3f(f32((c >> 16u) & 255u), f32((c >> 8u) & 255u), f32(c & 255u)) / 255.0;
}
fn ramp3(t: f32, a: vec3f, b: vec3f, c: vec3f) -> vec3f {
  let x = clamp(t, 0.0, 1.0);
  return select(mix(b, c, (x - 0.5) * 2.0), mix(a, b, x * 2.0), x < 0.5);
}
fn idx(i: i32, j: i32) -> u32 {
  let n = i32(C.N);
  return u32(clamp(j, 0, n - 1) * n + clamp(i, 0, n - 1));
}
fn insolation(lat: f32, day: f32) -> f32 {
  let dec = 23.44 * DEG * sin(2.0 * PI * (284.0 + day) / 365.0);
  let phi = lat * DEG;
  let h0 = acos(clamp(-tan(phi) * tan(dec), -1.0, 1.0));
  return max(1361.0 / PI * (h0 * sin(phi) * sin(dec) + cos(phi) * cos(dec) * sin(h0)), 0.0);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let W = u32(C.W); let H = u32(C.H);
  if (id.x >= W || id.y >= H) { return; }
  let o = id.y * W + id.x;
  let lon = -180.0 + (f32(id.x) + 0.5) / C.W * 360.0;
  let lat = 90.0 - (f32(id.y) + 0.5) / C.H * (90.0 - C.latMin);
  let r = 2.0 * R_E * tan(PI / 4.0 - lat * DEG / 2.0);
  let p = vec2f(r * sin(lon * DEG), -r * cos(lon * DEG));
  if (abs(p.x) >= C.L || abs(p.y) >= C.L) { outImg[o] = 0u; return; }

  // ocean-weighted bilinear sample
  let f = (p + vec2f(C.L)) / C.dx - 0.5;
  let i0 = vec2i(floor(f));
  let t = fract(f);
  var s = vec4f(0.0); var a = vec4f(0.0); var wo = 0.0;
  for (var q = 0; q < 4; q++) {
    let di = q & 1; let dj = q >> 1;
    let w = select(1.0 - t.x, t.x, di == 1) * select(1.0 - t.y, t.y, dj == 1);
    let c = idx(i0.x + di, i0.y + dj);
    let ow = w * geo[c].w;
    s += st[c] * ow; a += aux[c] * ow; wo += ow;
  }
  if (wo < 0.5) { outImg[o] = 0u; return; }
  s /= wo; a /= wo;
  let A = s.y;
  let h = s.x / max(A, 1e-3);

  var col = vec3f(0.0);
  var alpha = 0.0;
  let m = i32(C.mode);
  if (m == 0) {                       // natural colour
    let thin = vec3f(0.42, 0.52, 0.62);
    let thick = vec3f(0.96, 0.98, 1.0);
    col = mix(thin, thick, smoothstep(0.0, 2.2, h));
    let ponds = smoothstep(-1.5, -0.2, s.w) * smoothstep(150.0, 350.0, insolation(lat, C.day));
    col = mix(col, vec3f(0.55, 0.78, 0.92), 0.45 * ponds);
    alpha = pow(clamp(A, 0.0, 1.0), 0.8) * (0.35 + 0.65 * smoothstep(0.0, 1.2, h));
  } else if (m == 1) {                // concentration
    col = ramp3((A - 0.15) / 0.85, hex(0x104281u), hex(0x3987e5u), hex(0xcde2fbu));
    alpha = smoothstep(0.0, 0.15, A) * 0.95;
  } else if (m == 2) {                // thickness
    col = ramp3(h / 4.0, hex(0x104281u), hex(0x3987e5u), hex(0xcde2fbu));
    alpha = smoothstep(0.0, 0.15, A) * 0.95;
  } else if (m == 3) {                // surface temperature (diverging at freezing)
    let T = s.w;
    let neutral = hex(0x383835u);
    if (T < -1.8) {
      col = ramp3((-1.8 - T) / 30.0, neutral, hex(0x3987e5u), hex(0xb7d3f6u));
    } else {
      col = ramp3((T + 1.8) / 14.0, neutral, hex(0xe66767u), hex(0xf6c2b6u));
    }
    alpha = 0.9;
  } else {                            // drift speed
    let sp = length(a.xy);
    col = ramp3(sp / 0.25, hex(0x4a2412u), hex(0xd95926u), hex(0xfbd0b9u));
    alpha = smoothstep(0.0, 0.15, A) * 0.95;
  }

  if (C.trails > 0.5 && A > 0.15) {
    let tn = i32(C.N) * 2;
    let tq = vec2i(floor((p + vec2f(C.L)) / (C.dx * 0.5)));
    let tv = f32(trail[u32(clamp(tq.y, 0, tn - 1) * tn + clamp(tq.x, 0, tn - 1))]) / 255.0;
    let natural = m == 0;
    let ink = select(vec3f(1.0), vec3f(0.25, 0.42, 0.6), natural);
    col = mix(col, ink, tv * select(0.8, 0.45, natural));
    alpha = max(alpha, tv * 0.8);
  }

  if (C.shading > 0.5) {              // dim the polar night
    let light = smoothstep(0.0, 120.0, insolation(lat, C.day));
    col *= 0.3 + 0.7 * light;
  }

  let c8 = vec4u(clamp(vec4f(col, alpha), vec4f(0.0), vec4f(1.0)) * 255.0 + 0.5);
  outImg[o] = c8.x | (c8.y << 8u) | (c8.z << 16u) | (c8.w << 24u);
}
`;
