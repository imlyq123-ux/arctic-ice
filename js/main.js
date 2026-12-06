import { makeGridSpec, buildGeo, initialState, latLonToXY, scaleFactor } from './grid.js';
import { IceSim, STEPS_PER_DAY } from './sim.js';
import { SeasonChart, formatDoy } from './chart.js';

const LAND_URL = 'https://cdn.jsdelivr.net/npm/world-atlas@2.0.2/land-50m.json';
window.__debug = new URLSearchParams(location.search).has('debug');
const SPINUP_YEARS = Math.max(0, Math.min(10, +(new URLSearchParams(location.search).get('spinup') ?? 3)));
const MAX_STEPS_PER_FRAME = 240;

const $ = (id) => document.getElementById(id);
const spec = makeGridSpec(512, 5000e3);

const settings = { warming: 0, oceanHeat: 1, windScale: 1, tau: 0.45, albIce: 0.82, albMelt: 0.66 };
const view = { mode: 0, trails: true, shading: false };
const state = {
  simDay: 0, playing: true, speed: 15, acc: 0, ready: false,
  tool: 'nav', brushKm: 350, painting: false, brush: null,
  storms: [], hover: null, latest: null, yearStats: new Map(),
};

// ---------------------------------------------------------------- Cesium
Cesium.Ion.defaultAccessToken = undefined;
const viewer = new Cesium.Viewer('cesium', {
  baseLayer: Cesium.ImageryLayer.fromProviderAsync(
    Cesium.TileMapServiceImageryProvider.fromUrl(Cesium.buildModuleUrl('Assets/Textures/NaturalEarthII')),
  ),
  baseLayerPicker: false, geocoder: false, homeButton: false, sceneModePicker: false,
  navigationHelpButton: false, animation: false, timeline: false, fullscreenButton: false,
  infoBox: false, selectionIndicator: false,
});
viewer.scene.globe.enableLighting = false;
viewer.scene.globe.baseColor = Cesium.Color.fromCssColorString('#0b1a2e');
viewer.scene.fog.enabled = false;
viewer.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(-20, 86, 13.5e6) });

const IMG_W = 1440, IMG_H = 400;
const canvases = [0, 1].map(() => Object.assign(document.createElement('canvas'), { width: IMG_W, height: IMG_H }));
let flip = 0;
const material = Cesium.Material.fromType('Image', { image: canvases[0] });
viewer.scene.primitives.add(new Cesium.Primitive({
  geometryInstances: new Cesium.GeometryInstance({
    geometry: new Cesium.RectangleGeometry({
      rectangle: Cesium.Rectangle.fromDegrees(-180, spec.latMin, 180, 90),
      vertexFormat: Cesium.MaterialAppearance.MaterialSupport.TEXTURED.vertexFormat,
      granularity: Cesium.Math.toRadians(0.5),
    }),
  }),
  appearance: new Cesium.MaterialAppearance({
    material, translucent: true, flat: true,
    materialSupport: Cesium.MaterialAppearance.MaterialSupport.TEXTURED,
  }),
  asynchronous: false,
}));

// brush outline that follows the cursor
const brushEntity = viewer.entities.add({
  show: false,
  position: Cesium.Cartesian3.fromDegrees(0, 90),
  ellipse: {
    semiMajorAxis: new Cesium.CallbackProperty(() => state.brushKm * 1000, false),
    semiMinorAxis: new Cesium.CallbackProperty(() => state.brushKm * 1000, false),
    fill: true, material: Cesium.Color.WHITE.withAlpha(0.08),
    outline: true, outlineColor: Cesium.Color.WHITE.withAlpha(0.7), height: 0,
  },
});

// ---------------------------------------------------------------- helpers
function pickLatLon(pos) {
  const c = viewer.camera.pickEllipsoid(pos, viewer.scene.globe.ellipsoid);
  if (!c) return null;
  const g = Cesium.Cartographic.fromCartesian(c);
  return { lat: Cesium.Math.toDegrees(g.latitude), lon: Cesium.Math.toDegrees(g.longitude), cart: c };
}

function cellAt(lat, lon) {
  const [x, y] = latLonToXY(lat, lon);
  const i = Math.floor((x + spec.L) / spec.dx), j = Math.floor((y + spec.L) / spec.dx);
  if (i < 0 || j < 0 || i >= spec.N || j >= spec.N || lat < spec.latMin) return null;
  return { cell: j * spec.N + i, x, y };
}

const doyOf = (d) => d % 365;
const yearOf = (d) => Math.floor(d / 365) + 1;

function stormParams() {
  return state.storms.map((s) => {
    const [x, y] = latLonToXY(s.lat, s.lon);
    return { x, y, depth: s.depth, radius: s.radius * scaleFactor(s.lat) };
  });
}

function advanceStorms(days) {
  for (const s of state.storms) {
    s.age += days;
    s.depth = s.depth0 * Math.min(1, s.age / 0.5) * Math.max(0, 1 - (s.age / s.life) ** 2);
    // drift east-north-east ~450 km/day
    s.lon += Math.min(15, (450 * days) / (111 * Math.max(0.15, Math.cos((s.lat * Math.PI) / 180))));
    s.lat = Math.min(89, s.lat + 60 * days / 111);
    if (s.lon > 180) s.lon -= 360;
  }
  for (const s of state.storms.filter((t) => t.age >= t.life)) viewer.entities.remove(s.entity);
  state.storms = state.storms.filter((t) => t.age < t.life);
}

function addStorm(lat, lon) {
  if (state.storms.length >= 8) {
    const old = state.storms.shift();
    viewer.entities.remove(old.entity);
  }
  const s = { lat, lon, depth0: 28, depth: 0, radius: 650e3, age: 0, life: 6 };
  s.entity = viewer.entities.add({
    position: new Cesium.CallbackPositionProperty(() => Cesium.Cartesian3.fromDegrees(s.lon, s.lat), false),
    label: {
      text: 'L', font: 'bold 30px system-ui, sans-serif',
      fillColor: Cesium.Color.fromCssColorString('#e66767'), outlineColor: Cesium.Color.BLACK,
      outlineWidth: 4, style: Cesium.LabelStyle.FILL_AND_OUTLINE,
      verticalOrigin: Cesium.VerticalOrigin.CENTER, horizontalOrigin: Cesium.HorizontalOrigin.CENTER,
      disableDepthTestDistance: Number.POSITIVE_INFINITY,
    },
    ellipse: {
      semiMajorAxis: s.radius, semiMinorAxis: s.radius, height: 0, fill: false, outline: true,
      outlineColor: new Cesium.CallbackProperty(
        () => Cesium.Color.fromCssColorString('#e66767').withAlpha(0.25 + 0.6 * (s.depth / s.depth0)), false),
    },
  });
  state.storms.push(s);
}

// ---------------------------------------------------------------- UI wiring
const fmt = {
  warming: (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} °C`,
  oceanHeat: (v) => `${v.toFixed(2)}×`,
  windScale: (v) => `${v.toFixed(2)}×`,
  tau: (v) => `${Math.round(v * 100)}%`,
  albIce: (v) => v.toFixed(2),
  albMelt: (v) => v.toFixed(2),
};
for (const key of Object.keys(fmt)) {
  const input = $(key), out = $(key + 'Out');
  const sync = () => {
    settings[key] = parseFloat(input.value);
    out.textContent = fmt[key](settings[key]);
    if (key === 'warming') {
      document.querySelectorAll('#scenarios button').forEach((b) =>
        b.classList.toggle('on', parseFloat(b.dataset.warm) === settings.warming));
    }
  };
  input.addEventListener('input', sync);
  sync();
}
document.querySelectorAll('#scenarios button').forEach((b) => b.addEventListener('click', () => {
  $('warming').value = b.dataset.warm;
  $('warming').dispatchEvent(new Event('input'));
}));

const brushInput = $('brushR');
const syncBrush = () => { state.brushKm = +brushInput.value; $('brushROut').textContent = `${state.brushKm} km`; };
brushInput.addEventListener('input', syncBrush);
syncBrush();

function setTool(tool) {
  state.tool = tool;
  document.querySelectorAll('#tools button').forEach((b) => b.classList.toggle('on', b.dataset.tool === tool));
  const nav = tool === 'nav';
  const ctl = viewer.scene.screenSpaceCameraController;
  ctl.enableRotate = nav;
  ctl.enableTranslate = nav;
  viewer.scene.canvas.style.cursor = nav ? '' : 'crosshair';
  brushEntity.show = false;
}
document.querySelectorAll('#tools button').forEach((b) => b.addEventListener('click', () => setTool(b.dataset.tool)));

const LEGENDS = [
  { stops: ['#6b859e', '#f5faff'], labels: ['Thin ice', 'Thick ice (≥2 m)'], note: 'Opacity follows concentration; a blue tint marks surface melt and melt ponds.' },
  { stops: ['#104281', '#3987e5', '#cde2fb'], labels: ['15%', '58%', '100%'], note: 'Fraction of each cell covered by ice. Extent counts cells above 15%.' },
  { stops: ['#104281', '#3987e5', '#cde2fb'], labels: ['0 m', '2 m', '≥4 m'], note: 'Mean thickness of the ice-covered part of each cell.' },
  { stops: ['#b7d3f6', '#3987e5', '#383835', '#e66767', '#f6c2b6'], labels: ['−32 °C', '−1.8 °C', '+12 °C'], note: 'Ice surface temperature where ice covers >15%, otherwise mixed-layer ocean temperature. Neutral = freezing point of sea water.' },
  { stops: ['#4a2412', '#d95926', '#fbd0b9'], labels: ['0', '11 km/day', '≥22 km/day'], note: 'Free-drift ice velocity from geostrophic winds, reduced in compact pack.' },
];
function setMode(m) {
  view.mode = m;
  document.querySelectorAll('#modes button').forEach((b) => b.classList.toggle('on', +b.dataset.mode === m));
  const lg = LEGENDS[m];
  $('legendBar').style.background = `linear-gradient(90deg, ${lg.stops.join(', ')})`;
  $('legendLabels').replaceChildren(...lg.labels.map((t) => Object.assign(document.createElement('span'), { textContent: t })));
  $('legendNote').textContent = lg.note;
}
document.querySelectorAll('#modes button').forEach((b) => b.addEventListener('click', () => setMode(+b.dataset.mode)));
setMode(0);

$('trails').addEventListener('change', (e) => { view.trails = e.target.checked; if (!view.trails) sim?.clearTrails(); });
$('shading').addEventListener('change', (e) => { view.shading = e.target.checked; });

function setPlaying(p) {
  state.playing = p;
  $('playBtn').classList.toggle('paused', !p);
  $('playBtn').setAttribute('aria-label', p ? 'Pause' : 'Play');
}
$('playBtn').addEventListener('click', () => setPlaying(!state.playing));
window.addEventListener('keydown', (e) => {
  if (e.code === 'Space' && !['INPUT', 'SELECT', 'BUTTON'].includes(document.activeElement?.tagName)) {
    e.preventDefault();
    setPlaying(!state.playing);
  }
});
$('speed').addEventListener('change', (e) => { state.speed = +e.target.value; });
$('clearStorms').addEventListener('click', () => {
  state.storms.forEach((s) => viewer.entities.remove(s.entity));
  state.storms = [];
});
$('controlsToggle').addEventListener('click', () => {
  const c = $('controls').classList.toggle('collapsed');
  $('controlsToggle').setAttribute('aria-expanded', String(!c));
});
if (window.matchMedia('(max-width: 820px)').matches) $('controls').classList.add('collapsed');

const chart = new SeasonChart($('chart'), $('chartTip'));
document.querySelectorAll('#metric button').forEach((b) => b.addEventListener('click', () => {
  chart.setMetric(+b.dataset.metric);
  document.querySelectorAll('#metric button').forEach((x) => x.classList.toggle('on', x === b));
}));

// ---------------------------------------------------------------- pointer
const handler = new Cesium.ScreenSpaceEventHandler(viewer.scene.canvas);
const brushTool = () => ['1', '2', '3'].includes(state.tool);

function updateBrush(ll) {
  if (!ll) { state.brush = null; return; }
  const c = cellAt(ll.lat, ll.lon);
  state.brush = c ? { x: c.x, y: c.y, r: state.brushKm * 1000, mode: +state.tool, strength: 1 } : null;
}

handler.setInputAction((e) => {
  const ll = pickLatLon(e.position);
  if (!ll) return;
  if (state.tool === 'storm') {
    if (cellAt(ll.lat, ll.lon)) addStorm(ll.lat, ll.lon);
  } else if (brushTool()) {
    state.painting = true;
    updateBrush(ll);
  }
}, Cesium.ScreenSpaceEventType.LEFT_DOWN);

handler.setInputAction(() => { state.painting = false; state.brush = null; }, Cesium.ScreenSpaceEventType.LEFT_UP);

handler.setInputAction((e) => {
  const ll = pickLatLon(e.endPosition);
  const c = ll && cellAt(ll.lat, ll.lon);
  state.hover = c ? { ...c, lat: ll.lat, lon: ll.lon, sx: e.endPosition.x, sy: e.endPosition.y } : null;
  if (brushTool() && ll) {
    brushEntity.show = true;
    brushEntity.position = ll.cart;
  } else {
    brushEntity.show = false;
  }
  if (state.painting) updateBrush(ll);
  if (!state.hover) $('probe').hidden = true;
}, Cesium.ScreenSpaceEventType.MOUSE_MOVE);
viewer.scene.canvas.addEventListener('pointerleave', () => {
  state.hover = null; state.painting = false; state.brush = null;
  $('probe').hidden = true; brushEntity.show = false;
});

// ---------------------------------------------------------------- simulation
let sim = null;
let geo = null;

function step() {
  const doy = doyOf(state.simDay);
  const lastOfDay = Math.round(state.simDay * STEPS_PER_DAY) % STEPS_PER_DAY === STEPS_PER_DAY - 1;
  const meta = lastOfDay ? { year: yearOf(state.simDay), doy: Math.floor(doy) } : null;
  sim.step(doy, settings, stormParams(), state.painting ? state.brush : null, meta);
  advanceStorms(1 / STEPS_PER_DAY);
  state.simDay += 1 / STEPS_PER_DAY;
}

function handleSamples(samples) {
  for (const { meta, values } of samples) {
    const [extent, , volume, thick] = values;
    chart.add(meta.year, meta.doy, extent, volume);
    let ys = state.yearStats.get(meta.year);
    if (!ys) state.yearStats.set(meta.year, ys = { min: Infinity, minDoy: 0, max: -Infinity, maxDoy: 0 });
    if (extent < ys.min) { ys.min = extent; ys.minDoy = meta.doy; }
    if (extent > ys.max) { ys.max = extent; ys.maxDoy = meta.doy; }
    state.latest = { extent, volume, thick, ...meta };
  }
  if (samples.length) updateTiles();
}

function updateTiles() {
  const l = state.latest;
  if (!l) return;
  $('tExtent').textContent = l.extent.toFixed(2);
  $('tVolume').textContent = l.volume.toFixed(1);
  $('tThick').textContent = l.thick.toFixed(2);
  // most recent completed summer minimum (minimum after day 200)
  const y = l.doy > 280 ? l.year : l.year - 1;
  const ys = state.yearStats.get(y);
  if (ys && ys.minDoy > 180) {
    $('tMinLabel').textContent = `Year ${y} minimum`;
    $('tMin').textContent = ys.min.toFixed(2);
    $('tMinUnit').textContent = `M km² · ${formatDoy(ys.minDoy)}`;
  }
  $('legendCurrent').textContent = `Year ${l.year}`;
}

async function spinUp() {
  state.ready = false;
  $('loading').classList.remove('done');
  const total = SPINUP_YEARS * 365 * STEPS_PER_DAY;
  for (let done = 0; done < total;) {
    const n = Math.min(120, total - done);
    const t0 = performance.now();
    for (let k = 0; k < n; k++) step();
    const t1 = performance.now();
    done += n;
    handleSamples(await sim.flushStats());
    const t2 = performance.now();
    await sim.idle();
    if (window.__debug) console.info(`[${(t0 / 1000).toFixed(2)}s] chunk ${n}: encode ${(t1 - t0).toFixed(1)}ms stats ${(t2 - t1).toFixed(1)}ms idle ${(performance.now() - t2).toFixed(1)}ms`);
    $('loadMsg').textContent = `Spinning up the ice pack: year ${yearOf(state.simDay)} of ${SPINUP_YEARS}, ${formatDoy(doyOf(state.simDay))}`;
    $('loadBar').style.width = `${(100 * done) / total}%`;
    updateClock();
    refreshImage();
  }
  $('loading').classList.add('done');
  state.ready = true;
}

async function reset() {
  state.simDay = 0;
  state.yearStats.clear();
  chart.clear();
  state.latest = null;
  sim.reset(initialState(spec, geo));
  sim.clearTrails();
  await spinUp();
}
$('resetBtn').addEventListener('click', () => { if (state.ready) reset(); });

async function refreshImage() {
  const px = await sim.renderImage({ mode: view.mode, trails: view.trails, shading: view.shading, day: doyOf(state.simDay) });
  if (!px) return;
  flip ^= 1;
  canvases[flip].getContext('2d').putImageData(new ImageData(px, IMG_W, IMG_H), 0, 0);
  material.uniforms.image = canvases[flip];
}

let lastProbe = 0;
async function refreshProbe(now) {
  const h = state.hover, el = $('probe');
  if (!h || now - lastProbe < 80) return;
  lastProbe = now;
  const ocean = geo[h.cell * 4 + 3] > 0.5;
  const r = ocean ? await sim.probe(h.cell) : null;
  if (ocean && !r) return;
  if (!state.hover) return;
  const rows = [];
  if (!ocean) rows.push(['Land', '']);
  else {
    const [V, A, To, Ts] = r.state;
    const [u, v, Ta, p] = r.aux;
    const hgt = A > 0.001 ? V / A : 0;
    rows.push(['Ice cover', `${Math.round(A * 100)}%`]);
    if (A > 0.001) rows.push(['Thickness', `${hgt.toFixed(2)} m`]);
    if (A > 0.15) rows.push(['Ice surface', `${Ts.toFixed(1)} °C`]);
    rows.push(['Ocean mixed layer', `${To.toFixed(1)} °C`]);
    rows.push(['Air', `${Ta.toFixed(1)} °C`]);
    if (A > 0.01) rows.push(['Drift', `${(Math.hypot(u, v) * 86.4).toFixed(1)} km/day`]);
    rows.push(['Pressure anomaly', `${p >= 0 ? '+' : ''}${p.toFixed(1)} hPa`]);
  }
  const head = Object.assign(document.createElement('div'), {
    className: 'p-head',
    textContent: `${Math.abs(h.lat).toFixed(1)}°${h.lat >= 0 ? 'N' : 'S'}  ${Math.abs(h.lon).toFixed(1)}°${h.lon >= 0 ? 'E' : 'W'}`,
  });
  el.replaceChildren(head, ...rows.map(([k, v]) => {
    const row = Object.assign(document.createElement('div'), { className: 'p-row' });
    row.append(Object.assign(document.createElement('span'), { textContent: k }),
      Object.assign(document.createElement('strong'), { textContent: v }));
    return row;
  }));
  el.hidden = false;
  const rect = viewer.scene.canvas.getBoundingClientRect();
  let x = rect.left + h.sx + 16, y = rect.top + h.sy + 16;
  if (x + el.offsetWidth > innerWidth - 8) x = rect.left + h.sx - el.offsetWidth - 16;
  if (y + el.offsetHeight > innerHeight - 8) y = rect.top + h.sy - el.offsetHeight - 16;
  el.style.left = `${x}px`;
  el.style.top = `${y}px`;
}

function updateClock() {
  const doy = doyOf(state.simDay);
  $('dateYear').textContent = `Year ${yearOf(state.simDay)}`;
  $('dateDay').textContent = formatDoy(doy);
  $('seasonFill').style.width = `${(doy / 365) * 100}%`;
}

let last = performance.now();
let frameCount = 0;
function frame(now) {
  if (window.__debug && ++frameCount % 60 === 0) console.info(`[${(now / 1000).toFixed(2)}s] frame ${frameCount}`);
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (sim && state.ready && !sim.lost) {
    if (state.playing) {
      state.acc += state.speed * dt * STEPS_PER_DAY;
      const n = Math.min(Math.floor(state.acc), MAX_STEPS_PER_FRAME);
      state.acc = Math.min(state.acc - n, 4);
      for (let k = 0; k < n; k++) step();
      if (n > 0) sim.flushStats().then(handleSamples);
    }
    if (view.trails) sim.animateTrails(doyOf(state.simDay), settings, stormParams(), 2.5 * spec.dx);
    refreshImage();
    refreshProbe(now);
    updateClock();
  }
  chart.draw();
  requestAnimationFrame(frame);
}

function fail(msg) {
  const card = document.querySelector('#loading .card');
  card.classList.add('error');
  card.querySelector('h1').textContent = 'Simulation unavailable';
  $('loadMsg').textContent = msg;
  card.querySelector('.progress').remove();
  const close = Object.assign(document.createElement('button'), { className: 'btn', textContent: 'Explore the globe anyway' });
  close.addEventListener('click', () => $('loading').classList.add('done'));
  card.append(close);
}

// test hook, only with ?debug
if (window.__debug) window.__arctic = { addStorm, setTool, setMode, setPlaying, state, settings, viewer };

async function main() {
  requestAnimationFrame(frame);
  if (!navigator.gpu) {
    fail('This page needs WebGPU. Use a recent Chrome, Edge, or Safari 26+, or Firefox 141+ on Windows, and serve the page from http://localhost or https.');
    return;
  }
  try {
    $('loadMsg').textContent = 'Rasterising coastlines onto the model grid…';
    geo = await buildGeo(spec, LAND_URL);
    $('loadMsg').textContent = 'Compiling WebGPU compute shaders…';
    sim = await IceSim.create(spec, geo, initialState(spec, geo));
    await spinUp();
  } catch (err) {
    console.error(err);
    fail(err.message || String(err));
  }
}
main();
