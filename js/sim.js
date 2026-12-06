// WebGPU engine: owns buffers & pipelines, steps the model, produces images and stats.
import * as S from './shaders.js';

const STEP_SECONDS = 6 * 3600;           // 4 model steps per day
export const STEPS_PER_DAY = 4;
const PARAM_FLOATS = 20 + 8 * 4;
const N_PARTICLES = 12000;
const STAGING_SLOTS = 1024;

export class IceSim {
  static async create(spec, geo, state0) {
    if (!navigator.gpu) throw new Error('WebGPU is not available in this browser.');
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error('No WebGPU adapter found.');
    const info = adapter.info || {};
    console.info(`WebGPU adapter: ${info.vendor || '?'} ${info.architecture || ''} ${info.description || ''}`.trim());
    const device = await adapter.requestDevice();
    const sim = new IceSim(device, spec, geo);
    sim.reset(state0);
    return sim;
  }

  constructor(device, spec, geo) {
    this.device = device;
    this.spec = spec;
    this.imgW = 1440;
    this.imgH = 400;
    this.params = new Float32Array(PARAM_FLOATS);
    this.colorParams = new Float32Array(12);
    this.stepCount = 0;
    this.frame = 0;
    this.lost = false;
    device.lost.then((info) => { this.lost = true; console.error('WebGPU device lost', info); });

    const { N } = spec;
    const cells = N * N;
    const U = GPUBufferUsage;
    const mk = (size, usage, label) => device.createBuffer({ size, usage, label });

    this.paramBuf = mk(PARAM_FLOATS * 4, U.UNIFORM | U.COPY_DST, 'params');
    this.colorBuf = mk(this.colorParams.byteLength, U.UNIFORM | U.COPY_DST, 'colorParams');
    this.geoBuf = mk(cells * 16, U.STORAGE | U.COPY_DST, 'geo');
    this.stA = mk(cells * 16, U.STORAGE | U.COPY_DST | U.COPY_SRC, 'stateA');
    this.stB = mk(cells * 16, U.STORAGE | U.COPY_SRC, 'stateB');
    this.aux = mk(cells * 16, U.STORAGE | U.COPY_SRC, 'aux');
    this.nPartials = Math.ceil(cells / 256);
    this.partials = mk(this.nPartials * 16, U.STORAGE, 'partials');
    this.result = mk(16, U.STORAGE | U.COPY_SRC, 'statsResult');
    this.parts = mk(N_PARTICLES * 16, U.STORAGE | U.COPY_DST, 'particles');
    this.trail = mk(4 * cells * 4, U.STORAGE | U.COPY_DST, 'trail');
    this.img = mk(this.imgW * this.imgH * 4, U.STORAGE | U.COPY_SRC, 'image');
    this.imgRead = mk(this.imgW * this.imgH * 4, U.MAP_READ | U.COPY_DST, 'imageRead');
    this.probeRead = mk(32, U.MAP_READ | U.COPY_DST, 'probeRead');
    this.staging = [0, 1, 2].map((i) => ({
      buf: mk(STAGING_SLOTS * 16, U.MAP_READ | U.COPY_DST, 'stats' + i), busy: false, meta: [],
    }));
    device.queue.writeBuffer(this.geoBuf, 0, geo);
    const p0 = new Float32Array(N_PARTICLES * 4);
    for (let i = 0; i < N_PARTICLES; i++) p0[i * 4 + 2] = 1e9; // force respawn
    device.queue.writeBuffer(this.parts, 0, p0);

    const pipe = (code, label) => device.createComputePipeline({
      layout: 'auto', label, compute: { module: device.createShaderModule({ code, label }), entryPoint: 'main' },
    });
    const bind = (pl, bufs) => device.createBindGroup({
      layout: pl.getBindGroupLayout(0),
      entries: bufs.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });

    const pVel = pipe(S.VELOCITY, 'velocity');
    const pAdv = pipe(S.ADVECT, 'advect');
    const pThermo = pipe(S.THERMO, 'thermo');
    const pS1 = pipe(S.STATS1, 'stats1');
    const pS2 = pipe(S.STATS2, 'stats2');
    const pDecay = pipe(S.TRAIL_DECAY, 'trailDecay');
    const pPart = pipe(S.PARTICLES, 'particles');
    const pColor = pipe(S.COLORIZE, 'colorize');

    const P = this.paramBuf, G = this.geoBuf;
    this.passes = {
      vel: [pVel, bind(pVel, [P, G, this.stA, this.aux])],
      adv: [pAdv, bind(pAdv, [P, G, this.stA, this.aux, this.stB])],
      thermo: [pThermo, bind(pThermo, [P, G, this.stB, this.aux, this.stA])],
      s1: [pS1, bind(pS1, [P, G, this.stA, this.partials])],
      s2: [pS2, bind(pS2, [this.partials, this.result])],
      decay: [pDecay, bind(pDecay, [this.trail])],
      part: [pPart, bind(pPart, [P, G, this.stA, this.aux, this.parts, this.trail])],
      color: [pColor, bind(pColor, [this.colorBuf, G, this.stA, this.aux, this.trail, this.img])],
    };
    this.imgPending = false;
    this.probePending = false;
  }

  reset(state0) {
    this.device.queue.writeBuffer(this.stA, 0, state0);
    this.stepCount = 0;
  }

  // settings: {warming, oceanHeat, windScale, tau, albIce, albMelt}
  // storms: [{x, y, depth, radius}], brush: {x, y, r, mode, strength} | null
  writeParams(day, settings, storms, brush, vizDt = 0) {
    const p = this.params;
    const { N, L, dx } = this.spec;
    p.set([N, STEP_SECONDS, day, settings.warming, settings.oceanHeat, settings.windScale,
      settings.tau, settings.albIce, settings.albMelt, L, dx, Math.min(storms.length, 8)]);
    if (brush) p.set([brush.x, brush.y, brush.r, brush.mode, brush.strength], 12);
    else p.set([0, 0, 1, 0, 0], 12);
    p[17] = (this.frame * 7919) % 1e6;
    p[18] = vizDt;
    storms.slice(0, 8).forEach((s, i) => p.set([s.x, s.y, s.depth, s.radius], 20 + i * 4));
    this.device.queue.writeBuffer(this.paramBuf, 0, p);
  }

  dispatch(enc, name, x, y = 1) {
    const [pl, bg] = this.passes[name];
    const pass = enc.beginComputePass();
    pass.setPipeline(pl);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(x, y);
    pass.end();
  }

  // One model step. If statsMeta is given, also record a statistics sample.
  step(day, settings, storms, brush, statsMeta) {
    const g = Math.ceil(this.spec.N / 16);
    this.writeParams(day, settings, storms, brush);
    const enc = this.device.createCommandEncoder();
    this.dispatch(enc, 'vel', g, g);
    this.dispatch(enc, 'adv', g, g);
    this.dispatch(enc, 'thermo', g, g);
    if (statsMeta) {
      const st = this.currentStaging();
      if (st) {
        this.dispatch(enc, 's1', this.nPartials);
        this.dispatch(enc, 's2', 1);
        enc.copyBufferToBuffer(this.result, 0, st.buf, st.meta.length * 16, 16);
        st.meta.push(statsMeta);
      }
    }
    this.device.queue.submit([enc.finish()]);
    this.stepCount++;
  }

  currentStaging() {
    if (this.activeStaging && this.activeStaging.meta.length < STAGING_SLOTS) return this.activeStaging;
    if (this.activeStaging) return null; // full; wait for flush
    this.activeStaging = this.staging.find((s) => !s.busy) || null;
    return this.activeStaging;
  }

  // Map the staging buffer that collected samples; resolves to [{meta, values}]
  async flushStats() {
    const st = this.activeStaging;
    this.activeStaging = null;
    if (!st || st.meta.length === 0) return [];
    st.busy = true;
    const meta = st.meta;
    st.meta = [];
    await st.buf.mapAsync(GPUMapMode.READ, 0, meta.length * 16);
    const f = new Float32Array(st.buf.getMappedRange(0, meta.length * 16)).slice();
    st.buf.unmap();
    st.busy = false;
    return meta.map((m, i) => ({ meta: m, values: f.subarray(i * 4, i * 4 + 4) }));
  }

  // Advect drift-streak particles (visual only) for one display frame
  animateTrails(day, settings, storms, vizDt) {
    this.frame++;
    this.writeParams(day, settings, storms, null, vizDt);
    const enc = this.device.createCommandEncoder();
    this.dispatch(enc, 'decay', Math.ceil((4 * this.spec.N * this.spec.N) / 256));
    this.dispatch(enc, 'part', Math.ceil(N_PARTICLES / 256));
    this.device.queue.submit([enc.finish()]);
  }

  clearTrails() {
    this.device.queue.writeBuffer(this.trail, 0, new Uint32Array(4 * this.spec.N * this.spec.N));
  }

  // Render the equirectangular overlay image. Resolves to Uint8ClampedArray or null if busy.
  async renderImage(opts) {
    if (this.imgPending) return null;
    this.imgPending = true;
    const { N, L, dx, latMin } = this.spec;
    this.colorParams.set([this.imgW, this.imgH, latMin, opts.mode, opts.trails ? 1 : 0,
      opts.shading ? 1 : 0, opts.day, N, L, dx, 0, 0]);
    this.device.queue.writeBuffer(this.colorBuf, 0, this.colorParams);
    const enc = this.device.createCommandEncoder();
    this.dispatch(enc, 'color', Math.ceil(this.imgW / 16), Math.ceil(this.imgH / 16));
    enc.copyBufferToBuffer(this.img, 0, this.imgRead, 0, this.imgW * this.imgH * 4);
    this.device.queue.submit([enc.finish()]);
    try {
      await this.imgRead.mapAsync(GPUMapMode.READ);
      const out = new Uint8ClampedArray(this.imgRead.getMappedRange().slice(0));
      this.imgRead.unmap();
      return out;
    } finally {
      this.imgPending = false;
    }
  }

  // Read state + aux for one cell. Resolves to {state:[V,A,To,Ts], aux:[u,v,Ta,slp]} or null.
  async probe(cell) {
    if (this.probePending) return null;
    this.probePending = true;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.stA, cell * 16, this.probeRead, 0, 16);
    enc.copyBufferToBuffer(this.aux, cell * 16, this.probeRead, 16, 16);
    this.device.queue.submit([enc.finish()]);
    try {
      await this.probeRead.mapAsync(GPUMapMode.READ);
      const f = new Float32Array(this.probeRead.getMappedRange().slice(0));
      this.probeRead.unmap();
      return { state: Array.from(f.subarray(0, 4)), aux: Array.from(f.subarray(4, 8)) };
    } finally {
      this.probePending = false;
    }
  }

  idle() { return this.device.queue.onSubmittedWorkDone(); }
}
