// Seasonal-cycle chart: one line per model year, current year emphasised.
const MONTHS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'];
const MONTH_START = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
const MONTH_NAMES = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

export function formatDoy(doy) {
  const d = Math.floor(doy);
  let m = 11;
  while (MONTH_START[m] > d) m--;
  return `${MONTH_NAMES[m]} ${d - MONTH_START[m] + 1}`;
}

function css(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

export class SeasonChart {
  constructor(canvas, tooltip) {
    this.canvas = canvas;
    this.tooltip = tooltip;
    this.years = new Map();   // year -> Float32Array(365) of [extent, volume] interleaved (NaN = missing)
    this.metric = 0;          // 0 extent, 1 volume
    this.currentYear = 0;
    this.hoverDoy = null;
    this.dirty = true;
    canvas.addEventListener('pointermove', (e) => this.onMove(e));
    canvas.addEventListener('pointerleave', () => { this.hoverDoy = null; this.tooltip.hidden = true; this.dirty = true; });
    new ResizeObserver(() => { this.dirty = true; }).observe(canvas);
  }

  clear() { this.years.clear(); this.dirty = true; }

  add(year, doy, extent, volume) {
    if (!this.years.has(year)) this.years.set(year, new Float32Array(730).fill(NaN));
    const a = this.years.get(year);
    const d = Math.min(364, Math.floor(doy));
    a[d * 2] = extent;
    a[d * 2 + 1] = volume;
    this.currentYear = Math.max(this.currentYear, year);
    // keep the last 12 years
    for (const y of this.years.keys()) if (y < this.currentYear - 11) this.years.delete(y);
    this.dirty = true;
  }

  value(year, doy) {
    const a = this.years.get(year);
    return a ? a[Math.min(364, Math.floor(doy)) * 2 + this.metric] : NaN;
  }

  setMetric(m) { this.metric = m; this.dirty = true; }

  layout() {
    const dpr = window.devicePixelRatio || 1;
    const w = this.canvas.clientWidth, h = this.canvas.clientHeight;
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
    }
    let max = this.metric === 0 ? 18 : 30;
    for (const a of this.years.values()) for (let d = 0; d < 365; d++) {
      const v = a[d * 2 + this.metric];
      if (v > max) max = Math.ceil(v / 5) * 5;
    }
    const pad = { l: 34, r: 10, t: 8, b: 20 };
    return { dpr, w, h, max, pad, pw: w - pad.l - pad.r, ph: h - pad.t - pad.b };
  }

  onMove(e) {
    const g = this.layout();
    const r = this.canvas.getBoundingClientRect();
    const x = e.clientX - r.left - g.pad.l;
    this.hoverDoy = Math.max(0, Math.min(364, Math.round((x / g.pw) * 364)));
    this.dirty = true;
    this.updateTooltip(e.clientX - r.left, g);
  }

  updateTooltip(px, g) {
    const tt = this.tooltip;
    if (this.hoverDoy == null) { tt.hidden = true; return; }
    const unit = this.metric === 0 ? 'M km²' : 'k km³';
    const rows = [];
    for (const y of [this.currentYear, this.currentYear - 1]) {
      const v = this.value(y, this.hoverDoy);
      if (!Number.isNaN(v)) rows.push([y, v]);
    }
    tt.replaceChildren();
    const head = document.createElement('div');
    head.className = 'tt-head';
    head.textContent = formatDoy(this.hoverDoy);
    tt.append(head);
    if (!rows.length) {
      const d = document.createElement('div'); d.className = 'tt-label'; d.textContent = 'No data yet';
      tt.append(d);
    }
    for (const [y, v] of rows) {
      const row = document.createElement('div'); row.className = 'tt-row';
      const key = document.createElement('span');
      key.className = 'tt-key' + (y === this.currentYear ? ' current' : '');
      const val = document.createElement('strong'); val.textContent = `${v.toFixed(2)} ${unit}`;
      const lab = document.createElement('span'); lab.className = 'tt-label'; lab.textContent = `Year ${y}`;
      row.append(key, val, lab);
      tt.append(row);
    }
    tt.hidden = false;
    let left = px + 12;
    if (left + tt.offsetWidth > g.w) left = px - tt.offsetWidth - 12;
    tt.style.left = `${Math.max(0, left)}px`;
  }

  draw() {
    if (!this.dirty) return;
    this.dirty = false;
    const g = this.layout();
    const ctx = this.canvas.getContext('2d');
    ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
    ctx.clearRect(0, 0, g.w, g.h);
    const X = (d) => g.pad.l + (d / 364) * g.pw;
    const Y = (v) => g.pad.t + g.ph - (v / g.max) * g.ph;
    const grid = css('--grid'), axis = css('--axis'), muted = css('--muted'), series = css('--series-1');

    ctx.font = '11px system-ui, -apple-system, "Segoe UI", sans-serif';
    ctx.fillStyle = muted;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    const step = g.max > 25 ? 10 : 5;
    for (let v = 0; v <= g.max; v += step) {
      ctx.strokeStyle = v === 0 ? axis : grid;
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(g.pad.l, Math.round(Y(v)) + 0.5); ctx.lineTo(g.pad.l + g.pw, Math.round(Y(v)) + 0.5); ctx.stroke();
      ctx.fillText(String(v), g.pad.l - 6, Y(v));
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    MONTHS.forEach((m, i) => ctx.fillText(m, X(MONTH_START[i] + 15), g.pad.t + g.ph + 6));

    const line = (a, color, width, alpha) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.globalAlpha = alpha;
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';
      ctx.beginPath();
      let pen = false, last = null;
      for (let d = 0; d < 365; d++) {
        const v = a[d * 2 + this.metric];
        if (Number.isNaN(v)) { pen = false; continue; }
        pen ? ctx.lineTo(X(d), Y(v)) : ctx.moveTo(X(d), Y(v));
        pen = true; last = [X(d), Y(v)];
      }
      ctx.stroke();
      ctx.globalAlpha = 1;
      return last;
    };
    const years = [...this.years.keys()].sort((a, b) => a - b);
    for (const y of years) if (y !== this.currentYear) {
      const age = this.currentYear - y;
      line(this.years.get(y), muted, 1.25, Math.max(0.2, 0.75 - age * 0.06));
    }
    const cur = this.years.get(this.currentYear);
    if (cur) {
      const end = line(cur, series, 2, 1);
      if (end) {
        ctx.fillStyle = css('--surface');
        ctx.beginPath(); ctx.arc(end[0], end[1], 5, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = series;
        ctx.beginPath(); ctx.arc(end[0], end[1], 3.5, 0, Math.PI * 2); ctx.fill();
      }
    }
    if (this.hoverDoy != null) {
      ctx.strokeStyle = css('--text-secondary');
      ctx.globalAlpha = 0.6;
      ctx.lineWidth = 1;
      const x = Math.round(X(this.hoverDoy)) + 0.5;
      ctx.beginPath(); ctx.moveTo(x, g.pad.t); ctx.lineTo(x, g.pad.t + g.ph); ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }
}
