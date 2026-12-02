// Nonogram solver v2 — probe-driven engine for dense Bernoulli puzzles.
// Design (from v2 diagnosis): at density ~0.5, exact line solving alone forces
// ~nothing at the root and no line has few placements, so the primary inference
// is PROBING (try both values of a cell on a copy, propagate, fix the cell when
// one value contradicts), and search branches on cells ordered by probe gains.
// State: per-row / per-column BigInt filled/empty masks (cheap copies, no line
// extraction). Line solver: forward/backward DP over (blocks, position) with
// forced cells computed in O(nb*L) via per-block start prefix sums; results
// memoized per line on (filledMask, emptyMask).
// Deterministic: fixed orders everywhere, work budget in uncached line solves,
// no clock, no RNG.

const BIT = [];
for (let j = 0; j < 72; j++) BIT.push(1n << BigInt(j));

// ---- line solver core (scratch-reusing, no allocation) ----
const SC = {
  filled: new Uint8Array(72), empty: new Uint8Array(72),
  pf: new Int32Array(73), pe: new Int32Array(73),
  fwd: new Uint8Array(40 * 73), bwd: new Uint8Array(40 * 73),
  vs: new Uint8Array(73), ps: new Int32Array(74), cover: new Uint8Array(72),
  cnt: new Float64Array(40 * 73), minNeed: new Int32Array(41), center: new Float64Array(40),
};
// Returns { ok, fF, fE }: fF/fE are BigInt masks of cells forced filled/empty.
function lineSolveCore(clue, fM, eM, L) {
  const nb = clue.length, W = L + 1;
  const { filled, empty, pf, pe, fwd, bwd, vs, ps, cover } = SC;
  for (let j = 0; j < L; j++) {
    filled[j] = (fM & BIT[j]) !== 0n ? 1 : 0;
    empty[j] = (eM & BIT[j]) !== 0n ? 1 : 0;
  }
  pf[0] = 0; pe[0] = 0;
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  // forward
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const len = clue[b - 1], base = b * W, prev = (b - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && !filled[i - 1] && fwd[base + i - 1]) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && pe[s + len] - pe[s] === 0) {
          if (b - 1 === 0) { if (fwd[s]) v = 1; }
          else if (s > 0 && !filled[s - 1] && fwd[prev + s - 1]) v = 1;
        }
      }
      fwd[base + i] = v;
    }
  }
  if (!fwd[nb * W + L]) return NO;
  // backward
  const last = nb * W;
  for (let i = 0; i <= L; i++) bwd[last + i] = (pf[L] - pf[i]) === 0 ? 1 : 0;
  for (let b = nb - 1; b >= 0; b--) {
    const len = clue[b], base = b * W, next = (b + 1) * W;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && !filled[i] && bwd[base + i + 1]) v = 1;
      else if (i + len <= L && pe[i + len] - pe[i] === 0) {
        if (b === nb - 1) { if (bwd[next + i + len]) v = 1; }
        else if (i + len < L && !filled[i + len] && bwd[next + i + len + 1]) v = 1;
      }
      bwd[base + i] = v;
    }
  }
  // coverable: cell covered by some valid block start (prefix sums per block)
  cover.fill(0, 0, L);
  for (let b = 0; b < nb; b++) {
    const len = clue[b], base = b * W, next = (b + 1) * W, maxS = L - len;
    for (let s = 0; s <= maxS; s++) {
      let ok = pe[s + len] - pe[s] === 0;
      if (ok) {
        if (b === 0) ok = !!fwd[s];
        else ok = s > 0 && !filled[s - 1] && !!fwd[base + s - 1];
      }
      if (ok) {
        if (b === nb - 1) ok = !!bwd[next + s + len];
        else ok = s + len < L && !filled[s + len] && !!bwd[next + s + len + 1];
      }
      vs[s] = ok ? 1 : 0;
    }
    ps[0] = 0;
    for (let t = 1; t <= L; t++) ps[t] = ps[t - 1] + (t - 1 <= maxS ? vs[t - 1] : 0);
    for (let j = 0; j < L; j++) {
      if (cover[j]) continue;
      const lo = j - len + 1 > 0 ? j - len + 1 : 0;
      const hi = j < maxS ? j : maxS;
      if (hi >= lo && ps[hi + 1] - ps[lo] > 0) cover[j] = 1;
    }
  }
  let fF = 0n, fE = 0n;
  for (let j = 0; j < L; j++) {
    const canFill = cover[j] === 1;
    let canEmpty = false;
    if (!filled[j]) {
      for (let b = 0; b <= nb; b++) {
        if (fwd[b * W + j] && bwd[b * W + j + 1]) { canEmpty = true; break; }
      }
    }
    if (!canFill && !canEmpty) return NO;
    if (!canEmpty) fF |= BIT[j];
    else if (!canFill) fE |= BIT[j];
  }
  return { ok: true, fF, fE };
}
const NO = { ok: false, fF: 0n, fE: 0n };

class BudgetHit extends Error {}
class ProbeAbort extends Error {}

export class Solver {
  constructor(rowClues, colClues, opts = {}) {
    this.rows = rowClues; this.cols = colClues;
    this.R = rowClues.length; this.C = colClues.length;
    this.workCap = opts.workCap ?? 2_000_000;
    this.nodeCap = opts.nodeCap ?? 100_000;
    this.useProbe = opts.probe !== false;
    this.probeDepth = opts.probeDepth ?? Infinity; // search depths that get probing
    this.probeMinDepth = opts.probeMinDepth ?? 0; // skip probing above this depth
    this.probeBudget = opts.probeBudget ?? 60; // uncached line solves per probe
    this.probesPerNode = opts.probesPerNode ?? 400; // probe cap per search node
    this.branchStrategy = opts.branchStrategy ?? 'gain'; // 'gain' | 'mrv' | 'rowmajor' | 'colmajor'
    this.probeTopLines = opts.probeTopLines ?? 0; // if >0: probe only cells in the T tightest lines
    this.enumCap = opts.enumCap ?? 48; // placements tried per line branch
    this.lds = opts.lds ?? false; // limited-discrepancy search over the gain heuristic
    this.discLeft = 0;
    this.depth = 0;
    this.probeActive = false;
    this.probeUsed = 0;
    this.work = 0;
    this.stats = { lineSolves: 0, cacheHits: 0, probes: 0, probeRounds: 0, nodes: 0, fixations: 0, branches: 0 };
    this.rowCache = rowClues.map(() => new Map());
    this.colCache = colClues.map(() => new Map());
    this.rowCountCache = rowClues.map(() => new Map());
    this.colCountCache = colClues.map(() => new Map());
    this.minUnk = rowClues.length * colClues.length;
    // Transposition table of exhausted states (Zobrist hash, 2x64-bit lanes,
    // fixed-seed tables -> deterministic). A state's search outcome depends
    // only on the grid, so a state proven exhausted never needs re-search.
    this.failedTT = new Set();
    this.useTT = opts.tt !== false;
    {
      let s = 0x9E3779B97F4A7C15n;
      const next = () => (s = (s * 6364136223846793005n + 1442695040888963407n) & 0xFFFFFFFFFFFFFFFFn);
      this.Z1 = []; this.Z2 = [];
      for (let i = 0; i < this.R * this.C; i++) {
        this.Z1.push([0n, next(), next()]);
        this.Z2.push([0n, next(), next()]);
      }
    }
    // static probe order: cells by descending line tightness, row-major tie-break
    const tight = (clue, L) => (clue.reduce((a, b) => a + b, 0) + clue.length - 1) / L;
    const rt = rowClues.map((cl) => tight(cl, this.C));
    const ct = colClues.map((cl) => tight(cl, this.R));
    const cells = [];
    for (let r = 0; r < this.R; r++) for (let c = 0; c < this.C; c++) cells.push([rt[r] + ct[c], r * this.C + c]);
    cells.sort((a, b) => (b[0] - a[0]) || (a[1] - b[1]));
    this.probeOrder = cells.map((x) => x[1]);
  }

  newState() {
    const z = (n) => new Array(n).fill(0n);
    const zi = (n, v) => new Int32Array(n).fill(v);
    // lv*: per-line change counters; sv*: line version at last solve (-1 = never).
    // A line's solve depends only on its own masks, and exact line solving is
    // idempotent, so a line whose masks are unchanged since its last solve in
    // this state never needs re-solving.
    const unkR = new Int32Array(this.R).fill(this.C);
    const unkC = new Int32Array(this.C).fill(this.R);
    return {
      rf: z(this.R), re: z(this.R), cf: z(this.C), ce: z(this.C), unk: this.R * this.C,
      lvR: zi(this.R, 0), lvC: zi(this.C, 0), svR: zi(this.R, -1), svC: zi(this.C, -1),
      unkR, unkC, h1: 0n, h2: 0n,
    };
  }
  copyState(st) {
    return {
      rf: st.rf.slice(), re: st.re.slice(), cf: st.cf.slice(), ce: st.ce.slice(), unk: st.unk,
      lvR: st.lvR.slice(), lvC: st.lvC.slice(), svR: st.svR.slice(), svC: st.svC.slice(),
      unkR: st.unkR.slice(), unkC: st.unkC.slice(), h1: st.h1, h2: st.h2,
    };
  }
  cellAt(st, r, c) {
    if ((st.rf[r] & BIT[c]) !== 0n) return 1;
    if ((st.re[r] & BIT[c]) !== 0n) return 2;
    return 0;
  }
  setCell(st, r, c, v) {
    if (v === 1) { st.rf[r] |= BIT[c]; st.cf[c] |= BIT[r]; }
    else { st.re[r] |= BIT[c]; st.ce[c] |= BIT[r]; }
    st.unk--;
    st.lvR[r]++; st.lvC[c]++;
    st.unkR[r]--; st.unkC[c]--;
    const idx = r * this.C + c;
    st.h1 ^= this.Z1[idx][v];
    st.h2 ^= this.Z2[idx][v];
  }
  extractLine(fM, eM, L) {
    const { filled, empty } = SC;
    for (let j = 0; j < L; j++) {
      filled[j] = (fM & BIT[j]) !== 0n ? 1 : 0;
      empty[j] = (eM & BIT[j]) !== 0n ? 1 : 0;
    }
    return { filled, empty };
  }
  countPlacements(isRow, idx, fM, eM, cap) {
    const cache = isRow ? this.rowCountCache[idx] : this.colCountCache[idx];
    const key = (fM << 72n) | eM;
    const hit = cache.get(key);
    if (hit !== undefined) return hit;
    if (++this.work > this.workCap) throw new BudgetHit();
    const L = isRow ? this.C : this.R;
    const { filled, empty } = this.extractLine(fM, eM, L);
    const n = countDP(isRow ? this.rows[idx] : this.cols[idx], filled, empty, L, cap);
    if (cache.size < 500000) cache.set(key, n);
    return n;
  }
  enumLine(isRow, idx, fM, eM, cap) {
    const L = isRow ? this.C : this.R;
    const { filled, empty } = this.extractLine(fM, eM, L);
    const out = [];
    for (const m of enumOrderedGen(isRow ? this.rows[idx] : this.cols[idx], filled, empty, L)) {
      out.push(m);
      if (out.length >= cap) break;
    }
    return out;
  }
  enumLineGen(isRow, idx, fM, eM) {
    const L = isRow ? this.C : this.R;
    const { filled, empty } = this.extractLine(fM, eM, L);
    return enumOrderedGen(isRow ? this.rows[idx] : this.cols[idx], filled, empty, L);
  }

  lineSolve(isRow, idx, fM, eM) {
    const cache = isRow ? this.rowCache[idx] : this.colCache[idx];
    const key = (fM << 72n) | eM;
    const hit = cache.get(key);
    if (hit !== undefined) { this.stats.cacheHits++; return hit; }
    this.stats.lineSolves++;
    if (++this.work > this.workCap) throw new BudgetHit();
    if (this.probeActive && ++this.probeUsed > this.probeBudget) throw new ProbeAbort();
    const res = lineSolveCore(isRow ? this.rows[idx] : this.cols[idx], fM, eM, isRow ? this.C : this.R);
    if (cache.size < 500000) cache.set(key, res);
    return res;
  }

  // Propagate to fixpoint. initR/initC: arrays of line indices to seed the
  // queue (null = all lines). ver: optional {rowVer, colVer} bumped for every
  // line that gains a cell. Returns { ok, chR, chC } with changed-line lists.
  propagate(st, initR, initC, ver) {
    const { R, C } = this;
    const stack = [];
    const inQ = new Uint8Array(R + C);
    const push = (id) => { if (!inQ[id]) { inQ[id] = 1; stack.push(id); } };
    if (initR === null) { for (let r = 0; r < R; r++) push(r); for (let c = 0; c < C; c++) push(R + c); }
    else { for (const r of initR) push(r); for (const c of initC) push(R + c); }
    const chR = [], chC = [];
    const markR = new Uint8Array(R), markC = new Uint8Array(C);
    const noteR = (r) => { if (!markR[r]) { markR[r] = 1; chR.push(r); if (ver) ver.rowVer[r]++; } };
    const noteC = (c) => { if (!markC[c]) { markC[c] = 1; chC.push(c); if (ver) ver.colVer[c]++; } };
    while (stack.length) {
      const id = stack.pop(); inQ[id] = 0;
      if (id < R) {
        const r = id;
        if (st.svR[r] === st.lvR[r]) continue; // masks unchanged since last solve: forced set already applied
        const res = this.lineSolve(true, r, st.rf[r], st.re[r]);
        if (!res.ok) return { ok: false, chR, chC };
        let dF = res.fF & ~st.rf[r] & ~st.re[r];
        let dE = res.fE & ~st.rf[r] & ~st.re[r];
        while (dF !== 0n) { const b = dF & -dF; const c = BIT.indexOf(b); this.setCell(st, r, c, 1); noteR(r); noteC(c); push(R + c); dF ^= b; }
        while (dE !== 0n) { const b = dE & -dE; const c = BIT.indexOf(b); this.setCell(st, r, c, 2); noteR(r); noteC(c); push(R + c); dE ^= b; }
        st.svR[r] = st.lvR[r];
      } else {
        const c = id - R;
        if (st.svC[c] === st.lvC[c]) continue;
        const res = this.lineSolve(false, c, st.cf[c], st.ce[c]);
        if (!res.ok) return { ok: false, chR, chC };
        let dF = res.fF & ~st.cf[c] & ~st.ce[c];
        let dE = res.fE & ~st.cf[c] & ~st.ce[c];
        while (dF !== 0n) { const b = dF & -dF; const r = BIT.indexOf(b); this.setCell(st, r, c, 1); noteR(r); noteC(c); push(r); dF ^= b; }
        while (dE !== 0n) { const b = dE & -dE; const r = BIT.indexOf(b); this.setCell(st, r, c, 2); noteR(r); noteC(c); push(r); dE ^= b; }
        st.svC[c] = st.lvC[c];
      }
    }
    return { ok: true, chR, chC };
  }

  tryValue(st, r, c, v) {
    const cp = this.copyState(st);
    const before = cp.unk;
    this.setCell(cp, r, c, v);
    this.probeActive = true;
    this.probeUsed = 0;
    try {
      const p = this.propagate(cp, [r], [c], null);
      this.probeActive = false;
      if (!p.ok) return { contra: true, changed: 0 };
      return { contra: false, changed: before - cp.unk };
    } catch (e) {
      this.probeActive = false;
      if (e instanceof ProbeAbort) return { contra: false, changed: before - cp.unk, aborted: true };
      throw e;
    }
  }

  // One probing pass at a search node. focusR/focusC: boolean arrays limiting
  // which lines' cells get probed (null = all). Returns { contra, fixed }.
  probeRound(st, ctx) {
    const { R, C } = this;
    let fixed = 0, probed = 0;
    for (const idx of this.probeOrder) {
      if (probed >= this.probesPerNode) break;
      const r = (idx / C) | 0, c = idx % C;
      if (ctx.focusR && !ctx.focusR[r] && !ctx.focusC[c]) continue;
      if (this.cellAt(st, r, c) !== 0) continue;
      const stamp = st.lvR[r] * 1000003 + st.lvC[c];
      if (ctx.stamps[idx] === stamp) continue;
      ctx.stamps[idx] = stamp;
      probed++;
      this.stats.probes++;
      const t1 = this.tryValue(st, r, c, 1);
      if (t1.contra) {
        this.setCell(st, r, c, 2);
        const p = this.propagate(st, [r], [c], ctx);
        if (!p.ok) return { contra: true, fixed };
        fixed++; this.stats.fixations++;
        if (ctx.focusR) { for (const x of p.chR) ctx.focusR[x] = 1; for (const x of p.chC) ctx.focusC[x] = 1; }
        continue;
      }
      this.stats.probes++;
      const t2 = this.tryValue(st, r, c, 2);
      if (t2.contra) {
        this.setCell(st, r, c, 1);
        const p = this.propagate(st, [r], [c], ctx);
        if (!p.ok) return { contra: true, fixed };
        fixed++; this.stats.fixations++;
        if (ctx.focusR) { for (const x of p.chR) ctx.focusR[x] = 1; for (const x of p.chC) ctx.focusC[x] = 1; }
        continue;
      }
      ctx.gainF[idx] = t1.changed; ctx.gainE[idx] = t2.changed;
    }
    return { contra: false, fixed };
  }

  // Search entry with transposition table: a state (by Zobrist hash) that was
  // once exhausted is never searched again. BudgetHit throws through and is
  // never recorded; only genuine exhaustion (null) is.
  search(st, focusR, focusC) {
    if (!this.useTT || this.lds) return this.searchInner(st, focusR, focusC);
    const key = (st.h1 << 64n) | st.h2;
    if (this.failedTT.has(key)) { this.inheritCtx = null; this.stats.ttHits = (this.stats.ttHits ?? 0) + 1; return null; }
    const res = this.searchInner(st, focusR, focusC);
    if (res === null && this.failedTT.size < 4_000_000) this.failedTT.add(key);
    return res;
  }

  // Search from an already-propagated state. Returns a solved state or null.
  searchInner(st, focusR, focusC) {
    if (st.unk === 0) return st;
    if (++this.stats.nodes > this.nodeCap) throw new BudgetHit();
    const { R, C } = this;
    const inh = this.inheritCtx;
    this.inheritCtx = null;
    const ctx = {
      rowVer: new Int32Array(R), colVer: new Int32Array(C),
      stamps: inh ? inh.stamps.slice() : new Float64Array(R * C).fill(-1),
      gainF: inh ? inh.gainF.slice() : new Float64Array(R * C).fill(-1),
      gainE: inh ? inh.gainE.slice() : new Float64Array(R * C).fill(-1),
      focusR, focusC,
    };
    if (this.probeTopLines > 0) {
      // probe focus = the T rows/cols with the fewest unknowns right now
      const tR = new Uint8Array(R), tC = new Uint8Array(C);
      const rowIdx = [...Array(R).keys()].filter((r) => st.unkR[r] > 0).sort((a, b) => st.unkR[a] - st.unkR[b]);
      const colIdx = [...Array(C).keys()].filter((c) => st.unkC[c] > 0).sort((a, b) => st.unkC[a] - st.unkC[b]);
      for (let i = 0; i < Math.min(this.probeTopLines, rowIdx.length); i++) tR[rowIdx[i]] = 1;
      for (let i = 0; i < Math.min(this.probeTopLines, colIdx.length); i++) tC[colIdx[i]] = 1;
      ctx.focusR = tR; ctx.focusC = tC;
    }
    if (this.useProbe && this.depth >= this.probeMinDepth && this.depth <= this.probeDepth) {
      for (;;) {
        this.stats.probeRounds++;
        const pr = this.probeRound(st, ctx);
        if (pr.contra) return null;
        if (st.unk === 0) return st;
        if (pr.fixed === 0) break;
      }
    }
    if (st.unk < this.minUnk) this.minUnk = st.unk;
    // branch selection
    if (this.branchStrategy === 'line') {
      // branch over placements of the line with the fewest placements
      let best = null;
      for (let r = 0; r < R; r++) {
        if (st.unkR[r] === 0) continue;
        const n = this.countPlacements(true, r, st.rf[r], st.re[r], 100000);
        if (n === 0) return null;
        if (n > 1 && (!best || n < best.n)) best = { isRow: true, idx: r, n };
      }
      for (let c = 0; c < C; c++) {
        if (st.unkC[c] === 0) continue;
        const n = this.countPlacements(false, c, st.cf[c], st.ce[c], 100000);
        if (n === 0) return null;
        if (n > 1 && (!best || n < best.n)) best = { isRow: false, idx: c, n };
      }
      if (!best) return null; // unknowns remain but every line has exactly 1 placement (cannot happen post-propagate)
      const fM = best.isRow ? st.rf[best.idx] : st.cf[best.idx];
      const eM = best.isRow ? st.re[best.idx] : st.ce[best.idx];
      const gen = this.enumLineGen(best.isRow, best.idx, fM, eM);
      this.stats.branches++;
      const L = best.isRow ? C : R;
      for (const mask of gen) {
        const child = this.copyState(st);
        for (let j = 0; j < L; j++) {
          const v = (mask & BIT[j]) !== 0n ? 1 : 2;
          const r = best.isRow ? best.idx : j;
          const c = best.isRow ? j : best.idx;
          if (this.cellAt(child, r, c) === 0) this.setCell(child, r, c, v);
        }
        const p = this.propagate(child, null, null, null);
        if (!p.ok) continue;
        if (child.unk === 0) return child;
        this.depth++;
        this.inheritCtx = ctx;
        const res = this.search(child, null, null);
        this.depth--;
        if (res) return res;
      }
      return null;
    }
    if (this.branchStrategy === 'rowmajor' || this.branchStrategy === 'colmajor') {
      let br = -1, bc = -1;
      if (this.branchStrategy === 'rowmajor') {
        outer: for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) if (this.cellAt(st, r, c) === 0) { br = r; bc = c; break outer; }
      } else {
        outer: for (let c = 0; c < C; c++) for (let r = 0; r < R; r++) if (this.cellAt(st, r, c) === 0) { br = r; bc = c; break outer; }
      }
      if (br === -1) return null;
      this.stats.branches++;
      for (const v of [1, 2]) {
        const child = this.copyState(st);
        this.setCell(child, br, bc, v);
        const p = this.propagate(child, [br], [bc], null);
        if (!p.ok) continue;
        if (child.unk === 0) return child;
        const fR = new Uint8Array(R), fC = new Uint8Array(C);
        fR[br] = 1; fC[bc] = 1;
        for (const x of p.chR) fR[x] = 1;
        for (const x of p.chC) fC[x] = 1;
        this.depth++;
        this.inheritCtx = ctx;
        const res = this.search(child, fR, fC);
        this.depth--;
        if (res) return res;
      }
      return null;
    }
    if (this.branchStrategy === 'mrv') {
      // unknown cell in the line (row or column) with the fewest unknowns;
      // tie-break: row before column, lower index, first unknown in the line.
      let bestLine = -1, bestUnk = Infinity, bestIsRow = true;
      for (let r = 0; r < R; r++) if (st.unkR[r] > 0 && st.unkR[r] < bestUnk) { bestUnk = st.unkR[r]; bestLine = r; bestIsRow = true; }
      for (let c = 0; c < C; c++) if (st.unkC[c] > 0 && st.unkC[c] < bestUnk) { bestUnk = st.unkC[c]; bestLine = c; bestIsRow = false; }
      let br = -1, bc = -1;
      if (bestIsRow) { for (let c = 0; c < C; c++) if (this.cellAt(st, bestLine, c) === 0) { br = bestLine; bc = c; break; } }
      else { for (let r = 0; r < R; r++) if (this.cellAt(st, r, bestLine) === 0) { br = r; bc = bestLine; break; } }
      if (br === -1) return null;
      this.stats.branches++;
      for (const v of [1, 2]) {
        const child = this.copyState(st);
        this.setCell(child, br, bc, v);
        const p = this.propagate(child, [br], [bc], null);
        if (!p.ok) continue;
        if (child.unk === 0) return child;
        const fR = new Uint8Array(R), fC = new Uint8Array(C);
        fR[br] = 1; fC[bc] = 1;
        for (const x of p.chR) fR[x] = 1;
        for (const x of p.chC) fC[x] = 1;
        this.depth++;
        this.inheritCtx = ctx;
        const res = this.search(child, fR, fC);
        this.depth--;
        if (res) return res;
      }
      return null;
    }
    // branch: max probe-gain asymmetry cell; fallback = first unknown in probe order
    let bestIdx = -1, bestScore = -1, bestDiff = -1;
    for (const idx of this.probeOrder) {
      const r = (idx / C) | 0, c = idx % C;
      if (this.cellAt(st, r, c) !== 0) continue;
      if (bestIdx === -1) bestIdx = idx;
      const gf = ctx.gainF[idx], ge = ctx.gainE[idx];
      if (gf < 0) continue;
      const diff = Math.abs(gf - ge), tot = gf + ge;
      if (diff > bestDiff || (diff === bestDiff && tot > bestScore)) { bestDiff = diff; bestScore = tot; bestIdx = idx; }
    }
    if (bestIdx === -1) return null; // unknowns remain but no branch cell (cannot happen)
    const r = (bestIdx / C) | 0, c = bestIdx % C;
    const gf = ctx.gainF[bestIdx], ge = ctx.gainE[bestIdx];
    const order = gf >= ge ? [1, 2] : [2, 1];
    this.stats.branches++;
    for (let vi = 0; vi < order.length; vi++) {
      const v = order[vi];
      const cost = this.lds && vi > 0 ? 1 : 0;
      if (cost > this.discLeft) continue;
      const child = this.copyState(st);
      this.setCell(child, r, c, v);
      const p = this.propagate(child, [r], [c], null);
      if (!p.ok) continue;
      if (child.unk === 0) return child;
      const fR = new Uint8Array(R), fC = new Uint8Array(C);
      fR[r] = 1; fC[c] = 1;
      for (const x of p.chR) fR[x] = 1;
      for (const x of p.chC) fC[x] = 1;
      this.depth++;
      this.discLeft -= cost;
      this.inheritCtx = ctx;
      const res = this.search(child, fR, fC);
      this.discLeft += cost;
      this.depth--;
      if (res) return res;
    }
    return null;
  }

  solve() {
    const st = this.newState();
    this.rootState = st;
    this.inheritCtx = null;
    try {
      const p = this.propagate(st, null, null, null);
      if (!p.ok) return { solved: false, contradiction: true, state: st, stats: this.stats };
      if (st.unk === 0) return { solved: true, state: st, stats: this.stats };
      if (this.lds) {
        for (let k = 0; k <= 10; k++) {
          this.discLeft = k;
          this.stats.ldsK = k;
          const res = this.search(st, null, null);
          if (res) return { solved: true, state: res, stats: this.stats };
        }
        return { solved: false, contradiction: true, state: st, stats: this.stats };
      }
      const res = this.search(st, null, null);
      if (res) return { solved: true, state: res, stats: this.stats };
      return { solved: false, contradiction: true, state: st, stats: this.stats };
    } catch (e) {
      if (e instanceof BudgetHit) return { solved: false, budgetHit: true, state: st, stats: this.stats };
      throw e;
    }
  }

  stateToGrid(st) {
    const g = new Uint8Array(this.R * this.C);
    for (let r = 0; r < this.R; r++) {
      for (let c = 0; c < this.C; c++) {
        const v = this.cellAt(st, r, c);
        g[r * this.C + c] = v;
      }
    }
    return g;
  }
}

export function solvePuzzle(rowClues, colClues, opts = {}) {
  const s = new Solver(rowClues, colClues, opts);
  const r = s.solve();
  return {
    grid: s.stateToGrid(r.state), solved: r.solved,
    contradiction: !!r.contradiction, budgetHit: !!r.budgetHit,
    nodes: s.stats.nodes, stats: s.stats, work: s.work,
  };
}

// ---- placement counting (capped) + ordered enumeration, on extracted arrays ----
// Counting DP: number of placements of clue in the line consistent with
// filled/empty, capped at cap+1. (Semantics cross-verified against v0's
// countPlacements/enumPlacements pair in the pre-build harness.)
function countDP(clue, filled, empty, L, cap) {
  const nb = clue.length, W = L + 1, CAP = cap + 1;
  const pf = SC.pf, pe = SC.pe, cnt = SC.cnt;
  pf[0] = 0; pe[0] = 0;
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  cnt[0] = 1;
  for (let i = 1; i <= L; i++) cnt[i] = pf[i] === 0 ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const len = clue[b - 1], base = b * W, prev = (b - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && !filled[i - 1]) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && pe[s + len] - pe[s] === 0) {
        if (b - 1 === 0) { if (cnt[s]) v += cnt[s]; }
        else if (s > 0 && !filled[s - 1]) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > CAP ? CAP : v;
    }
  }
  return cnt[nb * W + L];
}

// Enumerate placements (BigInt masks) as a GENERATOR, block starts tried in
// order of distance to each block's central start (Bernoulli plants sit
// mid-range). Uses PRIVATE scratch: a suspended generator must survive child
// searches overwriting the shared SC arrays.
function* enumOrderedGen(clue, filledIn, emptyIn, L) {
  const nb = clue.length;
  const filled = filledIn.slice(), empty = emptyIn.slice();
  const pf = new Int32Array(L + 1), pe = new Int32Array(L + 1);
  pf[0] = 0; pe[0] = 0;
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  const minNeed = new Int32Array(nb + 1);
  minNeed[nb] = 0;
  for (let b = nb - 1; b >= 0; b--) minNeed[b] = minNeed[b + 1] + clue[b] + (b + 1 < nb ? 1 : 0);
  const totalMin = minNeed[0];
  const slack = L - totalMin;
  const center = new Float64Array(nb);
  {
    let acc = 0;
    for (let b = 0; b < nb; b++) {
      center[b] = slack * (acc / Math.max(1, totalMin)) + acc;
      acc += clue[b] + 1;
    }
  }
  function* rec(b, pos, mask) {
    if (b > 0 && pos - 1 < L && filled[pos - 1]) return; // separator after previous block (pos-1 == L: block ended at line end, no separator)
    if (b === nb) {
      if (pos > L || pf[L] - pf[pos] === 0) yield mask;
      return;
    }
    const len = clue[b];
    const sMax = L - minNeed[b];
    const cands = [];
    for (let s = pos; s <= sMax; s++) {
      if (pf[s] - pf[pos] !== 0) break; // filled cell in the gap: no later start works
      if (pe[s + len] - pe[s] !== 0) continue; // span over known-empty
      cands.push(s);
    }
    cands.sort((x, y) => Math.abs(x - center[b]) - Math.abs(y - center[b]));
    for (const s of cands) {
      let m = mask;
      for (let j = s; j < s + len; j++) m |= BIT[j];
      yield* rec(b + 1, s + len + 1, m);
    }
  }
  yield* rec(0, 0, 0n);
}

// Independent clue re-check (same contract as the harness verifier).
export function verifyGrid(grid, R, C, rowClues, colClues) {
  const runs = (arr) => {
    const out = []; let n = 0;
    for (const v of arr) { if (v === 1) n++; else if (n) { out.push(n); n = 0; } }
    if (n) out.push(n);
    return out;
  };
  const eq = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let r = 0; r < R; r++) {
    const row = []; for (let c = 0; c < C; c++) row.push(grid[r * C + c]);
    if (!eq(runs(row), rowClues[r])) return false;
  }
  for (let c = 0; c < C; c++) {
    const col = []; for (let r = 0; r < R; r++) col.push(grid[r * C + c]);
    if (!eq(runs(col), colClues[c])) return false;
  }
  return true;
}

// ---- entry adapter (kit I/O + per-instance work budgets) ----
// Reads /input/<id>/puzzle.txt (MAKEFUN_INPUT_DIR override), writes
// /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR override).
// Deterministic: instances solved in size-ascending order; budgets are in
// uncached line solves (work, never clock); an instance that exhausts its
// budget still writes a valid-format grid (partial state, unknowns as '.').
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function parsePuzzle(text) {
  const lines = text.trim().split(String.fromCharCode(10));
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}
function workCapFor(W, H) {
  const cells = W * H;
  if (cells <= 1000) return 60000;
  if (cells <= 2500) return 120000;
  return 130000;
}
const ids = readdirSync(IN_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => (a.W * a.H) - (b.W * b.H));
for (const p of puzzles) {
  const r = solvePuzzle(p.rows, p.cols, { workCap: workCapFor(p.W, p.H) });
  const grid = r.grid; // solved grid, or partial state on budget exhaustion
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), lines.join(String.fromCharCode(10)) + String.fromCharCode(10));
}
