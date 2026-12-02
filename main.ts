// Nonogram solver v3 — portfolio entry (Luca lane, make.fun
// nonogram-solver-01-run-20261202). Components, all written in-lane:
//   (1) exact line-DP + probing engine (v2),
//   (2) belief propagation over exact weighted line-counting factors,
//   (3) BP-guided decimation with exact-check stalls and a repair loop.
// Deterministic: fixed orders and iteration counts, work budgets only,
// no clock, no RNG anywhere in the decision path.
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

class Solver {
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

function solvePuzzle(rowClues, colClues, opts = {}) {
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
function verifyGrid(grid, R, C, rowClues, colClues) {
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

// Belief propagation over exact line factors (Luca lane, v3, written fresh).
// Each line (row/column) is a factor; the counting DP of decimate.mjs is
// extended with per-cell prior odds: a placement's weight is the product of
// the prior odds of its filled cells (the all-empty weight factor is common
// to every placement and cancels). Messages iterate row pass / column pass
// with geometric damping. Fixed cells enter as hard constraints in the DP.
// Deterministic: fixed iteration counts and orders, no clock, no RNG.

// Weighted per-line marginals. prior = Float64Array(L) of P(filled) for
// unknown cells (clamped by caller); filled/empty = hard constraints.
// Returns Float64Array(L) of posterior P(filled), or null on contradiction.
const SC_PF = new Int32Array(80), SC_PE = new Int32Array(80);
const SC_LO = new Float64Array(80);
const SC_CF = new Float64Array(3100), SC_CB = new Float64Array(3100);
const SC_FILL = new Float64Array(80), SC_WS = new Float64Array(80);
function linePosteriors(clue, filled, empty, prior, L) {
  const nb = clue.length;
  const W = L + 1;
  const pf = SC_PF, pe = SC_PE;
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  // prefix log-odds
  const LO = SC_LO;
  for (let j = 0; j < L; j++) {
    const q = prior[j];
    LO[j + 1] = LO[j] + Math.log(q / (1 - q));
  }
  const spanW = (s, len) => Math.exp(LO[s + len] - LO[s]);
  const cntF = SC_CF, cntB = SC_CB;
  for (let i = 0; i <= L; i++) cntF[i] = pf[i] === 0 ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const len = clue[b - 1], base = b * W, prev = (b - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && !filled[i - 1]) v += cntF[base + i - 1];
      const s = i - len;
      if (s >= 0 && pe[s + len] - pe[s] === 0) {
        const w = spanW(s, len);
        if (b === 1) v += cntF[s] * w;
        else if (s > 0 && !filled[s - 1]) v += cntF[prev + s - 1] * w;
      }
      cntF[base + i] = v;
    }
  }
  const total = cntF[nb * W + L];
  if (!(total > 0) || !Number.isFinite(total)) return null;
  const last = nb * W;
  for (let i = 0; i <= L; i++) cntB[last + i] = (pf[L] - pf[i]) === 0 ? 1 : 0;
  for (let b = nb - 1; b >= 0; b--) {
    const len = clue[b], base = b * W, next = (b + 1) * W;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && !filled[i]) v += cntB[base + i + 1];
      if (i + len <= L && pe[i + len] - pe[i] === 0) {
        const w = spanW(i, len);
        if (b === nb - 1) v += cntB[next + i + len] * w;
        else if (i + len < L && !filled[i + len]) v += cntB[next + i + len + 1] * w;
      }
      cntB[base + i] = v;
    }
  }
  const fill = SC_FILL.fill(0, 0, L);
  const ws = SC_WS;
  for (let b = 0; b < nb; b++) {
    const len = clue[b], sMax = L - len;
    ws.fill(0);
    for (let s = 0; s <= sMax; s++) {
      if (pe[s + len] - pe[s] !== 0) continue;
      let left;
      if (b === 0) left = cntF[s];
      else left = s > 0 && !filled[s - 1] ? cntF[b * W + s - 1] : 0;
      if (left === 0) continue;
      let right;
      if (b === nb - 1) right = cntB[(b + 1) * W + s + len];
      else right = s + len < L && !filled[s + len] ? cntB[(b + 1) * W + s + len + 1] : 0;
      ws[s] = left * right * spanW(s, len);
    }
    let acc = 0;
    for (let s = 0; s <= sMax; s++) { const w = ws[s]; ws[s] = acc; acc += w; }
    ws[sMax + 1] = acc;
    for (let j = 0; j < L; j++) {
      const lo = Math.max(0, j - len + 1), hi = Math.min(j, sMax);
      if (hi >= lo) fill[j] += ws[hi + 1] - ws[lo];
    }
  }
  for (let j = 0; j < L; j++) fill[j] /= total;
  return fill;
}

const clampP = (p) => Math.min(0.999, Math.max(0.001, p));
const odds = (p) => p / (1 - p);
const fromOdds = (o) => o / (1 + o);

// Run BP on a solver state (already propagated). Returns Float64Array(R*C)
// of beliefs for unknown cells (fixed cells get 0/1), or null if a line
// contradicts. iters/damping are fixed -> deterministic.
function runBP(solver, st, rowClues, colClues, opts = {}) {
  const r = runBP2(solver, st, rowClues, colClues, opts);
  return r ? r.belief : null;
}
function runBP2(solver, st, rowClues, colClues, opts = {}) {
  const iters = opts.iters ?? 30;
  const lambda = opts.damping ?? 0.5;
  const { R, C } = solver;
  // hard constraints from state
  const rf = [], re = [], cf = [], ce = [], fixed = new Int8Array(R * C);
  for (let r = 0; r < R; r++) { rf.push(new Uint8Array(C)); re.push(new Uint8Array(C)); }
  for (let c = 0; c < C; c++) { cf.push(new Uint8Array(R)); ce.push(new Uint8Array(R)); }
  for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
    const v = solver.cellAt(st, r, c);
    fixed[r * C + c] = v;
    if (v === 1) { rf[r][c] = 1; cf[c][r] = 1; }
    else if (v === 2) { re[r][c] = 1; ce[c][r] = 1; }
  }
  // messages: mR (row factor -> cell), mC (column factor -> cell), as probs
  const mR = opts.mR ?? new Float64Array(R * C).fill(0.5);
  const mC = opts.mC ?? new Float64Array(R * C).fill(0.5);
  const prior = new Float64Array(Math.max(R, C));
  let belief = new Float64Array(R * C);
  for (let it = 0; it < iters; it++) {
    // row pass: prior for cell = mC; posterior -> new mR (divide out prior)
    for (let r = 0; r < R; r++) {
      for (let c = 0; c < C; c++) prior[c] = fixed[r * C + c] === 1 ? 0.999 : fixed[r * C + c] === 2 ? 0.001 : clampP(mC[r * C + c]);
      const post = linePosteriors(rowClues[r], rf[r], re[r], prior, C);
      if (!post) return null;
      for (let c = 0; c < C; c++) {
        if (fixed[r * C + c] !== 0) continue;
        const o = odds(clampP(post[c])) / odds(clampP(mC[r * C + c]));
        const mixed = Math.pow(o, lambda) * Math.pow(odds(mR[r * C + c]), 1 - lambda);
        mR[r * C + c] = fromOdds(mixed);
      }
    }
    // column pass: prior = mR
    for (let c = 0; c < C; c++) {
      for (let r = 0; r < R; r++) prior[r] = fixed[r * C + c] === 1 ? 0.999 : fixed[r * C + c] === 2 ? 0.001 : clampP(mR[r * C + c]);
      const post = linePosteriors(colClues[c], cf[c], ce[c], prior, R);
      if (!post) return null;
      for (let r = 0; r < R; r++) {
        if (fixed[r * C + c] !== 0) continue;
        const o = odds(clampP(post[r])) / odds(clampP(mR[r * C + c]));
        const mixed = Math.pow(o, lambda) * Math.pow(odds(mC[r * C + c]), 1 - lambda);
        mC[r * C + c] = fromOdds(mixed);
      }
    }
  }
  for (let i = 0; i < R * C; i++) {
    if (fixed[i] === 1) belief[i] = 1;
    else if (fixed[i] === 2) belief[i] = 0;
    else belief[i] = fromOdds(odds(mR[i]) * odds(mC[i]));
  }
  return { belief, mR, mC };
}

// BP solver v2 (Luca lane, v3): BP-guided decimation with a commit log,
// an exact probing check at every stall, and a repair loop that flips the
// least-certain commit when the residual proves unsatisfiable.
// Usage: node bp-solve2.mjs <id>

function solveBP2(rowClues, colClues, opts = {}) {
  const { R, C } = { R: rowClues.length, C: colClues.length };
  const iters0 = opts.iters0 ?? 25, itersN = opts.itersN ?? 8, damping = opts.damping ?? 0.6;
  const thresholds = opts.thresholds ?? [0.999, 0.995, 0.99];
  const maxRepairs = opts.maxRepairs ?? 16;
  const branchBudget = opts.branchNodes ?? 40;
  const stats = { rounds: 0, commits: 0, bpRuns: 0, repairs: 0, branches: 0, exactChecks: 0, exactSolved: 0, totalMs: 0 };

  function newSolver(probe) {
    return new Solver(rowClues, colClues, {
      workCap: opts.workCap ?? 500_000_000, nodeCap: 1_000_000_000,
      probe, tt: false, probeBudget: 200, probesPerNode: 400,
    });
  }

  // Exact probing check on a (copied) state. Returns {kind: solved|unsat|unknown, state?}
  function exactCheck(solver, st, workCap) {
    stats.exactChecks++;
    const ex = newSolver(true);
    ex.workCap = workCap; ex.nodeCap = 200_000;
    const cp = ex.copyState ? st : st;
    // build a fresh state in ex with the same fixed cells
    const s2 = ex.newState();
    for (let r = 0; r < R; r++) for (let c = 0; c < C; c++) {
      const v = solver.cellAt(st, r, c);
      if (v !== 0) ex.setCell(s2, r, c, v);
    }
    void cp;
    try {
      const p = ex.propagate(s2, null, null, null);
      if (!p.ok) return { kind: 'unsat' };
      if (s2.unk === 0) { stats.exactSolved++; return { kind: 'solved', grid: ex.stateToGrid(s2) }; }
      const out = ex.search(s2, null, null);
      if (out) { stats.exactSolved++; return { kind: 'solved', grid: ex.stateToGrid(out) }; }
      return { kind: 'unsat' };
    } catch (e) {
      if (e && e.constructor && e.constructor.name === 'BudgetHit') return { kind: 'unknown' };
      throw e;
    }
  }

  // Decimate from a propagated state. commitLog: array of {i, v, p} appended.
  // Returns {kind: solved, grid} | {kind: stall, state} | {kind: contra}
  function decimate(solver, st, commitLog) {
    let mR = null, mC = null, first = true;
    for (;;) {
      if (st.unk === 0) return { kind: 'solved', grid: solver.stateToGrid(st) };
      const bp = runBP2(solver, st, rowClues, colClues, { iters: first ? iters0 : itersN, damping, mR: mR ?? undefined, mC: mC ?? undefined });
      stats.bpRuns++;
      if (!bp) return { kind: 'contra' };
      mR = bp.mR; mC = bp.mC;
      first = false;
      const belief = bp.belief;
      let committed = 0;
      for (const th of thresholds) {
        const batch = [];
        for (let i = 0; i < R * C; i++) {
          const r = (i / C) | 0, c = i % C;
          if (solver.cellAt(st, r, c) !== 0) continue;
          if (belief[i] >= th) batch.push([i, r, c, 1, belief[i]]);
          else if (belief[i] <= 1 - th) batch.push([i, r, c, 2, 1 - belief[i]]);
        }
        if (batch.length) {
          for (const [i, r, c, v, p] of batch) { solver.setCell(st, r, c, v); commitLog.push({ i, v, p }); committed++; }
          break;
        }
      }
      stats.commits += committed;
      stats.rounds++;
      if (!committed) return { kind: 'stall', state: st, belief };
      const p = solver.propagate(st, null, null, null);
      if (!p.ok) return { kind: 'contra' };
      if (st.unk === 0) return { kind: 'solved', grid: solver.stateToGrid(st) };
    }
  }

  // BP-DFS fallback for residuals the exact check cannot decide.
  function dfsBranch(solver, st, budget) {
    const res = decimate(solver, st, []);
    if (res.kind === 'solved') return res.grid;
    if (res.kind === 'contra') return null;
    if (budget.n <= 0) return null;
    // branch on most certain unknown cell of the stall state
    const belief = res.belief;
    let bestI = -1, bestCert = -1;
    for (let i = 0; i < R * C; i++) {
      const r = (i / C) | 0, c = i % C;
      if (solver.cellAt(res.state, r, c) !== 0) continue;
      const cert = Math.abs(belief[i] - 0.5);
      if (cert > bestCert) { bestCert = cert; bestI = i; }
    }
    if (bestI === -1) return null;
    budget.n--; stats.branches++;
    const r = (bestI / C) | 0, c = bestI % C;
    const first = belief[bestI] >= 0.5 ? 1 : 2;
    for (const v of [first, 3 - first]) {
      const child = solver.copyState(res.state);
      solver.setCell(child, r, c, v);
      const p = solver.propagate(child, null, null, null);
      if (!p.ok) continue;
      if (child.unk === 0) return solver.stateToGrid(child);
      const out = dfsBranch(solver, child, budget);
      if (out) return out;
    }
    return null;
  }

  const hardFix = new Map(); // cellIndex -> value, applied at root
  for (let attempt = 0; attempt <= maxRepairs; attempt++) {
    const solver = newSolver(false);
    const st = solver.newState();
    for (const [i, v] of hardFix) solver.setCell(st, (i / C) | 0, i % C, v);
    const p0 = solver.propagate(st, null, null, null);
    if (!p0.ok) {
      // a hard fix itself contradicts: should not happen (fixes come from BP
      // commits on a consistent board); treat as fatal for this attempt set
      return { solved: false, fatal: 'hardfix-contradiction', stats };
    }
    if (st.unk === 0) return { solved: true, grid: solver.stateToGrid(st), stats };
    const commitLog = [];
    const res = decimate(solver, st, commitLog);
    if (res.kind === 'solved') return { solved: true, grid: res.grid, stats };
    if (res.kind === 'contra') {
      // contradiction inside decimation: some commit in the log is wrong.
      // fall through to repair using the log.
      res.kind = 'stall'; res.state = st; res.belief = null;
    }
    if (res.kind === 'stall') {
      const chk = exactCheck(solver, res.state, 6_000_000);
      if (chk.kind === 'solved') return { solved: true, grid: chk.grid, stats };
      if (chk.kind === 'unknown') {
        const budget = { n: branchBudget };
        const grid = dfsBranch(solver, res.state, budget);
        if (grid) return { solved: true, grid, stats };
        // branching exhausted without proof: treat as unsat for repair
      }
      // UNSAT (proven or presumed): flip the least-certain commit not yet flipped
      let cand = null;
      for (const cm of commitLog) {
        if (hardFix.has(cm.i)) continue;
        if (!cand || cm.p < cand.p) cand = cm;
      }
      if (!cand) return { solved: false, reason: 'unsat-no-repair-candidate', stats };
      hardFix.set(cand.i, 3 - cand.v);
      stats.repairs++;
    }
  }
  return { solved: false, reason: 'repairs-exhausted', stats };
}


// Portfolio driver (Luca lane, v3): per-instance deterministic strategy.
//   cells <= 2500: v2 probing engine first (proven on the medium tier),
//                  BP2 as fallback.
//   cells  > 2500: BP2 (damping 0.6), then BP2 retries at damping 0.5 / 0.7,
//                  then the v2 engine with a capped budget.
// Returns { grid, solved } — grid is always a full 1/2 grid (partial state
// with the fewest unknowns seen, unknowns as 2, when unsolved).

function solveInstance(rowClues, colClues) {
  const R = rowClues.length, C = colClues.length, cells = R * C;
  const attempts = [];
  if (cells <= 2500) {
    attempts.push(() => {
      const r = solvePuzzle(rowClues, colClues, { workCap: 400_000 });
      return r.solved ? r.grid : null;
    });
    attempts.push(() => {
      const r = solveBP2(rowClues, colClues, {});
      return r.solved ? r.grid : null;
    });
  } else {
    for (const damping of [0.6, 0.5, 0.7]) {
      attempts.push(() => {
        const r = solveBP2(rowClues, colClues, { damping });
        return r.solved ? r.grid : null;
      });
    }
    attempts.push(() => {
      const r = solvePuzzle(rowClues, colClues, { workCap: 130_000 });
      return r.solved ? r.grid : null;
    });
  }
  for (const fn of attempts) {
    const g = fn();
    if (g && verifyGrid(g, R, C, rowClues, colClues)) return { grid: g, solved: true };
  }
  // fallback partial: plain propagation state (valid format, unknowns -> 2)
  const s = new Solver(rowClues, colClues, { probe: false, tt: false, workCap: 10_000_000, nodeCap: 1 });
  const st = s.newState();
  try { s.propagate(st, null, null, null); } catch { /* budget: keep state */ }
  const grid = s.stateToGrid(st);
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) grid[i] = 2;
  return { grid, solved: false };
}


// ---- entry adapter (kit I/O) ----
// Reads /input/<id>/puzzle.txt (MAKEFUN_INPUT_DIR override), writes
// /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR override). Deterministic:
// instances solved in size-ascending order; every budget is a work count,
// never the clock; an unsolved instance still writes a valid-format grid.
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
const ids = readdirSync(IN_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => (a.W * a.H) - (b.W * b.H));
for (const p of puzzles) {
  const r = solveInstance(p.rows, p.cols);
  const grid = r.grid;
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), lines.join(String.fromCharCode(10)) + String.fromCharCode(10));
}
