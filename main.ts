// Nonogram solver core v0 — protocol-independent.
// solve(rowClues, colClues, opts) -> { grid, solved, nodes, guesses, contradiction, budgetHit }
//   rowClues/colClues: arrays of clue arrays (block lengths, [] = empty line).
//   grid: Uint8Array R*C, 1=filled, 2=empty, 0=unknown (0 only when !solved).
//   Deterministic: fixed orders everywhere, work-based node cap, no clock, no RNG.
// Plain JS (ESM). The entry main.ts will be this same code: plain JS is valid TS
// under Node 22 type-stripping, so the port is a copy, not a rewrite.

export { createLineTools };

function createLineTools() {
  const cache = new Map(); // line state -> lineSolve result
  const countCache = new Map(); // (clue|line|cap) -> placement count (capped)
  // Growable scratch buffers (single-threaded, no reentrancy: lineSolve/count
  // never call themselves). Only `forced` is freshly allocated (it is cached).
  // Every scratch array below is FULLY rewritten on each call before any read.
  let bu8 = null, bu32 = null, bf64 = null;
  function getU8(n) { if (!bu8 || bu8.length < n) bu8 = new Uint8Array(Math.max(n, 4096)); return bu8; }
  function getU32(n) { if (!bu32 || bu32.length < n) bu32 = new Uint32Array(Math.max(n, 4096)); return bu32; }
  function getF64(n) { if (!bf64 || bf64.length < n) bf64 = new Float64Array(Math.max(n, 4096)); return bf64; }
// ---- line solver: forward/backward DP over (blocks placed, position) ----
// fwd[b][i]: first b blocks placed within [0,i), cell i-1 empty (between-blocks).
// bwd[b][i]: blocks b.. placed within [i,L), between-blocks state at i.
// Returns { ok, forced: Uint8Array(L) with 0/1/2, } or { ok:false }.
function lineSolve(clue, line) {
  const L = line.length, nb = clue.length;
  const key = clue.join(',') + '|' + line.join('');
  const hit = cache.get(key);
  if (hit) return hit;
  const res = lineSolveUncached(clue, line);
  if (cache.size < 200000) cache.set(key, res);
  return res;
}

function lineSolveUncached(clue, line) {
  const L = line.length, nb = clue.length;
  const W = L + 1, SZ = (nb + 1) * W;
  const u8 = getU8(2 * L + 2 * SZ);
  const filled = u8.subarray(0, L), empty = u8.subarray(L, 2 * L);
  const fwd = u8.subarray(2 * L, 2 * L + SZ), bwd = u8.subarray(2 * L + SZ, 2 * L + 2 * SZ);
  const u32 = getU32(2 * W);
  const pf = u32.subarray(0, W), pe = u32.subarray(W, 2 * W);
  for (let j = 0; j < L; j++) { filled[j] = line[j] === 1 ? 1 : 0; empty[j] = line[j] === 2 ? 1 : 0; }
  pf[0] = 0; pe[0] = 0;
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  const blockFits = (b, s) => { const e = s + clue[b]; return e <= L && (pe[e] - pe[s]) === 0; };
  fwd[0] = 1;
  for (let i = 1; i <= L; i++) fwd[i] = pf[i] === 0 ? 1 : 0;
  for (let b = 1; b <= nb; b++) {
    const len = clue[b - 1], base = b * W, prev = (b - 1) * W;
    for (let i = 0; i <= L; i++) {
      let v = 0;
      if (i > 0 && !filled[i - 1] && fwd[base + i - 1]) v = 1;
      else {
        const s = i - len;
        if (s >= 0 && blockFits(b - 1, s)) {
          if (b - 1 === 0) { if (fwd[s]) v = 1; }
          else if (s > 0 && !filled[s - 1] && fwd[prev + s - 1]) v = 1;
        }
      }
      fwd[base + i] = v;
    }
  }
  if (!fwd[nb * W + L]) return { ok: false };
  const last = nb * W;
  for (let i = 0; i <= L; i++) bwd[last + i] = (pf[L] - pf[i]) === 0 ? 1 : 0;
  for (let b = nb - 1; b >= 0; b--) {
    const len = clue[b], base = b * W, next = (b + 1) * W;
    for (let i = L; i >= 0; i--) {
      let v = 0;
      if (i < L && !filled[i] && bwd[base + i + 1]) v = 1;
      else if (blockFits(b, i)) {
        if (b === nb - 1) { if (bwd[next + i + len]) v = 1; }
        else if (i + len < L && !filled[i + len] && bwd[next + i + len + 1]) v = 1;
      }
      bwd[base + i] = v;
    }
  }
  // forced cells
  const forced = new Uint8Array(L);
  // canBeEmpty(j): !filled[j] && exists b: fwd[b][j] && bwd[b][j+1]
  // canBeFilled(j): exists valid block start s covering j
  const coverable = new Uint8Array(L); // cell j covered by some valid block placement
  for (let b = 0; b < nb; b++) {
    const len = clue[b], base = b * W, next = (b + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (!blockFits(b, s)) continue;
      // "before" condition: first b blocks must end before s with cell s-1 empty
      // (the separator). fwd[b][s] alone is NOT enough: it is also true when the
      // previous block ends exactly at s (cell s-1 filled) — no separator then.
      if (b === 0) { if (!fwd[s]) continue; }
      else if (s === 0 || filled[s - 1] || !fwd[base + s - 1]) continue;
      let after = false;
      if (b === nb - 1) after = !!bwd[next + s + len];
      else if (s + len < L && !filled[s + len]) after = !!bwd[next + s + len + 1];
      if (!after) continue;
      for (let j = s; j < s + len; j++) coverable[j] = 1;
    }
  }
  for (let j = 0; j < L; j++) {
    const canEmpty = !filled[j] && (() => {
      for (let b = 0; b <= nb; b++) if (fwd[b * W + j] && bwd[b * W + j + 1]) return true;
      return false;
    })();
    const canFill = !!coverable[j];
    if (!canEmpty && !canFill) return { ok: false };
    if (!canEmpty) forced[j] = 1;
    else if (!canFill) forced[j] = 2;
  }
  return { ok: true, forced };
}

// ---- placement COUNT (capped) via counting DP — cheap ranking for branch choice ----
// cnt[b][i]: ways to place first b blocks within [0,i), trailing cells empty.
// The two transitions are disjoint (cell i-1 empty vs filled as block end).
// Returns total placements capped at cap+1 (cap+1 means "more than cap").
function countPlacements(clue, line, cap) {
  // The branch scan calls this on every unsolved line at every node; most lines
  // are unchanged between parent and child, so memoize on the line state.
  const key = clue.join(',') + '|' + line.join('') + '#' + cap;
  const hit = countCache.get(key);
  if (hit !== undefined) return hit;
  const n = countPlacementsUncached(clue, line, cap);
  if (countCache.size < 200000) countCache.set(key, n);
  return n;
}
function countPlacementsUncached(clue, line, cap) {
  const L = line.length, nb = clue.length;
  const filled = new Uint8Array(L), empty = new Uint8Array(L);
  for (let j = 0; j < L; j++) { filled[j] = line[j] === 1 ? 1 : 0; empty[j] = line[j] === 2 ? 1 : 0; }
  const pf = new Uint32Array(L + 1), pe = new Uint32Array(L + 1);
  for (let j = 0; j < L; j++) { pf[j + 1] = pf[j] + filled[j]; pe[j + 1] = pe[j] + empty[j]; }
  const CAP = cap + 1;
  const W = L + 1;
  const cnt = getF64((nb + 1) * W);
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

// ---- placement enumeration (search branching), capped ----
// Returns { count, list } where count is capped at cap+1; list is null when count > cap.
function enumPlacements(clue, line, cap) {
  const L = line.length, nb = clue.length;
  const list = [];
  let count = 0;
  const filledKnown = new Uint8Array(L), emptyKnown = new Uint8Array(L);
  for (let j = 0; j < L; j++) { filledKnown[j] = line[j] === 1 ? 1 : 0; emptyKnown[j] = line[j] === 2 ? 1 : 0; }
  const pe = new Uint32Array(L + 1), pf = new Uint32Array(L + 1);
  for (let j = 0; j < L; j++) { pe[j + 1] = pe[j] + emptyKnown[j]; pf[j + 1] = pf[j] + filledKnown[j]; }
  // minimum cells needed for blocks b..nb-1 (lengths + separators)
  const minNeed = new Uint32Array(nb + 1);
  for (let b = nb - 1; b >= 0; b--) minNeed[b] = minNeed[b + 1] + clue[b] + (b + 1 < nb ? 1 : 0);
  function rec(b, pos, mask) {
    if (count > cap) return;
    if (b > 0 && filledKnown[pos - 1]) return; // separator cell after the previous block must be empty
    if (b === nb) {
      // pos can be L+1 when the last block ends exactly at L: no trailing cells then.
      if (pos > L || pf[L] - pf[pos] === 0) { count++; if (list.length <= cap) list.push(mask); }
      return;
    }
    const len = clue[b];
    for (let s = pos; s + len <= L - (minNeed[b + 1] + (b + 1 < nb ? 1 : 0) - (minNeed[b + 1] ? 0 : 0)); s++) {
      // cells [pos, s) must be empty (no known-filled)
      if (pf[s] - pf[pos] !== 0) break;
      if (pe[s + len] - pe[s] !== 0) continue; // block over known-empty
      let m = mask;
      for (let j = s; j < s + len; j++) m |= (1n << BigInt(j));
      rec(b + 1, s + len + 1, m);
      if (count > cap) return;
    }
  }
  rec(0, 0, 0n);
  return { count, list: count <= cap ? list : null };
}
  return { lineSolve, enumPlacements, countPlacements };
}

export function solve(rowClues, colClues, opts = {}) {
  const R = rowClues.length, C = colClues.length;
  const nodeCap = opts.nodeCap ?? 50000;
  const grid = new Uint8Array(R * C);
  const { lineSolve, enumPlacements, countPlacements } = createLineTools();
  let nodes = 0, guesses = 0, budgetHit = false;


  // ---- propagation to fixpoint ----
  function lineState(g, isRow, idx) {
    const line = new Uint8Array(isRow ? C : R);
    if (isRow) for (let j = 0; j < C; j++) line[j] = g[idx * C + j];
    else for (let i = 0; i < R; i++) line[i] = g[i * C + idx];
    return line;
  }
  function applyLine(g, isRow, idx, forced) {
    // returns array of changed positions (col indices for a row, row indices for a col), or null on conflict
    const changed = [];
    if (isRow) {
      for (let j = 0; j < C; j++) {
        const v = forced[j];
        if (v && g[idx * C + j] === 0) { g[idx * C + j] = v; changed.push(j); }
        else if (v && g[idx * C + j] !== v) return null;
      }
    } else {
      for (let i = 0; i < R; i++) {
        const v = forced[i];
        if (v && g[i * C + idx] === 0) { g[i * C + idx] = v; changed.push(i); }
        else if (v && g[i * C + idx] !== v) return null;
      }
    }
    return changed;
  }
  function propagate(g, initR, initC) {
    // initR/initC: Uint8Array masks of lines to (re)solve first; default: all.
    // Callers pass the lines touching the cells changed by a branch, so a child
    // node only re-solves what the parent's fixpoint did not already settle.
    const dirtyR = initR ? initR.slice() : new Uint8Array(R).fill(1);
    const dirtyC = initC ? initC.slice() : new Uint8Array(C).fill(1);
    let anyChange = false;
    for (;;) {
      let progress = false;
      for (let r = 0; r < R; r++) {
        if (!dirtyR[r]) continue;
        dirtyR[r] = 0;
        const ls = lineSolve(rowClues[r], lineState(g, true, r));
        if (!ls.ok) return { ok: false };
        const ch = applyLine(g, true, r, ls.forced);
        if (ch === null) return { ok: false };
        if (ch.length) { progress = true; anyChange = true; for (const c of ch) dirtyC[c] = 1; }
      }
      for (let c = 0; c < C; c++) {
        if (!dirtyC[c]) continue;
        dirtyC[c] = 0;
        const ls = lineSolve(colClues[c], lineState(g, false, c));
        if (!ls.ok) return { ok: false };
        const ch = applyLine(g, false, c, ls.forced);
        if (ch === null) return { ok: false };
        if (ch.length) { progress = true; anyChange = true; for (const r of ch) dirtyR[r] = 1; }
      }
      if (!progress) break;
    }
    return { ok: true, changed: anyChange };
  }
  function isSolved(g) {
    for (let i = 0; i < R * C; i++) if (g[i] === 0) return false;
    return true;
  }

  // ---- search: DFS, branch on the line with fewest placements ----
  function dfs(g, dirtyR, dirtyC) {
    const p = propagate(g, dirtyR, dirtyC);
    if (!p.ok) return null;
    if (isSolved(g)) return g;
    nodes++;
    if (nodes > nodeCap) { budgetHit = true; return null; }
    // pick branch line: fewest placements > 1. Rank with the cheap counting DP
    // (O(L*nb) per line); enumerate placements only for the chosen line.
    let best = null; // {isRow, idx, count}
    for (let r = 0; r < R; r++) {
      const line = lineState(g, true, r);
      if (line.includes(0)) {
        const n = countPlacements(rowClues[r], line, 200);
        if (n === 0) return null;
        // n === 34 is the cap value (">33"): NOT a branchable line — the cell
        // fallback below handles the all->33 case. Picking it would make
        // enumPlacements return list=null and falsely report contradiction.
        if (n > 1 && n <= 200 && (!best || n < best.count)) best = { isRow: true, idx: r, count: n };
      }
    }
    for (let c = 0; c < C; c++) {
      const line = lineState(g, false, c);
      if (line.includes(0)) {
        const n = countPlacements(colClues[c], line, 200);
        if (n === 0) return null;
        if (n > 1 && n <= 200 && (!best || n < best.count)) best = { isRow: false, idx: c, count: n };
      }
    }
    if (best) {
      const line = lineState(g, best.isRow, best.idx);
      const e = enumPlacements(best.isRow ? rowClues[best.idx] : colClues[best.idx], line, 200);
      if (e.count === 0) return null; // genuine dead end: line has no placement
      if (!e.list) throw new Error('enumPlacements list null for count ' + e.count + ' (scan should have excluded capped lines)');
      guesses++;
      const L = best.isRow ? C : R;
      const filledCount = (best.isRow ? rowClues[best.idx] : colClues[best.idx]).reduce((a, b) => a + b, 0);
      const expected = filledCount * (L - 1) / 2;
      const posSum = (m) => { let t = 0; for (let j = 0; j < L; j++) if ((m >> BigInt(j)) & 1n) t += j; return t; };
      const scored = e.list.map((m) => [Math.abs(posSum(m) - expected), m]);
      scored.sort((a, b) => a[0] - b[0]);
      const sorted = scored.map((p) => p[1]);
      for (const mask of sorted) {
        const g2 = g.slice();
        const cR = new Uint8Array(R), cC = new Uint8Array(C);
        for (let j = 0; j < L; j++) {
          const v = (mask >> BigInt(j)) & 1n ? 1 : 2;
          if (best.isRow) {
            if (g2[best.idx * C + j] === 0) { g2[best.idx * C + j] = v; cC[j] = 1; }
          } else if (g2[j * C + best.idx] === 0) { g2[j * C + best.idx] = v; cR[j] = 1; }
        }
        if (best.isRow) cR[best.idx] = 1; else cC[best.idx] = 1;
        const r = dfs(g2, cR, cC);
        if (r) return r;
        if (budgetHit) return null;
      }
      return null;
    }
    // fallback: every unsolved line has >200 placements — branch on one cell.
    // First unknown cell, row-major; try filled, then empty.
    for (let i = 0; i < R * C; i++) {
      if (g[i] === 0) {
        guesses++;
        const rr = Math.floor(i / C), cc = i % C;
        const dR = new Uint8Array(R), dC = new Uint8Array(C);
        dR[rr] = 1; dC[cc] = 1;
        const g2 = g.slice(); g2[i] = 1;
        const r1 = dfs(g2, dR, dC);
        if (r1) return r1;
        if (budgetHit) return null;
        const g3 = g.slice(); g3[i] = 2;
        return dfs(g3, dR, dC);
      }
    }
    return null;
  }

  const out = dfs(grid);
  if (out) return { grid: out, solved: true, nodes, guesses, contradiction: false, budgetHit: false };
  // distinguish contradiction (search exhausted) from budget hit
  return { grid, solved: false, nodes, guesses, contradiction: !budgetHit, budgetHit };
}

// Propagation-only solve (no search): used by the harness to replicate the
// generator's filter (puzzles line solving alone cannot finish).
export function propagateOnly(rowClues, colClues) {
  const R = rowClues.length, C = colClues.length;
  const r = solve(rowClues, colClues, { nodeCap: 0 });
  // nodeCap 0: dfs runs propagate once, then nodes(1) > 0 -> budgetHit before branching.
  // So: solved=true means propagation alone finished it; solved=false with
  // contradiction=false means propagation stalled (needs search).
  return r;
}

// Verify a grid satisfies every clue. Independent of the solver internals.
export function verifyGrid(grid, R, C, rowClues, colClues) {
  const runs = (arr) => {
    const out = [];
    let n = 0;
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

export function cluesFromGrid(grid, R, C) {
  const rows = [], cols = [];
  const runs = (arr) => {
    const out = [];
    let n = 0;
    for (const v of arr) { if (v === 1) n++; else if (n) { out.push(n); n = 0; } }
    if (n) out.push(n);
    return out;
  };
  for (let r = 0; r < R; r++) { const a = []; for (let c = 0; c < C; c++) a.push(grid[r * C + c]); rows.push(runs(a)); }
  for (let c = 0; c < C; c++) { const a = []; for (let r = 0; r < R; r++) a.push(grid[r * C + c]); cols.push(runs(a)); }
  return { rows, cols };
}


// ---- entry adapter (kit I/O + work budget) ----
// Reads /input/<id>/puzzle.txt (MAKEFUN_INPUT_DIR override), writes
// /output/<id>/solution.txt (MAKEFUN_OUTPUT_DIR override).
// Deterministic: fixed solve order (size ascending, bank small first),
// per-tier node caps (work-based, never clock), always a valid-format grid.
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
function nodeCapFor(W, H) {
  const m = Math.max(W, H);
  if (m <= 30) return 2000;
  if (m <= 50) return 1000;
  return 150;
}
const ids = readdirSync(IN_DIR).sort();
const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8')) }));
puzzles.sort((a, b) => (a.W * a.H) - (b.W * b.H));
for (const p of puzzles) {
  const r = solve(p.rows, p.cols, { nodeCap: nodeCapFor(p.W, p.H) });
  const ok = r.solved && verifyGrid(r.grid, p.H, p.W, p.rows, p.cols);
  const grid = r.grid; // solved grid, or root propagation fixpoint (unknowns -> '.')
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === 1 ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT_DIR, p.id), { recursive: true });
  writeFileSync(join(OUT_DIR, p.id, 'solution.txt'), lines.join(String.fromCharCode(10)) + String.fromCharCode(10));
}
