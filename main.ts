// Nonogram solver, strongest-version design (see ../ANALYSIS.md):
//   1. Exact line deduction by dynamic programming (forward/backward
//      reachability over (position, block) states) — the same deduction power
//      as enumerating every placement, at polynomial cost.
//   2. Incremental propagation over a dirty-line queue, with a bounded cache
//      of line results keyed by (clue, line state) — the pbnsolve trick.
//   3. Fully probing at the root only: both values of frontier cells are
//      tested, forced cells are harvested, and the per-cell impact scores
//      guide branching (the LalaFrogKK / nonosolve pattern). Probes whose
//      lines have not changed since their last probe are skipped.
//   4. Depth-first search branching on single cells of the line with the
//      fewest placements left, propagation incremental from the branch cell,
//      undo by trail, and a deterministic two-phase value order (filled-first,
//      then a restart empty-first).
// All work is budgeted in line analyses, a counter that tracks wall time
// closely; the clock is never read, so two runs write identical bytes.
//
// Input:  MAKEFUN_INPUT_DIR/<id>/puzzle.txt  ("W H", H row clues, W column clues)
// Output: MAKEFUN_OUTPUT_DIR/<id>/solution.txt (H lines of W '#' / '.' cells)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

// ---------------------------------------------------------------------------
// Line analysis (exact DP). Scratch buffers are module-level and reused;
// analyseLine never re-enters itself, so sharing is safe.
// ---------------------------------------------------------------------------

let dpA = new Uint8Array(0);
let dpB = new Uint8Array(0);
let dpFill = new Uint8Array(0);
let dpEmpty = new Uint8Array(0);
let dpNoFill = new Int32Array(0);
let dpCount = new Float64Array(0);
let dpDiff = new Int32Array(0);

function ensureScratch(n, k) {
  const cells = (n + 2) * (k + 1);
  if (dpA.length < cells) {
    dpA = new Uint8Array(cells);
    dpB = new Uint8Array(cells);
    dpCount = new Float64Array(cells);
  }
  if (dpFill.length < n) {
    dpFill = new Uint8Array(n);
    dpEmpty = new Uint8Array(n);
    dpNoFill = new Int32Array(n + 1);
    dpDiff = new Int32Array(n + 1);
  }
}

// Analyse one line. `state` is an Int8Array of length n (UNKNOWN/EMPTY/FILLED).
// Returns 1 on contradiction; otherwise 0 and `forced` holds, per cell, the
// value it takes in every consistent placement, or -2 when not forced.
function analyseLine(clue, state, n, forced) {
  const k = clue.length;
  ensureScratch(n, k);
  const A = dpA;
  const B = dpB;
  const W = k + 1;
  A.fill(0, 0, (n + 1) * W);
  B.fill(0, 0, (n + 1) * W);

  const noFill = dpNoFill;
  noFill[0] = 0;
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (state[i] === EMPTY ? 1 : 0);

  // A[i*W+b]: first i cells realise the first b blocks, cell i-1 not filled
  // by block b (a separator was consumed).
  A[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      if (!A[i * W + b]) continue;
      if (i < n && state[i] !== FILLED) A[(i + 1) * W + b] = 1;
      if (b < k) {
        const len = clue[b];
        const j = i + len;
        if (j <= n && noFill[j] - noFill[i] === 0) {
          if (j === n) A[n * W + b + 1] = 1;
          else if (state[j] !== FILLED) A[(j + 1) * W + b + 1] = 1;
        }
      }
    }
  }
  if (!A[n * W + k]) return 1;

  // B[i*W+b]: cells i..n-1 realise blocks b..k-1, separator/start before i.
  B[n * W + k] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let b = 0; b <= k; b++) {
      let ok = false;
      if (state[i] !== FILLED && B[(i + 1) * W + b]) ok = true;
      if (!ok && b < k) {
        const len = clue[b];
        const j = i + len;
        if (j <= n && noFill[j] - noFill[i] === 0) {
          if (j === n) ok = b + 1 === k;
          else if (state[j] !== FILLED && B[(j + 1) * W + b + 1]) ok = true;
        }
      }
      B[i * W + b] = ok ? 1 : 0;
    }
  }

  const canFill = dpFill;
  const canBeEmpty = dpEmpty;
  canFill.fill(0, 0, n);
  canBeEmpty.fill(0, 0, n);
  // Coverage by difference array: for each block, mark its feasible starts,
  // then a prefix sum tells which cells some feasible placement covers.
  const diff = dpDiff;
  for (let b = 0; b < k; b++) {
    const len = clue[b];
    diff.fill(0, 0, n + 1);
    let any = 0;
    for (let s = 0; s + len <= n; s++) {
      if (!A[s * W + b] || noFill[s + len] - noFill[s] !== 0) continue;
      const j = s + len;
      const suffixOk = j === n ? b + 1 === k : state[j] !== FILLED && B[(j + 1) * W + b + 1] === 1;
      if (!suffixOk) continue;
      diff[s] += 1;
      diff[j] -= 1;
      any = 1;
      if (j < n) canBeEmpty[j] = 1;
    }
    if (!any) continue;
    let run = 0;
    for (let i = 0; i < n; i++) {
      run += diff[i];
      if (run > 0) canFill[i] = 1;
    }
  }
  for (let i = 0; i < n; i++) {
    if (state[i] === FILLED) continue;
    for (let b = 0; b <= k; b++) {
      if (A[i * W + b] && B[(i + 1) * W + b]) {
        canBeEmpty[i] = 1;
        break;
      }
    }
  }

  for (let i = 0; i < n; i++) {
    if (state[i] === FILLED && !canFill[i]) return 1;
    if (state[i] === EMPTY && !canBeEmpty[i]) return 1;
    if (state[i] === UNKNOWN) {
      if (!canFill[i] && !canBeEmpty[i]) return 1;
      forced[i] = !canFill[i] ? EMPTY : !canBeEmpty[i] ? FILLED : -2;
    } else {
      forced[i] = -2;
    }
  }
  return 0;
}

// Count placements of one line consistent with `state`, capped at `cap`.
// Uses the shared DP buffer; no allocation.
function countPlacements(clue, state, n, cap) {
  const k = clue.length;
  ensureScratch(n, k);
  const cnt = dpCount;
  const W = k + 1;
  cnt.fill(0, 0, (n + 1) * W);
  const noFill = dpNoFill;
  noFill[0] = 0;
  for (let i = 0; i < n; i++) noFill[i + 1] = noFill[i] + (state[i] === EMPTY ? 1 : 0);
  cnt[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= k; b++) {
      const c = cnt[i * W + b];
      if (c === 0) continue;
      if (i < n && state[i] !== FILLED) {
        const t = (i + 1) * W + b;
        cnt[t] = Math.min(cap, cnt[t] + c);
      }
      if (b < k) {
        const len = clue[b];
        const j = i + len;
        if (j <= n && noFill[j] - noFill[i] === 0) {
          if (j === n) {
            const t = n * W + b + 1;
            cnt[t] = Math.min(cap, cnt[t] + c);
          } else if (state[j] !== FILLED) {
            const t = (j + 1) * W + b + 1;
            cnt[t] = Math.min(cap, cnt[t] + c);
          }
        }
      }
    }
  }
  return cnt[n * W + k];
}

// ---------------------------------------------------------------------------
// Puzzle: grid, trail-based undo, cached incremental propagation, root
// probing, cell-branching DFS. One shared budget counts line analyses.
// ---------------------------------------------------------------------------

const CACHE_LIMIT = 200000;

class Puzzle {
  constructor(width, height, rowClues, colClues, budget) {
    this.width = width;
    this.height = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.budget = budget; // {left: number} in line analyses
    this.cells = new Int8Array(width * height).fill(UNKNOWN);
    this.trail = []; // indices of cells set since the start, for undo
    this.lineCount = width + height;
    this.lineVersion = new Int32Array(this.lineCount); // bumps on any change
    this.inQueue = new Uint8Array(this.lineCount);
    this.queue = [];
    this.lineState = new Int8Array(Math.max(width, height));
    this.lineForced = new Int8Array(Math.max(width, height));
    this.cache = new Map(); // key -> Int8Array forced | null (contradiction)
    this.unknowns = width * height;
    // Decided-cell counts per row/column, maintained by setCell/undoTo.
    this.rowSet = new Int32Array(height);
    this.colSet = new Int32Array(width);
    // Per-cell probing memory: combined line-version stamp at last probe.
    this.probeStamp = new Int32Array(width * height).fill(-1);
    // Impact scores from the latest probe round: decided-cell counts.
    this.impactFill = new Int32Array(width * height).fill(-1);
    this.impactEmpty = new Int32Array(width * height).fill(-1);
  }

  lineLength(line) {
    return line < this.height ? this.width : this.height;
  }

  lineClue(line) {
    return line < this.height ? this.rowClues[line] : this.colClues[line - this.height];
  }

  cellIndex(line, i) {
    return line < this.height ? line * this.width + i : i * this.width + (line - this.height);
  }

  readLine(line) {
    const { width, height, cells, lineState } = this;
    if (line < height) {
      const base = line * width;
      for (let i = 0; i < width; i++) lineState[i] = cells[base + i];
    } else {
      const c = line - height;
      for (let i = 0; i < height; i++) lineState[i] = cells[i * width + c];
    }
  }

  markDirty(line) {
    if (!this.inQueue[line]) {
      this.inQueue[line] = 1;
      this.queue.push(line);
    }
  }

  // Set a cell (assumed UNKNOWN), record it on the trail, dirty its lines.
  setCell(idx, value) {
    this.cells[idx] = value;
    this.trail.push(idx);
    this.unknowns--;
    const r = (idx / this.width) | 0;
    const c = idx % this.width;
    this.rowSet[r]++;
    this.colSet[c]++;
    this.lineVersion[r]++;
    this.lineVersion[this.height + c]++;
    this.markDirty(r);
    this.markDirty(this.height + c);
  }

  undoTo(mark) {
    while (this.trail.length > mark) {
      const idx = this.trail.pop();
      this.cells[idx] = UNKNOWN;
      this.unknowns++;
      const r = (idx / this.width) | 0;
      const c = idx % this.width;
      this.rowSet[r]--;
      this.colSet[c]--;
      this.lineVersion[r]++;
      this.lineVersion[this.height + c]++;
    }
    this.queue.length = 0;
    this.inQueue.fill(0);
  }

  // Analyse one line, through the cache. Every call — hit or miss — draws
  // one unit from the budget, so the budget tracks total work (and hence
  // wall time), not just novel lines. Returns 1 on contradiction, else 0
  // with this.lineForced filled.
  analyseCached(line) {
    this.budget.left--;
    const n = this.lineLength(line);
    this.readLine(line);
    const clue = this.lineClue(line);
    // Cheap key: the line's identity plus its state packed as char codes
    // (state + 1 in {0,1,2}).
    const codes = new Array(n + 1);
    codes[0] = line;
    for (let i = 0; i < n; i++) codes[i + 1] = this.lineState[i] + 1;
    const key = String.fromCharCode.apply(null, codes);
    const hit = this.cache.get(key);
    if (hit !== undefined) {
      if (hit === null) return 1;
      this.lineForced.set(hit.subarray(0, n));
      return 0;
    }
    const bad = analyseLine(clue, this.lineState, n, this.lineForced);
    if (this.cache.size >= CACHE_LIMIT) this.cache.clear();
    if (bad) {
      this.cache.set(key, null);
      return 1;
    }
    this.cache.set(key, new Int8Array(this.lineForced.subarray(0, n)));
    return 0;
  }

  // Propagate the dirty queue to a fixed point. False on contradiction.
  propagate() {
    const { height, width } = this;
    while (this.queue.length > 0) {
      if (this.budget.left <= 0) return true; // out of budget: stop, not a contradiction
      const line = this.queue.pop();
      this.inQueue[line] = 0;
      if (this.analyseCached(line) !== 0) return false;
      const n = this.lineLength(line);
      for (let i = 0; i < n; i++) {
        const f = this.lineForced[i];
        if (f === -2) continue;
        const idx = this.cellIndex(line, i);
        if (this.cells[idx] === UNKNOWN) this.setCell(idx, f);
      }
    }
    return true;
  }

  propagateAll() {
    for (let l = 0; l < this.lineCount; l++) this.markDirty(l);
    return this.propagate();
  }

  // Test one assignment on the trail; returns {ok, set} where `set` lists
  // the [index, value] pairs the test propagation settled (the branch cell
  // first). State is restored before returning.
  testAssignment(idx, value) {
    const mark = this.trail.length;
    this.setCell(idx, value);
    const ok = this.propagate();
    const set = [];
    for (let t = mark; t < this.trail.length; t++) {
      const ci = this.trail[t];
      set.push([ci, this.cells[ci]]);
    }
    this.undoTo(mark);
    return { ok, set };
  }

  // Fully probing (the nonosolve / LalaFrogKK pattern): test BOTH values of
  // every unknown cell. A value that contradicts is excluded for real; cells
  // that both branches settle the SAME way are harvested as agreements.
  // Impact scores (cells settled per branch) are recorded for branching.
  // Rounds repeat while harvesting pays, subject to the budget and to the
  // probe skip rule: a cell is skipped when neither of its lines changed
  // since its last probe. Returns false on contradiction.
  rootProbe() {
    const { width, height, cells } = this;
    for (;;) {
      if (this.budget.left <= 0 || this.unknowns === 0) return true;
      let harvested = 0;
      let probed = 0;
      for (let idx = 0; idx < cells.length; idx++) {
        if (this.budget.left <= 0) return true;
        if (cells[idx] !== UNKNOWN) continue;
        const r = (idx / width) | 0;
        const c = idx % width;
        const stamp = this.lineVersion[r] + this.lineVersion[height + c] * 100000;
        if (this.probeStamp[idx] === stamp) continue;
        this.probeStamp[idx] = stamp;
        probed++;
        const tf = this.testAssignment(idx, FILLED);
        if (!tf.ok) {
          this.setCell(idx, EMPTY);
          if (!this.propagate()) return false;
          harvested++;
          continue;
        }
        const te = this.testAssignment(idx, EMPTY);
        if (!te.ok) {
          this.setCell(idx, FILLED);
          if (!this.propagate()) return false;
          harvested++;
          continue;
        }
        this.impactFill[idx] = tf.set.length;
        this.impactEmpty[idx] = te.set.length;
        // Agreement harvest: cells both branches settled identically.
        if (tf.set.length > 1 && te.set.length > 1) {
          const other = new Map(te.set);
          for (const [ci, v] of tf.set) {
            if (ci !== idx && other.get(ci) === v && cells[ci] === UNKNOWN) {
              this.setCell(ci, v);
              harvested++;
            }
          }
          if (harvested > 0 && !this.propagate()) return false;
        }
      }
      if (harvested === 0 || probed === 0) return true;
    }
  }

  // Pick the branch cell: an unknown cell of the line with the most decided
  // cells (the most constrained line — maintained counts, O(lines) per
  // pick), preferring probed cells by impact score.
  pickBranchCell() {
    let bestLine = -1;
    let bestDecided = -1;
    for (let line = 0; line < this.lineCount; line++) {
      const decided = line < this.height ? this.rowSet[line] : this.colSet[line - this.height];
      if (decided >= this.lineLength(line)) continue; // no unknowns
      if (decided > bestDecided) {
        bestDecided = decided;
        bestLine = line;
      }
    }
    if (bestLine < 0) return -1;
    // Among the line's unknown cells, take the one with the best probing
    // score (maximin impact); fall back to the first unknown.
    const n = this.lineLength(bestLine);
    this.readLine(bestLine);
    let bestIdx = -1;
    let bestScore = -1;
    for (let i = 0; i < n; i++) {
      if (this.lineState[i] !== UNKNOWN) continue;
      const idx = this.cellIndex(bestLine, i);
      if (bestIdx < 0) bestIdx = idx;
      const a = this.impactFill[idx];
      const b = this.impactEmpty[idx];
      if (a >= 0 && b >= 0) {
        const score = Math.min(a, b) * 1000 + Math.max(a, b);
        if (score > bestScore) {
          bestScore = score;
          bestIdx = idx;
        }
      }
    }
    return bestIdx;
  }

  // Full check of a completely decided grid: every line must analyse
  // clean. Guards against a grid filled while the budget cut propagation.
  verifyComplete() {
    for (let line = 0; line < this.lineCount; line++) {
      if (this.analyseCached(line) !== 0) return false;
    }
    return true;
  }

  // Depth-first search. Propagation is incremental (the queue already holds
  // the branch cell's lines after setCell). `order` is the value order.
  dfs(order) {
    if (this.unknowns === 0) return this.verifyComplete();
    if (this.budget.left <= 0) return false;
    const idx = this.pickBranchCell();
    if (idx < 0) return this.unknowns === 0;
    for (const value of order) {
      const mark = this.trail.length;
      this.setCell(idx, value);
      if (this.propagate() && this.dfs(order)) return true;
      this.undoTo(mark);
      if (this.budget.left <= 0) return false;
      // Re-dirty nothing: undo cleared the queue; the sibling branch starts
      // by setting the same cell, which re-dirties its two lines, and the
      // state is exactly the node state again.
    }
    return false;
  }

  solve() {
    if (!this.propagateAll()) return false;
    if (this.unknowns === 0) return this.verifyComplete();
    if (!this.rootProbe()) return false;
    if (this.unknowns === 0) return this.verifyComplete();
    // Snapshot the probed root state; phase 2 restarts from it.
    const snapshot = new Int8Array(this.cells);
    const snapTrail = this.trail.length;
    const snapUnknowns = this.unknowns;
    if (this.dfs([FILLED, EMPTY])) return true;
    if (this.budget.left <= 0) return false;
    this.cells.set(snapshot);
    this.trail.length = snapTrail;
    this.unknowns = snapUnknowns;
    this.queue.length = 0;
    this.inQueue.fill(0);
    this.rowSet.fill(0);
    this.colSet.fill(0);
    for (let idx = 0; idx < this.cells.length; idx++) {
      if (this.cells[idx] === UNKNOWN) continue;
      this.rowSet[(idx / this.width) | 0]++;
      this.colSet[idx % this.width]++;
    }
    return this.dfs([EMPTY, FILLED]);
  }
}

// ---------------------------------------------------------------------------
// Driver: parse every instance, solve smallest first, share one global
// budget of line analyses with a protected floor per remaining instance.
// ---------------------------------------------------------------------------

function parsePuzzle(text) {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0].split(/\s+/).map(Number);
  const clue = (s) => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rowClues = [];
  for (let r = 0; r < height; r++) rowClues.push(clue(lines[1 + r]));
  const colClues = [];
  for (let c = 0; c < width; c++) colClues.push(clue(lines[1 + height + c]));
  return { width, height, rowClues, colClues };
}

function renderGrid(puzzle) {
  const { width, height, cells } = puzzle;
  const rows = [];
  for (let r = 0; r < height; r++) {
    let row = '';
    for (let c = 0; c < width; c++) row += cells[r * width + c] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

// Global pool of line analyses for the whole set, and the per-instance
// floor/cap by area class. Calibrated so the set finishes well inside the
// 60 s wall locally; floors are reserved for instances not yet run.
const GLOBAL_POOL = 1500000;
function floorFor(area) {
  if (area <= 900) return 30000;
  if (area <= 2500) return 200000;
  return 250000;
}
function capFor(area) {
  if (area <= 900) return 200000;
  if (area <= 2500) return 450000;
  return 350000;
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir, { withFileTypes: true })
    .filter((e) => e.isDirectory())
    .map((e) => e.name)
    .sort();

  const puzzles = ids.map((id) => {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const parsed = parsePuzzle(text);
    return { id, parsed };
  });

  const order = puzzles.slice().sort((a, b) =>
    a.parsed.width * a.parsed.height - b.parsed.width * b.parsed.height ||
    (a.id < b.id ? -1 : 1));

  let pool = GLOBAL_POOL;
  const solved = new Map();
  for (let i = 0; i < order.length; i++) {
    const { id, parsed } = order[i];
    const area = parsed.width * parsed.height;
    // Reserve floors for the instances still to come.
    let reserve = 0;
    for (let j = i + 1; j < order.length; j++) {
      reserve += floorFor(order[j].parsed.width * order[j].parsed.height);
    }
    const allowance = Math.max(
      Math.min(floorFor(area), pool),
      Math.min(capFor(area), pool - reserve),
    );
    const budget = { left: allowance };
    const puzzle = new Puzzle(parsed.width, parsed.height, parsed.rowClues, parsed.colClues, budget);
    puzzle.solve();
    pool -= allowance - budget.left;
    if (pool < 0) pool = 0;
    solved.set(id, puzzle);
  }

  for (const { id } of puzzles) {
    const dir = join(outputDir, id);
    mkdirSync(dir, { recursive: true });
    writeFileSync(join(dir, 'solution.txt'), renderGrid(solved.get(id)));
  }
}

main();
