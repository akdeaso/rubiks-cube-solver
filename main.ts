// Rubik's Cube solver: an exhaustive two-phase (Kociemba) search over six orientations of the cube, the three axes
// each on the cube and on its inverse. Phase 1 lists every move sequence of a given exact length that brings the cube
// into <U, D, R2, L2, F2, B2>; phase 2 finishes inside that group, only where it can still beat the best answer.
// A solution with phase-1 length d1 is found once length d1 is exhausted, so after length D in all orientations any
// solution not found is longer than D + 1, which also proves short answers optimal.
//
// Everything is built at startup (a few seconds): move tables, the phase-2 pruning tables, and, reduced by the 16
// symmetries of the U-D axis, the exact phase-1 distance up to 8 and the corners' distance from solved.
// The search is budgeted in work units, never by the clock, so every run of the program answers the same.
// The phase-1 bound is the exact distance to the phase-2 group, stored to depth 9: B9 is a bitset of the
// (flip-slice class, twist) states within 9 moves (B8/H7 cover <= 8 / <= 7 with move masks).
// Extending the bound from 8 to 9 follows the branch-and-bound skill
// (hajibabaie/combinatorial-optimization-skills): bound strength is the whole game -- each exact level prunes
// the widest unpruned level of the tree, and the bound costs one bitset load per child at that level. A tenth
// level (B10) was tried and dropped: it pruned almost nothing (pass 1 79.9M units with B9 alone vs 80M with
// B10) while its streaming build cost ~11 s -- and on the server that pushed the run past the 60 s wall
// (v7 timed out server-side at 60.0 s despite 37.5 s locally), so the r1 = 10 level is unpruned instead.
//
// The cubie model (corner and edge numbering, the six face turns, the facelet order) is the kit's cube.mjs, which
// derives from cubejs (MIT); see NOTICE.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------------------------------------------
// Budget (deterministic), in work units: one unit is about one child position examined in either phase.
const TOTAL_WORK = Number(process.env.RUBIK_WORK ?? 226e6); // all the search of a run (10 cubes)
const PASS1_DEPTH = 13; // pass 1, every cube: all phase-1 lengths up to this, exhaustively ...
const PASS1_CAP = 25e6; // ... or until this much work on the cube
const SHORT = 16; // a cube answered in this few moves skips the last length of pass 1: it is rarely improvable
const P2_CAP = 11; // longest phase 2 tried while a cube has no solution yet
const MAX_D1 = 20;
// ---------------------------------------------------------------------------------------------------------------

const FACES = 'URFDLB';
interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[] }
const BASIC: Cubie[] = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];
// The whole-cube rotation by 120 degrees about the URF-DBL diagonal.
const ROT: Cubie = {
  cp: [0, 4, 5, 1, 3, 7, 6, 2], co: [1, 2, 1, 2, 2, 1, 2, 1],
  ep: [1, 8, 5, 9, 3, 11, 7, 10, 0, 4, 6, 2], eo: [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1],
};
const IDENT = (): Cubie => ({ cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] });

function mul(a: Cubie, b: Cubie): Cubie {
  const r = IDENT();
  for (let t = 0; t < 8; t++) { r.cp[t] = a.cp[b.cp[t]]; r.co[t] = (a.co[b.cp[t]] + b.co[t]) % 3; }
  for (let t = 0; t < 12; t++) { r.ep[t] = a.ep[b.ep[t]]; r.eo[t] = (a.eo[b.ep[t]] + b.eo[t]) % 2; }
  return r;
}
function inverse(a: Cubie): Cubie {
  const r = IDENT();
  for (let i = 0; i < 8; i++) { r.cp[a.cp[i]] = i; r.co[a.cp[i]] = (3 - a.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { r.ep[a.ep[i]] = i; r.eo[a.ep[i]] = a.eo[i]; }
  return r;
}
function same(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
}
function applyMoves(c: Cubie, moves: number[]): Cubie {
  for (const m of moves) for (let k = 0; k <= m % 3; k++) c = mul(c, BASIC[(m / 3) | 0]);
  return c;
}
const isSolved = (c: Cubie) => same(c, IDENT());

// ----- facelets -----
const fc = (face: string, n: number) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fc('U', 9), fc('R', 1), fc('F', 3)], [fc('U', 7), fc('F', 1), fc('L', 3)], [fc('U', 1), fc('L', 1), fc('B', 3)], [fc('U', 3), fc('B', 1), fc('R', 3)],
  [fc('D', 3), fc('F', 9), fc('R', 7)], [fc('D', 1), fc('L', 9), fc('F', 7)], [fc('D', 7), fc('B', 9), fc('L', 7)], [fc('D', 9), fc('R', 9), fc('B', 7)],
];
const EDGE_FACELET = [
  [fc('U', 6), fc('R', 2)], [fc('U', 8), fc('F', 2)], [fc('U', 4), fc('L', 2)], [fc('U', 2), fc('B', 2)],
  [fc('D', 6), fc('R', 8)], [fc('D', 2), fc('F', 8)], [fc('D', 4), fc('L', 8)], [fc('D', 8), fc('B', 8)],
  [fc('F', 6), fc('R', 4)], [fc('F', 4), fc('L', 6)], [fc('B', 6), fc('L', 4)], [fc('B', 4), fc('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  const c = IDENT();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const name = s[CORNER_FACELET[i][ori]] + s[CORNER_FACELET[i][(ori + 1) % 3]] + s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.indexOf(name);
    if (j < 0) return null;
    c.cp[i] = j; c.co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b), o = 0;
    if (j < 0) { j = EDGE_COLOR.indexOf(b + a); o = 1; }
    if (j < 0) return null;
    c.ep[i] = j; c.eo[i] = o;
  }
  return c;
}

// ----- coordinates -----
const N_TW = 2187, N_FL = 2048, N_SL = 495, N_CP = 40320, N_E4 = 11880, N_UD = 40320, N_SP = 24;

/** Rank of the k-tuple p of distinct values under n. */
function rank(p: number[], n: number, k: number): number {
  let idx = 0;
  for (let i = 0; i < k; i++) {
    let r = p[i];
    for (let j = 0; j < i; j++) if (p[j] < p[i]) r--;
    idx = idx * (n - i) + r;
  }
  return idx;
}
function unrank(idx: number, n: number, k: number): number[] {
  const digits = new Array<number>(k);
  for (let i = k - 1; i >= 0; i--) { digits[i] = idx % (n - i); idx = (idx / (n - i)) | 0; }
  const used = new Array<boolean>(n).fill(false);
  const p = new Array<number>(k);
  for (let i = 0; i < k; i++) {
    let r = digits[i], v = 0;
    for (;;) { if (!used[v]) { if (r === 0) break; r--; } v++; }
    used[v] = true; p[i] = v;
  }
  return p;
}
/** The 4-tuple's relative order, ranked 0..23. */
function pattern(p: number[]): number {
  const rel = p.map((x) => p.reduce((s, y) => s + (y < x ? 1 : 0), 0));
  return rank(rel, 4, 4);
}

// where each edge position goes under each face's quarter turn
const POS_MAP = BASIC.map((m) => { const a = new Array<number>(12); for (let t = 0; t < 12; t++) a[m.ep[t]] = t; return a; });

const twistOf = (co: number[]) => { let t = 0; for (let i = 0; i < 7; i++) t = t * 3 + co[i]; return t; };
const flipOf = (eo: number[]) => { let t = 0; for (let i = 0; i < 11; i++) t = t * 2 + eo[i]; return t; };
const maskToSlice = new Int16Array(4096).fill(-1);
const sliceToMask: number[] = [];
for (let m = 0; m < 4096; m++) {
  let b = 0;
  for (let i = 0; i < 12; i++) b += (m >> i) & 1;
  if (b === 4) { maskToSlice[m] = sliceToMask.length; sliceToMask.push(m); }
}
const SL0 = maskToSlice[0xf00];
const posOf = (ep: number[], edges: number[]) => edges.map((e) => ep.indexOf(e));

/** A move table over all 18 moves from the six quarter turns. */
function moveTable(n: number, quarter: (idx: number, face: number) => number): Uint16Array {
  const t = new Uint16Array(n * 18);
  for (let i = 0; i < n; i++) for (let f = 0; f < 6; f++) t[i * 18 + f * 3] = quarter(i, f);
  for (let i = 0; i < n; i++) for (let f = 0; f < 6; f++) {
    const a = t[i * 18 + f * 3];
    const b = t[a * 18 + f * 3];
    t[i * 18 + f * 3 + 1] = b;
    t[i * 18 + f * 3 + 2] = t[b * 18 + f * 3];
  }
  return t;
}

const twM = moveTable(N_TW, (idx, f) => {
  const co = new Array<number>(8); let s = 0, x = idx;
  for (let i = 6; i >= 0; i--) { co[i] = x % 3; s += co[i]; x = (x / 3) | 0; }
  co[7] = (3 - (s % 3)) % 3;
  const m = BASIC[f]; const r = new Array<number>(8);
  for (let t = 0; t < 8; t++) r[t] = (co[m.cp[t]] + m.co[t]) % 3;
  return twistOf(r);
});
const flM = moveTable(N_FL, (idx, f) => {
  const eo = new Array<number>(12); let s = 0, x = idx;
  for (let i = 10; i >= 0; i--) { eo[i] = x & 1; s += eo[i]; x >>= 1; }
  eo[11] = s & 1;
  const m = BASIC[f]; const r = new Array<number>(12);
  for (let t = 0; t < 12; t++) r[t] = (eo[m.ep[t]] + m.eo[t]) % 2;
  return flipOf(r);
});
const slM = moveTable(N_SL, (idx, f) => {
  const mask = sliceToMask[idx]; let r = 0;
  for (let i = 0; i < 12; i++) if ((mask >> i) & 1) r |= 1 << POS_MAP[f][i];
  return maskToSlice[r];
});
const cpM = moveTable(N_CP, (idx, f) => {
  const cp = unrank(idx, 8, 8); const m = BASIC[f];
  return rank(m.cp.map((from) => cp[from]), 8, 8);
});
const e4M = moveTable(N_E4, (idx, f) => rank(unrank(idx, 12, 4).map((p) => POS_MAP[f][p]), 12, 4));

const e4Pat = new Uint8Array(N_E4);
const e4ToU = new Int16Array(N_E4);
for (let i = 0; i < N_E4; i++) {
  const p = unrank(i, 12, 4);
  e4Pat[i] = pattern(p);
  e4ToU[i] = p.every((x) => x < 8) ? rank(p, 8, 4) : -1;
}

// phase 2
const P2M = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
const turnPos = (p: number, m: number) => { for (let k = 0; k <= m % 3; k++) p = POS_MAP[(m / 3) | 0][p]; return p; };
const udM = new Uint16Array(N_UD * 10);
(function () {
  for (let i = 0; i < N_UD; i++) {
  const u = unrank((i / 24) | 0, 8, 4);
  const q: number[] = [];
  for (let x = 0; x < 8; x++) if (!u.includes(x)) q.push(x);
  const d = unrank(i % 24, 4, 4).map((x) => q[x]);
  for (let j = 0; j < 10; j++) {
    const nu = u.map((p) => turnPos(p, P2M[j]));
    const nd = d.map((p) => turnPos(p, P2M[j]));
    udM[i * 10 + j] = rank(nu, 8, 4) * 24 + pattern(nd);
  }
}
})();
const spM = new Uint16Array(N_SP * 10);
for (let i = 0; i < N_SP; i++) {
  const s = unrank(i, 4, 4).map((x) => 8 + x);
  for (let j = 0; j < 10; j++) spM[i * 10 + j] = pattern(s.map((p) => turnPos(p, P2M[j])));
}
const cpM2 = new Uint16Array(N_CP * 10);
for (let i = 0; i < N_CP; i++) for (let j = 0; j < 10; j++) cpM2[i * 10 + j] = cpM[i * 18 + P2M[j]];

/** Breadth-first distances over the product of two coordinates. */
function pruneTable(na: number, nb: number, ma: Uint16Array, mb: Uint16Array, nm: number, a0: number, b0: number): Uint8Array {
  const t = new Uint8Array(na * nb).fill(255);
  t[a0 * nb + b0] = 0;
  let frontier = new Int32Array([a0 * nb + b0]);
  for (let depth = 0; frontier.length > 0; depth++) {
    const next = new Int32Array(Math.min(na * nb, frontier.length * nm));
    let cnt = 0;
    for (let k = 0; k < frontier.length; k++) {
      const i = frontier[k];
      const a = (i / nb) | 0, b = i - a * nb;
      for (let m = 0; m < nm; m++) {
        const j = ma[a * nm + m] * nb + mb[b * nm + m];
        if (t[j] === 255) { t[j] = depth + 1; next[cnt++] = j; }
      }
    }
    frontier = next.subarray(0, cnt);
  }
  return t;
}
const CS = pruneTable(N_CP, N_SP, cpM2, spM, 10, 0, 0);
const ES = pruneTable(N_UD, N_SP, udM, spM, 10, 0, 0);

// ----- the 16 symmetries that keep the U-D axis, as relabelings of the 18 moves -----
// A symmetry's action on a coordinate is found by walking the coordinate's move graph: conj(m(x)) = sig(m)(conj(x)).
interface Tree { order: Int32Array; parent: Int32Array; pmove: Uint8Array }
/** A spanning tree of a coordinate's move graph, parents first. */
function spanTree(n: number, x0: number, move: (x: number, m: number) => number): Tree {
  const parent = new Int32Array(n).fill(-1), pmove = new Uint8Array(n), order = new Int32Array(n);
  let head = 0, tail = 0;
  parent[x0] = x0; order[tail++] = x0;
  while (tail < n) {
    const x = order[head++];
    for (let m = 0; m < 18; m++) {
      const y = move(x, m);
      if (parent[y] < 0) { parent[y] = x; pmove[y] = m; order[tail++] = y; }
    }
  }
  return { order, parent, pmove };
}
function conjTable(t: Tree, move: (x: number, m: number) => number, sig: Uint8Array, verify: boolean): Int32Array {
  const n = t.order.length;
  const c = new Int32Array(n);
  c[t.order[0]] = t.order[0];
  for (let i = 1; i < n; i++) { const y = t.order[i]; c[y] = move(c[t.parent[y]], sig[t.pmove[y]]); }
  if (verify) for (let x = 0; x < n; x++) for (let m = 0; m < 18; m++) if (c[move(x, m)] !== move(c[x], sig[m])) throw new Error('not a symmetry');
  return c;
}
const N_FS = N_FL * N_SL;
const fsMove = (x: number, m: number) => { const f = (x / 495) | 0; return flM[f * 18 + m] * 495 + slM[(x - f * 495) * 18 + m]; };
const twMove = (x: number, m: number) => twM[x * 18 + m];
const cpMove = (x: number, m: number) => cpM[x * 18 + m];
const twTree = spanTree(N_TW, 0, twMove), cpTree = spanTree(N_CP, 0, cpMove), fsTree = spanTree(N_FS, SL0, fsMove);
interface Sym { sig: Uint8Array; tw: Int32Array; cp: Int32Array; fs: Int32Array }
function genSym(facePerm: number[], mirror: boolean): Sym {
  const sig = new Uint8Array(18);
  for (let m = 0; m < 18; m++) sig[m] = facePerm[(m / 3) | 0] * 3 + (mirror ? 2 - (m % 3) : m % 3);
  return { sig, tw: conjTable(twTree, twMove, sig, true), cp: conjTable(cpTree, cpMove, sig, true), fs: conjTable(fsTree, fsMove, sig, false) };
}
const idTable = (n: number) => { const t = new Int32Array(n); for (let i = 0; i < n; i++) t[i] = i; return t; };
const compose = (a: Int32Array, b: Int32Array) => { const t = new Int32Array(b.length); for (let i = 0; i < b.length; i++) t[i] = a[b[i]]; return t; };
const SYMS: Sym[] = [{ sig: Uint8Array.from({ length: 18 }, (_, i) => i), tw: idTable(N_TW), cp: idTable(N_CP), fs: idTable(N_FS) }];
{
  const gens = [genSym([0, 2, 4, 3, 5, 1], false), genSym([3, 4, 2, 0, 1, 5], false), genSym([0, 4, 2, 3, 1, 5], true)];
  const seen = new Set<string>([SYMS[0].sig.join()]);
  for (let i = 0; i < SYMS.length; i++) for (const g of gens) {
    const h = SYMS[i];
    const sig = Uint8Array.from(h.sig, (x) => g.sig[x]);
    if (seen.has(sig.join())) continue;
    seen.add(sig.join());
    SYMS.push({ sig, tw: compose(g.tw, h.tw), cp: compose(g.cp, h.cp), fs: compose(g.fs, h.fs) });
  }
  if (SYMS.length !== 16) throw new Error('expected 16 symmetries');
}
const twConj = new Uint16Array(16 * N_TW);
for (let s = 0; s < 16; s++) twConj.set(SYMS[s].tw, s * N_TW);

interface Classes { cls: Uint16Array; sym: Uint8Array; reps: Int32Array; stab: Uint16Array }
function symReduce(n: number, tables: Int32Array[]): Classes {
  const rep = new Int32Array(n).fill(0x7fffffff);
  const sym = new Uint8Array(n);
  for (let s = 0; s < 16; s++) { const t = tables[s]; for (let x = 0; x < n; x++) if (t[x] < rep[x]) { rep[x] = t[x]; sym[x] = s; } }
  const idx = new Int32Array(n).fill(-1);
  const reps: number[] = [];
  for (let x = 0; x < n; x++) if (rep[x] === x) { idx[x] = reps.length; reps.push(x); }
  const cls = new Uint16Array(n);
  for (let x = 0; x < n; x++) cls[x] = idx[rep[x]];
  const stab = new Uint16Array(reps.length);
  for (let c = 0; c < reps.length; c++) for (let s = 0; s < 16; s++) if (tables[s][reps[c]] === reps[c]) stab[c] |= 1 << s;
  return { cls, sym, reps: Int32Array.from(reps), stab };
}
/** Distances (exact to maxDepth; maxDepth + 1, a lower bound, beyond) over (class of a) x twist, by breadth-first search from the solved state. */
function symTable(k: Classes, move: (x: number, m: number) => number, a0: number, maxDepth: number): Uint8Array {
  const { cls, sym, reps, stab } = k;
  const unk = maxDepth + 1;
  const t = new Uint8Array(reps.length * N_TW).fill(unk);
  t[cls[a0] * N_TW] = 0;
  let frontier = new Int32Array([cls[a0] * N_TW]);
  for (let depth = 0; frontier.length > 0 && depth < maxDepth; depth++) {
    let next = new Int32Array(Math.max(1024, frontier.length * 4));
    let cnt = 0;
    for (let q = 0; q < frontier.length; q++) {
      const i = frontier[q];
      const c = (i / N_TW) | 0, b = i - c * N_TW, a = reps[c];
      for (let m = 0; m < 18; m++) {
        const a2 = move(a, m);
        const c2 = cls[a2];
        const b2 = twConj[sym[a2] * N_TW + twM[b * 18 + m]];
        const j = c2 * N_TW + b2;
        if (t[j] !== unk) continue;
        t[j] = depth + 1;
        if (cnt === next.length) { const g = new Int32Array(cnt * 2); g.set(next); next = g; }
        next[cnt++] = j;
        const st = stab[c2];
        if (st !== 1) for (let u = 1; u < 16; u++) if ((st >> u) & 1) { const j2 = c2 * N_TW + twConj[u * N_TW + b2]; if (t[j2] === unk) t[j2] = depth + 1; }
      }
    }
    frontier = next.subarray(0, cnt);
  }
  return t;
}
const FSK = symReduce(N_FS, SYMS.map((x) => x.fs));
// flip-slice -> class * 16 + symmetry
const fsInfo = new Int32Array(N_FS);
(function () { for (let x = 0; x < N_FS; x++) fsInfo[x] = FSK.cls[x] * 16 + FSK.sym[x]; })();
// The exact phase-1 distance up to 8 over (flip-slice class) x twist, kept small enough to stay in cache:
// B8 a bitset of the entries at distance <= 8, H7 a hash map of those <= 7 to their distance.
const N_P1 = FSK.reps.length * N_TW;
const B8 = new Uint8Array((N_P1 >> 3) + 1);
const B9 = new Uint8Array((N_P1 >> 3) + 1); // the entries at exact phase-1 distance <= 9
const B7 = new Uint8Array((N_P1 >> 3) + 1); // the entries at distance <= 7: a cheap test ahead of the H7 probe
const H7_BITS = 21;
const EMPTY = 0xffffffff;
const H7 = new Uint32Array(1 << H7_BITS).fill(EMPTY);
function hashPut(h: Uint32Array, bits: number, key: number, depth: number): void {
  let i = Math.imul(key, 0x9e3779b1) >>> (32 - bits);
  const mask = (1 << bits) - 1;
  while (h[i] !== EMPTY) i = (i + 1) & mask;
  h[i] = key * 16 + depth;
}
function buildP1(): void {
  const { cls, sym, reps, stab } = FSK;
  const mark = (j: number, depth: number) => {
    B9[j >> 3] |= 1 << (j & 7);
    if (depth <= 8) B8[j >> 3] |= 1 << (j & 7);
    if (depth <= 7) { hashPut(H7, H7_BITS, j, depth); B7[j >> 3] |= 1 << (j & 7); }
  };
  const j0 = cls[SL0] * N_TW;
  mark(j0, 0);
  let frontier = new Int32Array([j0]);
  for (let depth = 0; depth < 8; depth++) {
    let next = new Int32Array(Math.max(1024, frontier.length * 12));
    let cnt = 0;
    for (let q = 0; q < frontier.length; q++) {
      const i = frontier[q];
      const c = (i / N_TW) | 0, b = i - c * N_TW, a = reps[c];
      const f = (a / 495) | 0, sl = a - f * 495;
      for (let m = 0; m < 18; m++) {
        const a2 = flM[f * 18 + m] * 495 + slM[sl * 18 + m];
        const c2 = cls[a2];
        const b2 = twConj[sym[a2] * N_TW + twM[b * 18 + m]];
        const j = c2 * N_TW + b2;
        if ((B8[j >> 3] >> (j & 7)) & 1) continue;
        mark(j, depth + 1);
        if (depth < 8) {
          if (cnt === next.length) { const g = new Int32Array(cnt * 2); g.set(next); next = g; }
          next[cnt++] = j;
        }
        const st = stab[c2];
        if (st !== 1) for (let u = 1; u < 16; u++) if ((st >> u) & 1) {
          const j2 = c2 * N_TW + twConj[u * N_TW + b2];
          if (!((B8[j2 >> 3] >> (j2 & 7)) & 1)) mark(j2, depth + 1);
        }
      }
    }
    frontier = next.subarray(0, cnt);
  }
  // One more level, for the bound only: every child of a depth-8 entry is within 9 of the phase-2 group.
  // No frontier is kept for depth 10 here. The stabiliser equivalents ARE marked, exactly as in the
  // main loop: a table index is canonical only up to the stabiliser's action on the twist, so a state
  // within 9 can be queried under any of its stabiliser images and all of them must be in B9.
  // The depth-8 frontier is counting-sorted by class first: entries of one class share a flip-slice
  // representative, so the per-move (child class, symmetry) pairs are computed once per class and the B9
  // writes for one class land on a handful of hot cache lines instead of scattering over the table.
  {
    const nC = reps.length;
    const counts = new Int32Array(nC);
    for (let q = 0; q < frontier.length; q++) counts[(frontier[q] / N_TW) | 0]++;
    const offs = new Int32Array(nC + 1);
    for (let c = 0; c < nC; c++) offs[c + 1] = offs[c] + counts[c];
    const sorted = new Int32Array(frontier.length);
    const fill = offs.slice(0, nC);
    for (let q = 0; q < frontier.length; q++) {
      const i = frontier[q];
      sorted[fill[(i / N_TW) | 0]++] = i;
    }
    const jb = new Int32Array(18), bb = new Int32Array(18), sb = new Uint16Array(18);
    for (let c = 0; c < nC; c++) {
      const lo = offs[c], hi = offs[c + 1];
      if (lo === hi) continue;
      const a = reps[c];
      const f = (a / 495) | 0, sl = a - f * 495;
      for (let m = 0; m < 18; m++) {
        const a2 = flM[f * 18 + m] * 495 + slM[sl * 18 + m];
        const c2 = cls[a2];
        jb[m] = c2 * N_TW;
        bb[m] = sym[a2] * N_TW;
        sb[m] = stab[c2];
      }
      for (let q = lo; q < hi; q++) {
        const b18 = (sorted[q] - c * N_TW) * 18;
        for (let m = 0; m < 18; m++) {
          const b2 = twConj[bb[m] + twM[b18 + m]];
          const j = jb[m] + b2;
          B9[j >> 3] |= 1 << (j & 7);
          const st = sb[m];
          if (st !== 1) for (let u = 1; u < 16; u++) if ((st >> u) & 1) {
            const j2 = jb[m] + twConj[u * N_TW + b2];
            B9[j2 >> 3] |= 1 << (j2 & 7);
          }
        }
      }
    }
  }
}
buildP1();
// For each H7 entry, found on first visit: which moves (in the class representative's frame) bring the state one
// move nearer the phase-2 group, and which keep its distance.
const MASK_DOWN = new Int32Array(1 << H7_BITS).fill(-1);
const MASK_SAME = new Int32Array(1 << H7_BITS);
const SIG = new Uint8Array(16 * 18), SIG_INV = new Uint8Array(16 * 18);
for (let q = 0; q < 16; q++) for (let m = 0; m < 18; m++) { SIG[q * 18 + m] = SYMS[q].sig[m]; SIG_INV[q * 18 + SYMS[q].sig[m]] = m; }
let gSym = 0, gIdx = 0;
/** The table index of a state (in gIdx too) and, in gSym, the symmetry that takes it to its class representative. */
function canon(fs: number, tw: number): number {
  const info = fsInfo[fs];
  const q = info & 15;
  gSym = q;
  return (gIdx = (info >> 4) * 2187 + twConj[q * 2187 + tw]);
}
/** The H7 slot of table index j (its distance is H7[slot] & 15), or -1 when it is 8 or more from the phase-2 group. */
function find7(j: number): number {
  let i = Math.imul(j, 0x9e3779b1) >>> (32 - H7_BITS);
  for (;;) {
    const v = H7[i];
    if (v === EMPTY) return -1;
    if (v >>> 4 === j) return i;
    i = (i + 1) & ((1 << H7_BITS) - 1);
  }
}
const probe7 = (fs: number, tw: number) => find7(canon(fs, tw));
function fillMasks(slot: number, tw: number, fl: number, sl: number, sym: number): void {
  work += 18;
  const k = H7[slot] & 15;
  let down = 0, keep = 0;
  for (let m = 0; m < 18; m++) {
    const j = canon(flM[fl * 18 + m] * 495 + slM[sl * 18 + m], twM[tw * 18 + m]);
    if (((B7[j >> 3] >> (j & 7)) & 1) === 0) continue;
    const c = find7(j);
    const kc = H7[c] & 15;
    if (kc === k - 1) down |= 1 << SIG[sym * 18 + m]; else if (kc === k) keep |= 1 << SIG[sym * 18 + m];
  }
  MASK_DOWN[slot] = down; MASK_SAME[slot] = keep;
}
const CPK = symReduce(N_CP, SYMS.map((x) => x.cp));
const cpCls = CPK.cls, cpSym = CPK.sym;
const CD = symTable(CPK, cpMove, 0, 8); // the corners' distance from solved under all 18 moves, exact up to 8
for (const x of SYMS) { (x as any).fs = null; (x as any).cp = null; }

// ----- the three axes: rotation conjugates and how their moves map back -----
const ROT2 = mul(ROT, ROT);
if (!isSolved(mul(ROT2, ROT))) throw new Error('rotation is not of order 3');
const ROTS = [IDENT(), ROT, ROT2];
const ROTI = [IDENT(), ROT2, ROT];
// FACE_BACK[a][f]: the face of the real cube that face f of axis a's rotated cube stands for
const FACE_BACK: number[][] = [];
for (let a = 0; a < 3; a++) {
  const row: number[] = [];
  for (let f = 0; f < 6; f++) {
    const g = mul(mul(ROTS[a], BASIC[f]), ROTI[a]);
    const y = BASIC.findIndex((b) => same(b, g));
    if (y < 0) throw new Error('rotation does not map face turns to face turns');
    row.push(y);
  }
  FACE_BACK.push(row);
}

// ----- search -----
const INF = 99;
const path = new Int32Array(64);
const uS = new Int32Array(64), dS = new Int32Array(64), sS = new Int32Array(64);
let valid = 0;
let work = 0;
let limit = 0;
let abort = false;
let best = INF;
let bestSol: number[] = [];
let curD1 = 0;
let curO = 0;
let target: Cubie = IDENT();
const QUARTERS = [3, 5, 6, 8, 12, 14, 15, 17]; // R R' F F' L L' B B': the turns that leave the phase-2 group

function toReal(o: number, len: number): number[] {
  const a = o >> 1;
  const out: number[] = [];
  for (let i = 0; i < len; i++) out.push(FACE_BACK[a][(path[i] / 3) | 0] * 3 + (path[i] % 3));
  if (o & 1) { out.reverse(); for (let i = 0; i < out.length; i++) out[i] = out[i] - (out[i] % 3) + (2 - (out[i] % 3)); }
  return out;
}

function p2(cp: number, ud: number, sp: number, rem: number, d: number, last: number): boolean {
  work++;
  for (let j = 0; j < 10; j++) {
    const m = P2M[j];
    const face = (m / 3) | 0;
    if (face === last || face === last - 3) continue;
    const ncp = cpM2[cp * 10 + j], nsp = spM[sp * 10 + j];
    if (CS[ncp * 24 + nsp] >= rem) continue;
    const nud = udM[ud * 10 + j];
    if (ES[nud * 24 + nsp] >= rem) continue;
    path[d] = m;
    if (rem === 1) return true;
    if (p2(ncp, nud, nsp, rem - 1, d + 1, face)) return true;
  }
  return false;
}

function handoff(d1: number, last: number, cp: number): void {
  const M = best === INF ? P2_CAP : best - 1 - d1;
  for (let i = valid; i < d1; i++) {
    const m = path[i];
    uS[i + 1] = e4M[uS[i] * 18 + m];
    dS[i + 1] = e4M[dS[i] * 18 + m];
    sS[i + 1] = e4M[sS[i] * 18 + m];
  }
  valid = d1;
  const sp = e4Pat[sS[d1]];
  const c1 = CS[cp * 24 + sp];
  if (c1 > M) return;
  const ud = e4ToU[uS[d1]] * 24 + e4Pat[dS[d1]];
  const c2 = ES[ud * 24 + sp];
  if (c2 > M) return;
  for (let len = c1 > c2 ? c1 : c2; len <= M; len++) {
    if (len === 0 || p2(cp, ud, sp, len, d1, last)) {
      const sol = toReal(curO, d1 + len);
      if (isSolved(applyMoves(target, sol))) {
        best = sol.length;
        bestSol = sol;
        gains++;
        slack = best - 1 - curD1;
        if (best < curD1 + 2) abort = true;
      }
      valid = Math.min(valid, d1); // phase 2 wrote over path[d1..], which is beyond d1 anyway
      return;
    }
  }
}

let gains = 0; // improvements found since the caller last reset it
let slack = 0; // phase-2 moves a new solution may still use: best - 1 - curD1
const IS_QUARTER = new Uint8Array(18);
for (const m of QUARTERS) IS_QUARTER[m] = 1;
/** Phase 1 from a state with `rem` moves to go; slot is its H7 slot (or -1: 8 or more away) and sym its symmetry. */
function p1(tw: number, fl: number, sl: number, cp: number, rem: number, d: number, last: number, slot: number, sym: number): void {
  const r1 = rem - 1;
  if (slot >= 0) {
    const k = H7[slot] & 15;
    if (MASK_DOWN[slot] < 0) fillMasks(slot, tw, fl, sl, sym);
    if (rem === 1) {
      if (k !== 1) return;
      let mv = MASK_DOWN[slot];
      while (mv !== 0) {
        const low = mv & -mv;
        mv ^= low;
        const m = SIG_INV[sym * 18 + 31 - Math.clz32(low)];
        const face = (m / 3) | 0;
        if (IS_QUARTER[m] === 0 || face === last || face === last - 3) continue;
        path[d] = m;
        if (valid > d) valid = d;
        handoff(d + 1, face, cpM[cp * 18 + m]);
        if (abort) return;
      }
      return;
    }
    let mv = k === rem ? MASK_DOWN[slot] : k === r1 ? MASK_DOWN[slot] | MASK_SAME[slot] : 0x3ffff;
    while (mv !== 0) {
      const low = mv & -mv;
      mv ^= low;
      const m = SIG_INV[sym * 18 + 31 - Math.clz32(low)];
      const face = (m / 3) | 0;
      if (face === last || face === last - 3) continue;
      if (++work > limit) { abort = true; return; }
      const nt = twM[tw * 18 + m];
      const nc = cpM[cp * 18 + m];
      if (r1 + slack <= 8 && CD[cpCls[nc] * 2187 + twConj[cpSym[nc] * 2187 + nt]] > r1 + slack) continue;
      const nf = flM[fl * 18 + m], ns = slM[sl * 18 + m];
      const cs = probe7(nf * 495 + ns, nt);
      path[d] = m;
      if (valid > d) valid = d;
      p1(nt, nf, ns, nc, r1, d + 1, face, cs, gSym);
      if (abort) return;
    }
    return;
  }
  // 8 or more from the phase-2 group as far as is known, so rem >= 8
  if ((work += 15) > limit) { abort = true; return; }
  const tw18 = tw * 18, fl18 = fl * 18, sl18 = sl * 18, cp18 = cp * 18;
  if (r1 === 10) {
    // No exact bound reaches 10 (B10 was dropped: it pruned almost nothing for ~11 s of build, and the
    // server run timed out at the 60 s wall), so this level is unpruned like r1 > 10 -- but the H7 slot
    // and symmetry are still computed for the child, as in the B9 level below.
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === last || face === last - 3) continue;
      const nt = twM[tw18 + m];
      const fs = flM[fl18 + m] * 495 + slM[sl18 + m];
      const info = fsInfo[fs];
      const csym = info & 15;
      const j = (info >> 4) * 2187 + twConj[csym * 2187 + nt];
      const nc = cpM[cp18 + m];
      path[d] = m;
      if (valid > d) valid = d;
      p1(nt, flM[fl18 + m], slM[sl18 + m], nc, 10, d + 1, face, find7(j), csym);
      if (abort) return;
    }
    return;
  }
  if (r1 === 9) {
    // one level earlier than the B8 test: a child must be within 9 of the phase-2 group (B9, exact to 9).
    // A child outside B9 needs at least 10 moves to reach the group and cannot finish in the 9 remaining.
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === last || face === last - 3) continue;
      const nt = twM[tw18 + m];
      const fs = flM[fl18 + m] * 495 + slM[sl18 + m];
      const info = fsInfo[fs];
      const csym = info & 15;
      const j = (info >> 4) * 2187 + twConj[csym * 2187 + nt];
      if (((B9[j >> 3] >> (j & 7)) & 1) === 0) continue;
      const nc = cpM[cp18 + m];
      path[d] = m;
      if (valid > d) valid = d;
      p1(nt, flM[fl18 + m], slM[sl18 + m], nc, 9, d + 1, face, find7(j), csym);
      if (abort) return;
    }
    return;
  }
  if (r1 > 8) {
    // nothing can be pruned this far from the end: the children's distances are not even looked up
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === last || face === last - 3) continue;
      path[d] = m;
      if (valid > d) valid = d;
      p1(twM[tw18 + m], flM[fl18 + m], slM[sl18 + m], cpM[cp18 + m], r1, d + 1, face, -1, 0);
      if (abort) return;
    }
    return;
  }
  if (r1 === 8) {
    // the first level that can be pruned: a child must be within 8 of the phase-2 group
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (face === last || face === last - 3) continue;
      const nt = twM[tw18 + m];
      const fs = flM[fl18 + m] * 495 + slM[sl18 + m];
      const info = fsInfo[fs];
      const csym = info & 15;
      const j = (info >> 4) * 2187 + twConj[csym * 2187 + nt];
      if (((B8[j >> 3] >> (j & 7)) & 1) === 0) continue;
      const nc = cpM[cp18 + m];
      if (slack === 0 && CD[cpCls[nc] * 2187 + twConj[cpSym[nc] * 2187 + nt]] > 8) continue;
      path[d] = m;
      if (valid > d) valid = d;
      p1(nt, flM[fl18 + m], slM[sl18 + m], nc, 8, d + 1, face, find7(j), csym);
      if (abort) return;
    }
    return;
  }
  // exactly 8 away with 8 moves to go: only the moves that step nearer survive
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === last || face === last - 3) continue;
    const nt = twM[tw18 + m];
    const fs = flM[fl18 + m] * 495 + slM[sl18 + m];
    const info = fsInfo[fs];
    const csym = info & 15;
    const j = (info >> 4) * 2187 + twConj[csym * 2187 + nt];
    if (((B7[j >> 3] >> (j & 7)) & 1) === 0) continue;
    const cs = find7(j);
    const nc = cpM[cp18 + m];
    if (r1 + slack <= 8 && CD[cpCls[nc] * 2187 + twConj[cpSym[nc] * 2187 + nt]] > r1 + slack) continue;
    path[d] = m;
    if (valid > d) valid = d;
    p1(nt, flM[fl18 + m], slM[sl18 + m], nc, r1, d + 1, face, cs, csym);
    if (abort) return;
  }
}

interface Root { tw: number; fl: number; sl: number; cp: number; u: number; d: number; s: number }
function rootOf(c: Cubie): Root {
  let mask = 0;
  for (let i = 0; i < 12; i++) if (c.ep[i] >= 8) mask |= 1 << i;
  return {
    tw: twistOf(c.co), fl: flipOf(c.eo), sl: maskToSlice[mask], cp: rank(c.cp, 8, 8),
    u: rank(posOf(c.ep, [0, 1, 2, 3]), 12, 4), d: rank(posOf(c.ep, [4, 5, 6, 7]), 12, 4), s: rank(posOf(c.ep, [8, 9, 10, 11]), 12, 4),
  };
}

// A cube's search state: every phase-1 length up to `done` is exhausted, and orientations 0..part-1 of the next one.
interface Job { id: string; c: Cubie; roots: Root[]; best: number; sol: number[]; done: number; part: number; gained: boolean; deep: number[] }
const proven = (j: Job) => j.best <= j.done + 2; // nothing shorter is left once phase-1 length `done` is exhausted

/** The job's next orientation of its next phase-1 length; false when the work limit cut it short. */
function runPart(j: Job, cap: number): boolean {
  const d1 = j.done + 1, o = j.part;
  target = j.c; best = j.best; bestSol = j.sol;
  curD1 = d1; curO = o;
  slack = best === INF ? 99 : best - 1 - d1;
  limit = best === INF ? Infinity : cap;
  abort = false;
  valid = 0;
  const r = j.roots[o];
  uS[0] = r.u; dS[0] = r.d; sS[0] = r.s;
  if (d1 === 0) {
    if (r.tw === 0 && r.fl === 0 && r.sl === SL0) handoff(0, -1, r.cp);
  } else {
    const slot = probe7(r.fl * 495 + r.sl, r.tw);
    const sym = gSym;
    if (slot >= 0 ? (H7[slot] & 15) <= d1 : d1 >= 8) p1(r.tw, r.fl, r.sl, r.cp, d1, 0, -1, slot, sym);
  }
  j.best = best; j.sol = bestSol;
  if (best < d1 + 2) { j.done = d1; j.part = 0; return true; } // proven: no shorter solution exists
  if (abort) return false;
  if (++j.part === 6) { j.done = d1; j.part = 0; }
  return true;
}

// ----- main -----
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const DEBUG = !!process.env.RUBIK_DEBUG;
const cpu = () => (process.cpuUsage().user / 1e6).toFixed(2);
const str = (sol: number[]) => sol.map((m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3]).join(' ') + '\n';
const write = (j: Job) => writeFileSync(join(O, j.id, 'solution.txt'), str(j.sol));
if (DEBUG) console.error('tables ready', cpu());
const jobs: Job[] = [];
for (const id of readdirSync(I).sort()) {
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), '\n');
  let c: Cubie | null = null;
  try { c = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim()); } catch { c = null; }
  if (c === null) continue;
  const inv = inverse(c);
  const roots: Root[] = [];
  for (let a = 0; a < 3; a++) for (const x of [c, inv]) roots.push(rootOf(mul(mul(ROTI[a], x), ROTS[a])));
  jobs.push({ id, c, roots, best: isSolved(c) ? 0 : INF, sol: [], done: -1, part: 0, gained: false, deep: [] });
}
// pass 0: a first answer for every cube, written before any long search (the only search with no work limit)
for (const j of jobs) {
  while (j.best === INF && j.done < MAX_D1) runPart(j, Infinity);
  write(j);
}
// pass 1: every cube to PASS1_DEPTH
work = 0;
for (const j of jobs) {
  const cap = Math.min(TOTAL_WORK, work + PASS1_CAP);
  while ((j.done < PASS1_DEPTH - 1 || j.done < PASS1_DEPTH && j.best > SHORT) && !proven(j) && runPart(j, cap));
  write(j);
  if (DEBUG) console.error(j.id, 'pass 1:', j.best, 'moves, depth', j.done, 'work', work, 'cpu', cpu());
}
// pass 2: deeper, one orientation of one cube at a time, until the rest of the budget is spent. The next part goes
// to the cube that looks most improvable: a longer answer first (worth two orientations per move of length), fewer
// orientations already tried at this depth first, and a cube that pass 2 has already shortened ahead of its peers.
//
// Two phases. Phase A is the round-robin at depth 14; it stops once only the reserve is left (a part picked before
// the threshold may overshoot into the reserve by at most one slice). Phase B spends the reserve at depth 15 and
// beyond, where one orientation costs ~160M units whole and so can only be sampled: a slice is the first
// P2_SLICE units of an orientation's depth-first enumeration.
//
// Phase B is a variable neighborhood search over the allocation (variable-neighborhood-search skill,
// hajibabaie/combinatorial-optimization-skills, MIT) -- not over the cube search, which stays exhaustive and
// deterministic inside each part. The incumbent is the best answer per cube; the neighborhoods are the deep parts
// (cube, depth, orientation), each tried at most once and remembered with its outcome; the descent list is ordered
// cheapest first (the complete depth-14 parts of phase A before the depth-15 slices, depth 16 only after a cube's
// six depth-15 slices); the stopping rule is the work budget, never the clock, and nothing is random.
// The neighborhood change step is the skill's: an improvement recenters (k <- 1) -- the bound tightens at once and
// the rest of the slice searches around the new incumbent, and if that recentered search improves the cube again
// the cube keeps the turn for its next orientation, for as long as improvements keep coming; a slice (or recentered
// remainder) that comes back empty moves on (k <- k + 1) to the next cube in the diversification order: longest
// answer first, fewest deep slices so far first. v7 instead stayed on one cube until the reserve ran out, so only
// the first 19-move cube was ever sampled at depth 15; and its slice of 30M was two slices' worth: on the practice
// set every improvement found in 18 depth-15 slices sat in the first 18M units, most of them in the first 13M.
const urgency = (j: Job) => 2 * j.best - j.part + (j.gained ? 4 : 0);
const P2_RESERVE = 59e6; // work units held back for the depth-15 search (phase B)
const P2_SLICE = 15e6; // most work one deep part may take: four slices to the reserve
while (work < TOTAL_WORK - P2_RESERVE) {
  let j: Job | null = null;
  for (const x of jobs) if (!proven(x) && x.done < MAX_D1 && (j === null || urgency(x) > urgency(j))) j = x;
  if (j === null) break;
  const before = j.best;
  const ok = runPart(j, TOTAL_WORK - P2_RESERVE + P2_SLICE);
  if (j.best < before) j.gained = true;
  write(j);
  if (DEBUG) console.error(j.id, 'pass 2:', j.best, 'moves, depth', j.done, 'part', j.part, 'work', work, 'cpu', cpu());
  if (!ok) break;
}
// phase B: variable neighborhood search over the deep parts (advancing a job to depth 15 abandons its untried
// depth-14 orientations: the reserve is spent deeper).
for (const x of jobs) if (!proven(x) && x.done < 14) { x.done = 14; x.part = 0; }
const CUT_EMPTY = 1, CUT_GAIN = 2, COMPLETE = 3; // a deep part's outcome, kept in Job.deep; absent = untried
const partKey = (x: Job) => (x.done - 14) * 6 + x.part; // the job's next deep part
const open = (x: Job) => !proven(x) && x.done < MAX_D1 && x.deep[partKey(x)] === undefined;
const order = (x: Job) => 2 * x.best - x.deep.length; // diversification: longest answer, then least sampled
let center: Job | null = null; // the cube the search is centered on after an improvement, if any
let k = 1; // neighborhoods tried since the last improvement
while (work < TOTAL_WORK) {
  let j: Job | null = center !== null && open(center) ? center : null; // k = 1: stay on the improved cube
  if (j === null) for (const x of jobs) if (open(x) && (j === null || order(x) > order(j))) j = x;
  if (j === null) break;
  const key = partKey(j), w0 = work;
  gains = 0;
  const ok = runPart(j, Math.min(work + P2_SLICE, TOTAL_WORK));
  j.deep[key] = ok ? COMPLETE : gains > 0 ? CUT_GAIN : CUT_EMPTY; // never sliced again, whatever the outcome
  if (!ok && !proven(j) && ++j.part === 6) { j.done++; j.part = 0; }
  write(j);
  if (DEBUG) console.error(j.id, 'deep: k', k, 'part', key, 'gains', gains, '->', j.best, 'moves, cost', work - w0, 'work', work, 'cpu', cpu(), ok ? 'complete' : 'cut');
  // neighborhood change. One gain: the rest of this slice was already the search recentered on the new incumbent
  // and it came back empty. A second gain in the same slice: improvements keep coming, so the cube keeps the turn.
  if (gains > 1) { center = j; k = 1; } else { center = null; k = gains > 0 ? 1 : k + 1; }
}
if (DEBUG) console.error('rss MB', (process.memoryUsage().rss / 1048576) | 0, 'cpu', cpu());
