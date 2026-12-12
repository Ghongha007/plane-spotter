// node tests/detect.test.js : checks the tile, decode and merge maths without a browser
const assert = require("assert"); require("../detect.js"); const S = globalThis.SS;
assert.deepStrictEqual(S.tiles(600, 500), [{ x: 0, y: 0, w: 600, h: 500 }]);
const t = S.tiles(800, 700); assert.strictEqual(t.length, 4);
for (const k of t) { assert(k.x + k.w <= 800 && k.y + k.h <= 700); }
assert.deepStrictEqual([...new Set(t.map((k) => k.x))], [0, 288]);
// 900 px wide: 0, 384 and an edge tile at 388 would nearly repeat, so the edge tile replaces 384
assert.deepStrictEqual([...new Set(S.tiles(900, 600).map((k) => k.x))], [0, 388]);
const big = S.tiles(4000, 3000); assert(big.every((k) => k.w === 512 && k.h === 512)); assert.strictEqual(Math.max(...big.map((k) => k.x + k.w)), 4000);
// resolution-matched tiles: 512 px at 0.35 m covers ~180 m, so 0.7 m imagery gets 256 px tiles; limits hold
assert.strictEqual(S.tileFor(0.35), 512); assert.strictEqual(S.tileFor(0.7), 256); assert.strictEqual(S.tileFor(0), 512);
assert.strictEqual(S.tileFor(5), 160); assert.strictEqual(S.tileFor(0.01), 1600);
const t6 = S.tiles(1600, 1200, 597); assert(t6.every((k) => k.w === 597 && k.x + k.w <= 1600 && k.y + k.h <= 1200)); assert.strictEqual(Math.max(...t6.map((k) => k.y + k.h)), 1200);
// decode: one query, class 2 strongest, box centred in a 930 tile offset by (100, 50)
const Q = 2, C = 3, lg = new Float32Array([-5, -5, 3, -9, -9, -9]), bx = new Float32Array([0.5, 0.5, 0.2, 0.1, 0.5, 0.5, 0.1, 0.1]);
const d = S.decode(lg, bx, Q, C, { x: 100, y: 50, w: 930, h: 930 }, 0.3);
assert.strictEqual(d.length, 1); assert.strictEqual(d[0].top[0].c, 2);
assert(Math.abs(d[0].x1 - (100 + 0.4 * 930)) < 1e-3 && Math.abs(d[0].y2 - (50 + 0.55 * 930)) < 1e-3);
// merge keeps the higher-scoring of two overlapping boxes, and keeps separate boxes
const a = { x1: 0, y1: 0, x2: 10, y2: 10, score: 0.9 }, b = { x1: 1, y1: 1, x2: 10, y2: 10, score: 0.5 }, c = { x1: 50, y1: 50, x2: 60, y2: 60, score: 0.4 };
assert.deepStrictEqual(S.merge([b, c, a]), [a, c]);
// a weaker small box mostly inside a stronger big one is a fragment and goes; a stronger small one stays
const big1 = { x1: 0, y1: 0, x2: 200, y2: 200, score: 0.9 }, frag = { x1: 10, y1: 10, x2: 60, y2: 40, score: 0.5 };
assert.deepStrictEqual(S.merge([frag, big1]), [big1]); assert.strictEqual(S.inside(frag, big1), 1);
const strongSmall = { ...frag, score: 0.95 }; assert.strictEqual(S.merge([strongSmall, big1]).length, 2);
// length: an upright 100 x 20 px box at 0.5 m/px is about 50 m; a square diagonal box gives a range up to the diagonal
const up = S.lengthRange({ x1: 0, y1: 0, x2: 100, y2: 20 }, 0.5); assert.strictEqual(up.min, 50); assert(Math.abs(up.max - Math.hypot(100, 20) * 0.5) < 1e-9);
assert.strictEqual(S.lengthText(up), "about 50 m across");
assert(S.lengthText(S.lengthRange({ x1: 0, y1: 0, x2: 100, y2: 100 }, 1)).startsWith("about 100 to 140 m across"));
assert.strictEqual(S.lengthRange(a, 0), null); assert.strictEqual(S.lengthRange(a, NaN), null); assert.strictEqual(S.lengthText(null), "");
// records, CSV and osint-visuals marks
const det = { x1: 10, y1: 20, x2: 110, y2: 40, score: 0.8, top: [{ c: 0, p: 0.8 }, { c: 1, p: 0.1 }] };
const rows = S.records([det], 200, 100, 0.5, (c) => ["Destroyer, \"x\"", "Frigate"][c]);
assert.strictEqual(rows[0].centre_x_pct, 30); assert.strictEqual(rows[0].centre_y_pct, 30); assert.strictEqual(rows[0].size_m_min, 50);
assert.strictEqual(rows[0].also_possible, "Frigate (10%)");
const csv = S.toCSV(rows).split("\n"); assert.strictEqual(csv[0].split(",")[0], "number"); assert(csv[1].includes('"Destroyer, ""x"""'));
assert.deepStrictEqual(S.marks(rows), ['--mark "30%,30%,1 Destroyer, \'x\'"']);
assert.strictEqual(S.records([det], 200, 100, 0, () => "Ship")[0].size_m_min, "");
// size check against a wingspan range: 40 m fits "large" (36+), 10 m is smaller, 60 m is larger than "medium" (15-36)
const R = (a, b) => ({ min: a, max: b });
assert.strictEqual(S.sizeFit(R(40, 44), [36, 90]), "fits"); assert.strictEqual(S.sizeFit(R(10, 12), [36, 90]), "smaller");
assert.strictEqual(S.sizeFit(R(60, 70), [15, 36]), "larger"); assert.strictEqual(S.sizeFit(R(40, 45), [15, 36]), "fits");
assert.strictEqual(S.sizeFit(null, [15, 36]), ""); assert.strictEqual(S.sizeFit(R(40, 45), undefined), "");
console.log("detect.js: all checks passed");
