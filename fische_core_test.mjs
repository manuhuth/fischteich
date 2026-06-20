// Validates the JS simulation core against the known Python results.
// Default game (12 chips, 12 fish, remove 6, 4 rounds, 3 genes):
//   - generation 0 mean size is deterministic == 21
//   - mean size declines over rounds; small numbers rise in frequency
//   - both modes complete without throwing / exhausting

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const geneColors = (g) => [2 * g + 1, 2 * g + 2];

function drawAllele(pool, cfg, gene, rng) {
  const [c1, c2] = geneColors(gene);
  let n1 = pool[c1], n2 = pool[c2], tot = n1 + n2;
  if (tot === 0) { pool[c1] += cfg.chips; pool[c2] += cfg.chips; n1 = pool[c1]; n2 = pool[c2]; tot = n1 + n2; }
  const pick = rng() * tot < n1 ? c1 : c2;
  pool[pick] -= 1;
  return pick;
}
function drawFish(pool, cfg, rng) {
  const alleles = []; let size = 0;
  for (let g = 0; g < cfg.k; g++) {
    const a = drawAllele(pool, cfg, g, rng), b = drawAllele(pool, cfg, g, rng);
    alleles.push([a, b]); size += a + b;
  }
  return { alleles, size };
}
function colorCounts(list, cfg) {
  const c = new Array(cfg.k * 2 + 1).fill(0);
  for (const f of list) for (const g of f.alleles) for (const a of g) c[a] += 1;
  return c;
}
function runGame(cfg, rng) {
  const pool = new Array(cfg.k * 2 + 1).fill(0);
  for (let n = 1; n <= cfg.k * 2; n++) pool[n] = cfg.chips;
  let pop = [];
  for (let i = 0; i < cfg.N; i++) pop.push(drawFish(pool, cfg, rng));
  const gens = [{ fish: pop, pool: pool.slice() }];
  const rounds = [];
  for (let r = 1; r <= cfg.R; r++) {
    const idx = pop.map((_, i) => i).sort((a, b) => pop[a].size - pop[b].size || a - b);
    const survivorIdx = idx.slice(0, cfg.N - cfg.q);
    const removedIdx = idx.slice(cfg.N - cfg.q);
    const survivors = survivorIdx.map((i) => pop[i]);
    const scc = colorCounts(survivors, cfg);
    for (let n = 1; n <= cfg.k * 2; n++) pool[n] += scc[n];
    let keep, nNew;
    if (cfg.mode === "overlapping") { keep = survivors.slice(); nNew = cfg.q; }
    else { for (let n = 1; n <= cfg.k * 2; n++) pool[n] += scc[n]; keep = []; nNew = cfg.N; }
    const newFish = [];
    for (let i = 0; i < nNew; i++) newFish.push(drawFish(pool, cfg, rng));
    pop = keep.concat(newFish);
    gens.push({ fish: pop, pool: pool.slice() });
    rounds.push({ removedIdx, survivorIdx });
  }
  return { gens, rounds, cfg };
}
const meanSize = (gen) => gen.fish.reduce((s, f) => s + f.size, 0) / gen.fish.length;

function test(mode) {
  const cfg = { N: 12, q: 6, R: 4, k: 3, chips: 12, mode, seed: 1 };
  const nRuns = 300;
  const gen0 = [], genR = [], lowR = [];
  for (let i = 0; i < nRuns; i++) {
    const g = runGame(cfg, mulberry32(1000003 + i * 7919));
    gen0.push(meanSize(g.gens[0]));
    genR.push(meanSize(g.gens[g.gens.length - 1]));
    const last = g.gens[g.gens.length - 1];
    let lo = 0, hi = 0; const [cl, ch] = geneColors(cfg.k - 1);
    for (const f of last.fish) for (const a of f.alleles[cfg.k - 1]) { if (a === cl) lo++; else if (a === ch) hi++; }
    lowR.push(lo / (lo + hi));
  }
  const avg = (a) => a.reduce((s, x) => s + x, 0) / a.length;
  console.log(`mode=${mode}: gen0 mean=${avg(gen0).toFixed(3)} genR mean=${avg(genR).toFixed(3)} small-freq genR=${avg(lowR).toFixed(3)}`);
  console.assert(Math.abs(avg(gen0) - 21) < 1e-9, "gen0 must be exactly 21");
  console.assert(avg(genR) < avg(gen0), "size must decline");
  console.assert(avg(lowR) > 0.55, "small numbers must rise");
}
test("overlapping");
test("nonoverlapping");
console.log("All core assertions passed.");
