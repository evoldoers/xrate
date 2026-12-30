// Emission log-likelihoods computed on the GPU, in place of xrate's own
// Felsenstein pruning.
//
// Pruning is nearly all of an annotation run: 72% of one on 8 sequences, 91%
// on 37 and 96% on 100 (doc/WebGPU.md). xrate describes the work as a job
// (--emission-job), WGSL kernels compute it, and xrate reads the answers back
// (--emission-tables) instead of pruning. Both phases parse the grammar and
// build the envelope, which costs a second or two; the emissions they save
// cost minutes.
//
// The engine itself is webgpu/src/, served next to this file by whoever
// installs it (dist/emissions/ in the JBrowse plugin, emissions/ in the web
// front end), so a build without it simply has no GPU route.

// The smallest run worth sending to a GPU, as webgpu/src/job.js measures a
// job: emissions x tree nodes x the states of each emission's chain. Below it
// the dispatch and the readback cost more than the pruning they replace, and
// the engine declines the job, which makes xrate prune for itself.
//
// The crossover was measured on an Apple GPU at about 3 million emissions x
// tree nodes for a nucleotide grammar, where the weighting below multiplies by
// about 16. It predicts the pruning it replaces to within about a factor of
// two across grammars from 4 to 64 chain states and trees from 7 to 73 nodes;
// the unweighted count does not, since a codon emission costs 16 times a
// nucleotide one per node. Pass minWork to emissionEngine to retune it.
export const MIN_EMISSION_WORK = 48e6;

// Where the engine's modules are, by default: next to this file.
export function emissionsBaseUrl() {
  return new URL('./emissions/', import.meta.url).href;
}

let engines = new Map();   // base URL -> Promise of an engine, or of undefined

// Forgets what was found about this thread's GPU (for tests).
export function forgetEmissionEngine() {
  engines = new Map();
}

async function load(base) {
  const [job, gpu, tables] = await Promise.all([
    import(/* @vite-ignore */ `${base}job.js`),
    import(/* @vite-ignore */ `${base}gpu.js`),
    import(/* @vite-ignore */ `${base}tables.js`),
  ]);
  return { prepareJob: job.prepareJob, jobWork: job.jobWork, EmissionGPU: gpu.EmissionGPU,
           emissionTables: tables.emissionTables, packTables: tables.packTables };
}

/**
 * The engine this thread would use, or undefined if there is none to use:
 * { device, tables (jobText), values (jobText), lastSkip }, where device names
 * the GPU. Both answers are undefined for a job below minWork, and lastSkip
 * then says how big it was.
 *
 * A software adapter is turned down: SwiftShader prunes more slowly than
 * xrate's own CPU path, so the round trip would cost time rather than save it.
 * The answer is remembered, the failures included, so that a thread without a
 * GPU pays for one look.
 */
export function emissionEngine(baseUrl = emissionsBaseUrl(), { minWork = MIN_EMISSION_WORK } = {}) {
  const base = String(baseUrl);
  if (!engines.has(base)) engines.set(base, create(base, minWork).catch(() => undefined));
  return engines.get(base);
}

async function create(base, minWork) {
  const gpu = globalThis.navigator && globalThis.navigator.gpu;
  if (!gpu) return undefined;
  const engine = await load(base);
  // one device for the thread: creating one costs more than a job does
  const device = await engine.EmissionGPU.create(gpu);
  const info = device.adapterInfo || {};
  if (info.isFallbackAdapter || info.architecture === 'swiftshader') {
    device.destroy();
    return undefined;
  }
  // The kernel computes in f32, which is closer to the exact values than
  // xrate's own log-space arithmetic. The two answers below carry the same
  // numbers and differ only in how they travel.
  const answer = {
    device: info.description || info.device || info.vendor || 'a WebGPU device',
    lastSkip: undefined,
  };
  const compute = async (jobText) => {
    const job = engine.prepareJob(jobText);
    // A job too small to be worth the round trip is declined, not computed:
    // both answers come back undefined, which tells xrate to prune for itself.
    const size = engine.jobWork(job);
    if (size.work < minWork) {
      answer.lastSkip = { ...size, minWork };
      return { job, tables: undefined };
    }
    answer.lastSkip = undefined;
    return { job, tables: engine.emissionTables(job, await device.compute(job)) };
  };
  return Object.assign(answer, {
    // as the binary file xrate reads (--emission-tables)
    tables: async (jobText) => {
      const { job, tables } = await compute(jobText);
      return tables && engine.packTables(job, tables, 4);
    },
    // as one array for xrate to read out of the heap (--js-emissions): the
    // signatures' tables one after another, in the order xrate asks for them
    values: async (jobText) => {
      const { tables } = await compute(jobText);
      if (!tables) return undefined;
      let n = 0;
      for (const t of tables) n += t.length;
      const out = new Float64Array(n);
      let at = 0;
      for (const t of tables) { out.set(t, at); at += t.length; }
      return out;
    },
  });
}

// What to say about a job the engine declined, for the run's log.
export function skipNote(engine) {
  const skip = engine && engine.lastSkip;
  if (!skip) return undefined;
  const millions = (x) => `${(x / 1e6).toFixed (2)}M`;
  return `This run's ${skip.emissions} emissions over ${skip.nodes} tree nodes come to `
    + `${millions(skip.work)} of work, under the ${millions(skip.minWork)} that makes `
    + `${engine.device} worth the round trip, so xrate is pruning them itself`;
}
