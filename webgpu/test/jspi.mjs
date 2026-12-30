// The in-process emission route in a browser: xrate's WebAssembly build, built
// with JavaScript Promise Integration, hands a run's emission log-likelihoods
// to its JavaScript host and waits for them, without writing a job out and
// being run twice (--js-emissions; doc/WebGPU.md).
//
//   make web && make wasm-jspi && make web && node webgpu/test/jspi.mjs [GRAMMAR ALIGNMENT [XRATE ARGS...]]
//
// The engine here is the prototype's oracle: exact f64 values, so the
// annotation must come out exactly as a run that prunes for itself, with no
// GPU involved. The kernels are checked separately (check.mjs, browser.mjs,
// chain.mjs); what is under test here is the suspend-and-resume itself, which
// no version of Node.js in this container supports, and the runner's choice
// between the two builds.
//
// Needs Playwright with its Chromium (npx playwright install chromium).
import { existsSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join, normalize } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname (fileURLToPath (import.meta.url));
const repo = join (here, '..', '..');
const webDir = join (repo, 'build', 'web');

async function loadPlaywright () {
  try { return await import ('playwright'); } catch { /* fall through */ }
  const require = createRequire (import.meta.url);
  for (const dir of (process.env.NODE_PATH || '').split (':').filter (Boolean))
    try { return require (join (dir, 'playwright')); } catch { /* next */ }
  throw new Error ('Playwright is not installed (npm install -g playwright && npx playwright install chromium)');
}

const argv = process.argv.slice (2);
const first = argv.findIndex ((a) => a.startsWith ('-'));
const [grammarFile = 'grammars/pfold.eg', alignmentFile = 'webgpu/test/data/gappy.stk'] =
  first < 0 ? argv : argv.slice (0, first);
const extra = first < 0 ? [] : argv.slice (first);

for (const file of ['xrate-web.mjs', 'xrate-web-jspi.mjs', 'xrate-web-jspi.wasm', 'xrate-runner.js', 'emissions/oracle.js'])
  if (!existsSync (join (webDir, file)))
    throw new Error (`build/web/${file} is missing: run 'make wasm-jspi' and then 'make web'`);

const files = {
  'alignment.stk': readFileSync (join (repo, alignmentFile), 'utf8'),
  'grammar.eg': readFileSync (join (repo, grammarFile), 'utf8'),
};
const args = ['-g', 'grammar.eg', ...extra, 'alignment.stk'];

const PAGE = `<!doctype html><html><head><meta charset="utf-8"><title>xrate in-process emissions</title></head>
<body><script type="module">
import { XrateRunner } from '/xrate-runner.js';
import { itemsForSignature, prepareJob } from '/emissions/job.js';
import { computeSignature } from '/emissions/oracle.js';
import { emissionTables, packTables } from '/emissions/tables.js';

// The oracle as the engine the runner would otherwise look for a GPU to be:
// exact f64, so what comes back must be what xrate's own pruning computes. It
// answers either way the runner can ask - in the heap (values) or as the
// binary file (tables) - so the same engine serves both routes.
const oracle = (seen) => ({
  device: 'the oracle',
  compute: (text) => {
    const job = prepareJob (text);
    const results = {};
    for (const sig of job.signatures) {
      const items = itemsForSignature (job, sig);
      results[sig.index] = { items, values: computeSignature (job, sig, items) };
    }
    return { job, tables: emissionTables (job, results) };
  },
  values: async function (text) {
    const started = performance.now ();
    const { tables } = this.compute (text);
    let n = 0;
    for (const t of tables) n += t.length;
    const out = new Float64Array (n);
    let at = 0;
    for (const t of tables) { out.set (t, at); at += t.length; }
    seen.calls.push ('values');
    seen.values += n;
    seen.ms += performance.now () - started;
    return out;
  },
  tables: async function (text) {
    const { job, tables } = this.compute (text);
    seen.calls.push ('tables');
    return packTables (job, tables, 8);
  },
});

window.go = async (files, args) => {
  if (typeof WebAssembly.Suspending !== 'function') return { jspi: false };
  const plain = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm' });
  await plain.init ();
  const t0 = performance.now ();
  const pruned = await plain.run ({ args, files });
  const prunedMs = performance.now () - t0;

  // the whole route, as the web front end and the plugin ask for it
  const seen = { calls: [], values: 0, ms: 0 };
  const jspi = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm',
                                  jspiModuleUrl: '/xrate-web-jspi.mjs', jspiWasmUrl: '/xrate-web-jspi.wasm',
                                  engine: oracle (seen) });
  await jspi.init ();
  const log = [];
  const t1 = performance.now ();
  const computed = await jspi.run ({ args, files, emissions: 'gpu', onStderr: (line) => log.push (line) });
  const computedMs = performance.now () - t1;
  const hostMs = seen.ms;   // the runs below add to it, and are not timed

  // a host with no engine at all: xrate prunes for itself and says so
  const alone = await jspi.runOnce ({ args: [...args.slice (0, -1), '--js-emissions', args[args.length - 1]], files });

  // two alignments in one run: each matrix asks the host for itself, which the
  // two-phase route cannot do, since one file holds one job
  const twice = { ...files, 'alignment.stk': files['alignment.stk'] + files['alignment.stk'] };
  const before = seen.calls.length;
  const both = await jspi.run ({ args, files: twice, emissions: 'gpu' });
  const perAlignment = seen.calls.length - before;
  const bothPruned = await plain.run ({ args, files: twice });

  // an engine that declines the job, as one does below its minimum work
  // (MIN_EMISSION_WORK, web/xrate-emissions.js): xrate prunes in process, and
  // the run says how big the job was
  const smallLog = [];
  const choosy = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm',
                                    jspiModuleUrl: '/xrate-web-jspi.mjs', jspiWasmUrl: '/xrate-web-jspi.wasm',
                                    engine: { device: 'a choosy engine', values: async () => undefined,
                                              lastSkip: { emissions: 7, nodes: 5, work: 3e6, minWork: 48e6 } } });
  await choosy.init ();
  const small = await choosy.run ({ args, files, emissions: 'gpu', onStderr: (line) => smallLog.push (line) });

  // and a browser that has JSPI, and an engine, but no JSPI build served: the
  // runner must fall back to the plain build and the two-phase route
  const missingLog = [];
  const missing = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm',
                                     jspiModuleUrl: '/gone/xrate-web-jspi.mjs',
                                     jspiWasmUrl: '/gone/xrate-web-jspi.wasm',
                                     engine: oracle (seen) });
  await missing.init ();
  const fellBack = await missing.run ({ args, files, emissions: 'gpu', onStderr: (line) => missingLog.push (line) });

  const gc = (r) => r.stdout.split ('\\n').filter ((line) => line.startsWith ('#=GC'));
  return { jspi: true, calls: seen.calls, values: seen.values, log, missingLog, prunedMs, computedMs, hostMs,
           perAlignment, inProcess: [jspi.inProcess, missing.inProcess],
           smallLog,
           exit: [pruned.exitCode, computed.exitCode, alone.exitCode, both.exitCode, bothPruned.exitCode,
                  small.exitCode, fellBack.exitCode],
           pruned: gc (pruned), computed: gc (computed), alone: gc (alone),
           both: gc (both), bothPruned: gc (bothPruned), small: gc (small), fellBack: gc (fellBack) };
};
</script></body></html>`;

const { chromium } = await loadPlaywright ();
const browser = await chromium.launch ({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage ();
page.on ('console', (m) => {
  // one 404 is this test's own: the JSPI build it hides to check the fallback
  if (process.env.VERBOSE || (m.type () === 'error' && !/Failed to load resource/.test (m.text ())))
    console.log ('[page]', m.text ());
});
page.on ('pageerror', (e) => console.log ('[page error]', e.message));
await page.route ('http://localhost/**', (route) => {
  const path = new URL (route.request ().url ()).pathname;
  if (path === '/' || path === '/index.html')
    return route.fulfill ({ status: 200, contentType: 'text/html', body: PAGE });
  const file = join (webDir, normalize (path).replace (/^\/+/, ''));
  if (path.startsWith ('/gone/') || !existsSync (file)) return route.fulfill ({ status: 404, body: 'not found' });
  const type = file.endsWith ('.wasm') ? 'application/wasm'
    : /\.m?js$/.test (file) ? 'text/javascript' : 'application/octet-stream';
  return route.fulfill ({ status: 200, contentType: type, body: readFileSync (file) });
});
await page.goto ('http://localhost/');
const result = await page.evaluate (([f, a]) => window.go (f, a), [files, args]);
await browser.close ();

const fail = (why) => { console.log (`FAIL: ${why}`); process.exit (1); };
if (!result.jspi) fail ('this Chromium has no WebAssembly.Suspending, so there is no JSPI to test');
const { calls, values, log, missingLog, smallLog, prunedMs, computedMs, hostMs, perAlignment, inProcess, exit,
        pruned, computed, alone, both, bothPruned, small, fellBack } = result;
const secs = (ms) => `${(ms / 1000).toFixed (2)} s`;
console.log (`${calls.length} call(s) to the engine, for ${values} emission log-likelihoods in all`);
console.log (`pruning on the CPU:   ${secs (prunedMs)}`);
console.log (`waiting for the host: ${secs (computedMs)} (${secs (hostMs)} of it in the engine, which is the oracle`
             + ' on the CPU, so the rest is what the route itself costs)');
if (process.env.VERBOSE) for (const line of [...log, ...smallLog, ...missingLog]) console.log (`  ${line}`);
if (exit.some ((code) => code !== 0)) fail (`xrate exited with ${exit.join (', ')}`);
if (!inProcess[0]) fail ('the runner did not load the JSPI build');
if (calls[0] !== 'values') fail (`the first run asked the engine for '${calls[0]}', not the heap`);
if (!computed.length) fail ('the run wrote no #=GC annotation');
if (!log.some ((line) => /JavaScript computed this run's emission log-likelihoods/.test (line)))
  fail ('xrate did not report using what the host computed');
const differs = (a, b, why) => {
  for (let i = 0; i < Math.max (a.length, b.length); ++i)
    if (a[i] !== b[i]) fail (`${why}\n  pruned:   ${a[i]}\n  computed: ${b[i]}`);
};
differs (pruned, computed, 'the annotation differs');
differs (pruned, alone, 'a host with no engine did not prune for itself');
if (perAlignment !== 2) fail (`two alignments asked the engine ${perAlignment} time(s), not twice`);
differs (bothPruned, both, 'two alignments in one run differ');
differs (pruned, small, 'a job the engine declined was not pruned as usual');
if (!smallLog.some ((line) => /3.00M of work, under the 48.00M/.test (line)))
  fail ('the run did not say how big the job the engine declined was');
if (inProcess[1]) fail ('the runner claimed a JSPI build that is not served');
if (!missingLog.some ((line) => /JSPI build did not load/.test (line)))
  fail ('the runner did not say why it was not waiting in process');
if (!missingLog.some ((line) => /the oracle computed this run's emission log-likelihoods/.test (line)))
  fail ('the fallback did not take the two-phase route');
differs (pruned, fellBack, 'the two-phase fallback differs');
console.log (`${computed.length} annotation row(s) over ${grammarFile}: xrate waits for the host and annotates as`
             + ' pruning does, asks once per alignment, prunes for itself when the host has no engine or declines'
             + " the job as too small, and takes the two-phase route where its JSPI build is not served");
