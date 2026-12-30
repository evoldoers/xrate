// The in-process emission route in a browser: xrate's WebAssembly build, built
// with JavaScript Promise Integration, hands a run's emission log-likelihoods
// to its JavaScript host and waits for them, without writing a job out and
// being run twice (--js-emissions; doc/WebGPU.md).
//
//   make web && make wasm-jspi && make web && node webgpu/test/jspi.mjs [GRAMMAR ALIGNMENT [XRATE ARGS...]]
//
// The host here answers from the engine's oracle: exact f64 values, so the
// annotation must come out exactly as a run that prunes for itself, with no
// GPU involved. The kernels are checked separately (check.mjs, browser.mjs,
// chain.mjs); what is under test here is the suspend-and-resume itself, which
// no version of Node.js in this container supports.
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
import { emissionTables } from '/emissions/tables.js';
window.go = async (files, args) => {
  if (typeof WebAssembly.Suspending !== 'function') return { jspi: false };
  const plain = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm' });
  await plain.init ();
  const t0 = performance.now ();
  const pruned = await plain.run ({ args, files });
  const prunedMs = performance.now () - t0;

  // the oracle as the host's engine: exact, and no GPU in the way
  let calls = 0, values = 0, hostMs = 0;
  const xrateEmissions = async (text) => {
    ++calls;
    const started = performance.now ();
    const job = prepareJob (text);
    const results = {};
    for (const sig of job.signatures) {
      const items = itemsForSignature (job, sig);
      results[sig.index] = { items, values: computeSignature (job, sig, items) };
    }
    const tables = emissionTables (job, results);
    let n = 0;
    for (const t of tables) n += t.length;
    const out = new Float64Array (n);
    let at = 0;
    for (const t of tables) { out.set (t, at); at += t.length; }
    values += n;
    hostMs += performance.now () - started;
    return out;
  };
  const jspi = new XrateRunner ({ moduleUrl: '/xrate-web-jspi.mjs', wasmUrl: '/xrate-web-jspi.wasm' });
  await jspi.init ();
  const log = [];
  const t1 = performance.now ();
  const computed = await jspi.runOnce ({ args: [...args.slice (0, -1), '--js-emissions', args[args.length - 1]],
                                         files, xrateEmissions, onStderr: (line) => log.push (line) });
  const computedMs = performance.now () - t1;
  const timedHostMs = hostMs;   // the runs below add to hostMs, and are not timed

  // and that a host with no engine still runs, pruning for itself
  const alone = await jspi.runOnce ({ args: [...args.slice (0, -1), '--js-emissions', args[args.length - 1]], files });

  // two alignments in one run: each matrix asks the host for itself, which the
  // two-phase route cannot do, since one file holds one job
  const twice = { ...files, 'alignment.stk': files['alignment.stk'] + files['alignment.stk'] };
  const before = calls;
  const both = await jspi.runOnce ({ args: [...args.slice (0, -1), '--js-emissions', args[args.length - 1]],
                                     files: twice, xrateEmissions });
  const bothPruned = await plain.run ({ args, files: twice });

  const gc = (r) => r.stdout.split ('\\n').filter ((line) => line.startsWith ('#=GC'));
  return { jspi: true, calls, values, log, prunedMs, computedMs, hostMs: timedHostMs,
           perAlignment: calls - before,
           exit: [pruned.exitCode, computed.exitCode, alone.exitCode, both.exitCode, bothPruned.exitCode],
           pruned: gc (pruned), computed: gc (computed), alone: gc (alone),
           both: gc (both), bothPruned: gc (bothPruned) };
};
</script></body></html>`;

const { chromium } = await loadPlaywright ();
const browser = await chromium.launch ({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-unsafe-swiftshader'] });
const page = await browser.newPage ();
page.on ('console', (m) => { if (m.type () === 'error' || process.env.VERBOSE) console.log ('[page]', m.text ()); });
page.on ('pageerror', (e) => console.log ('[page error]', e.message));
await page.route ('http://localhost/**', (route) => {
  const path = new URL (route.request ().url ()).pathname;
  if (path === '/' || path === '/index.html')
    return route.fulfill ({ status: 200, contentType: 'text/html', body: PAGE });
  const file = join (webDir, normalize (path).replace (/^\/+/, ''));
  if (!existsSync (file)) return route.fulfill ({ status: 404, body: 'not found' });
  const type = file.endsWith ('.wasm') ? 'application/wasm'
    : /\.m?js$/.test (file) ? 'text/javascript' : 'application/octet-stream';
  return route.fulfill ({ status: 200, contentType: type, body: readFileSync (file) });
});
await page.goto ('http://localhost/');
const result = await page.evaluate (([f, a]) => window.go (f, a), [files, args]);
await browser.close ();

const fail = (why) => { console.log (`FAIL: ${why}`); process.exit (1); };
if (!result.jspi) fail ("this Chromium has no WebAssembly.Suspending, so there is no JSPI to test");
const { calls, values, log, prunedMs, computedMs, hostMs, perAlignment, exit, pruned, computed, alone,
        both, bothPruned } = result;
const secs = (ms) => `${(ms / 1000).toFixed (2)} s`;
console.log (`${calls} call(s) to the host over ${exit.length - 1} run(s), for ${values} emission log-likelihoods in all`);
console.log (`pruning on the CPU:   ${secs (prunedMs)}`);
console.log (`waiting for the host: ${secs (computedMs)} (${secs (hostMs)} of it in the host, which is the oracle`
             + ` on the CPU, so the rest is what the route itself costs)`);
if (process.env.VERBOSE) for (const line of log) console.log (`  ${line}`);
if (exit.some ((code) => code !== 0)) fail (`xrate exited with ${exit.join (', ')}`);
if (!calls) fail ('xrate never asked the host for its emissions');
if (!computed.length) fail ('the run wrote no #=GC annotation');
if (!log.some ((line) => /JavaScript computed this run's emission log-likelihoods/.test (line)))
  fail ('xrate did not report using what the host computed');
for (let i = 0; i < Math.max (pruned.length, computed.length); ++i)
  if (pruned[i] !== computed[i])
    fail (`the annotation differs\n  pruned:   ${pruned[i]}\n  computed: ${computed[i]}`);
for (let i = 0; i < Math.max (pruned.length, alone.length); ++i)
  if (pruned[i] !== alone[i])
    fail (`a host with no engine did not prune for itself\n  pruned: ${pruned[i]}\n  alone:  ${alone[i]}`);
if (perAlignment !== 2) fail (`two alignments asked the host ${perAlignment} time(s), not twice`);
for (let i = 0; i < Math.max (both.length, bothPruned.length); ++i)
  if (both[i] !== bothPruned[i])
    fail (`two alignments in one run differ\n  pruned:   ${bothPruned[i]}\n  computed: ${both[i]}`);
console.log (`${computed.length} annotation row(s) over ${grammarFile}: xrate waits for the host and annotates as pruning does,`
             + ' asks once per alignment, and prunes for itself when the host has no engine');
