// The whole GPU emission route in a browser: xrate's WebAssembly build
// describes a run's emission log-likelihoods as a job, the WGSL kernels compute
// them, and xrate reads the binary tables back in place of pruning. The
// annotation must come out exactly as a run that prunes for itself.
//
//   make web && node webgpu/test/chain.mjs [GRAMMAR ALIGNMENT]
//
// It serves build/web/, which holds the WebAssembly program, xrate-runner.js,
// xrate-emissions.js and the engine in emissions/. The kernels here run on
// whatever adapter Chromium offers, software included; xrate-emissions.js turns
// a software adapter down in earnest use, since it prunes more slowly than
// xrate's own CPU path, so this test builds the device itself.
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

const [grammarFile = 'grammars/pfold.eg', alignmentFile = 'webgpu/test/data/gappy.stk'] = process.argv.slice (2);
for (const file of ['xrate-web.mjs', 'xrate-web.wasm', 'xrate-runner.js', 'xrate-emissions.js', 'emissions/gpu.js'])
  if (!existsSync (join (webDir, file)))
    throw new Error (`build/web/${file} is missing: run 'make web' first`);

const files = {
  'alignment.stk': readFileSync (join (repo, alignmentFile), 'utf8'),
  'grammar.eg': readFileSync (join (repo, grammarFile), 'utf8'),
};
const args = ['-g', 'grammar.eg', 'alignment.stk'];

const PAGE = `<!doctype html><html><head><meta charset="utf-8"><title>xrate emission route</title></head>
<body><script type="module">
import { XrateRunner } from '/xrate-runner.js';
import { prepareJob } from '/emissions/job.js';
import { EmissionGPU } from '/emissions/gpu.js';
import { emissionTables, packTables } from '/emissions/tables.js';
window.go = async (files, args) => {
  const runner = new XrateRunner ({ moduleUrl: '/xrate-web.mjs', wasmUrl: '/xrate-web.wasm' });
  const pruned = await runner.run ({ args, files });
  const device = await EmissionGPU.create (navigator.gpu);
  const engine = { device: 'the kernels', tables: async (text) => {
    const job = prepareJob (text);
    return packTables (job, emissionTables (job, await device.compute (job)), 4);
  } };
  const log = [];
  const computed = await runner.runWithEngine ({ args, files, onStderr: (line) => log.push (line) }, engine);
  const gc = (r) => r.stdout.split ('\\n').filter ((line) => line.startsWith ('#=GC'));
  return { adapter: device.adapterInfo, exit: [pruned.exitCode, computed.exitCode],
           pruned: gc (pruned), computed: gc (computed), log };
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

const { adapter, exit, pruned, computed, log } = result;
const name = [adapter.vendor, adapter.architecture, adapter.device, adapter.description].filter (Boolean).join (' ');
console.log (`adapter: ${name || 'unnamed'}${adapter.isFallbackAdapter ? ' (fallback)' : ''}`);
if (process.env.VERBOSE) for (const line of log) console.log (`  ${line}`);
const fail = (why) => { console.log (`FAIL: ${why}`); process.exit (1); };
if (exit.some ((code) => code !== 0)) fail (`xrate exited with ${exit.join (' and ')}`);
if (!computed.length) fail ('the run wrote no #=GC annotation');
if (!log.some ((line) => /computed this run's emission log-likelihoods/.test (line)))
  fail ('the engine was not used');
for (let i = 0; i < Math.max (pruned.length, computed.length); ++i)
  if (pruned[i] !== computed[i])
    fail (`the annotation differs\n  pruned:   ${pruned[i]}\n  computed: ${computed[i]}`);
console.log (`${computed.length} annotation row(s) over ${grammarFile}: the kernels annotate as pruning does`);
