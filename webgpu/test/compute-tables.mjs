// Computes the emission tables of a job, for xrate to read back
// (the two-phase transport of doc/WebGPU.md):
//
//   xrate ... -emission-job job.json aln.stk                 # phase 1
//   node test/compute-tables.mjs [--backend=oracle|webgpu] job.json tables.txt
//   xrate ... -emission-tables tables.txt aln.stk            # phase 2
//
// --binary writes the binary format instead, which is what a job of any size
// should use: a million values are 4 MB of it against 17 MB of text.
//
// The harness writes jobs too (xrate-emitjob -job).

import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { prepareJob, itemsForSignature } from '../src/job.js';
import { computeSignature } from '../src/oracle.js';
import { emissionTables, formatTables, packTables } from '../src/tables.js';

const here = dirname (fileURLToPath (import.meta.url));
let backend = 'oracle';
let binary = false;
const files = [];
for (const a of process.argv.slice (2)) {
  const m = a.match (/^--backend=(\w+)$/);
  const b = a.match (/^--binary(?:=(4|8))?$/);
  if (m) backend = m[1];
  else if (b) binary = b[1] ? Number (b[1]) : true;
  else files.push (a);
}
if (files.length !== 2) {
  console.error ('usage: node test/compute-tables.mjs [--backend=oracle|webgpu] [--binary[=4|8]] JOB.json TABLES');
  process.exit (2);
}
const job = prepareJob (readFileSync (files[0], 'utf8'));
const t0 = performance.now ();
let results;
if (backend === 'oracle') {
  results = {};
  for (const sig of job.signatures) {
    const items = itemsForSignature (job, sig);
    results[sig.index] = { items, values: computeSignature (job, sig, items) };
  }
} else {
  const webgpu = await import ('webgpu').catch (() => import (join (here, '..', 'node_modules', 'webgpu', 'index.js')));
  Object.assign (globalThis, webgpu.globals);
  const { EmissionGPU } = await import ('../src/gpu.js');
  const engine = await EmissionGPU.create (webgpu.create ([]));
  results = await engine.compute (job);
  engine.destroy ();
}
const secs = (performance.now () - t0) / 1000;
const tables = emissionTables (job, results);
writeFileSync (files[1], binary
  ? packTables (job, tables, binary === true ? (backend === 'oracle' ? 8 : 4) : binary)
  : formatTables (job, tables, backend === 'oracle' ? 17 : 9));
console.log (`${backend}: ${job.signatures.length} tables computed in ${secs.toFixed (2)} s, written to ${files[1]}`);
