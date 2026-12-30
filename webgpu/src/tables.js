// Emission tables in the text format that xrate reads
// (ECFG_emission_job::read_tables in src/ecfg/emitjob.cc):
//
//   xrate-emission-tables 1
//   signatures G
//   signature 0 left N+1
//   v v v ...                  (one value per start column; -inf if impossible)
//   signature 1 pair SUBSEQS
//   v v v ...                  (one value per envelope subsequence)
//   ...

import { itemsForSignature } from './job.js';

export function tableLength (job, sig) {
  return sig.kind === 'pair' ? job.envelope.start.length : job.columns + 1;
}

// results: { [sigIndex]: { items, values } } as returned by the engines.
// Returns one Float64Array per signature, -Infinity where nothing was computed.
export function emissionTables (job, results) {
  return job.signatures.map ((sig) => {
    const table = new Float64Array (tableLength (job, sig)).fill (-Infinity);
    const r = results[sig.index];
    const items = r.items || itemsForSignature (job, sig);
    for (let i = 0; i < items.outIndex.length; ++i) table[items.outIndex[i]] = r.values[i];
    return table;
  });
}

// The binary format xrate reads (ECFG_emission_job::read_binary_tables), for
// the many-value jobs that text makes unwieldy. Little-endian, f32 by default
// because that is what the GPU computes in; -Infinity marks an impossible
// emission, which is what xrate's own sentinel becomes in f32.
export function packTables (job, tables, floatBytes = 4) {
  if (floatBytes !== 4 && floatBytes !== 8) throw new Error (`floatBytes must be 4 or 8, not ${floatBytes}`);
  const header = 8 + 4 * (3 + tables.length);
  const values = tables.reduce ((n, t) => n + t.length, 0);
  const buf = new ArrayBuffer (header + values * floatBytes);
  const bytes = new Uint8Array (buf);
  for (let i = 0; i < 7; ++i) bytes[i] = 'xrateET'.charCodeAt (i);   // bytes[7] stays 0
  const view = new DataView (buf);
  view.setUint32 (8, 1, true);                 // version
  view.setUint32 (12, floatBytes, true);
  view.setUint32 (16, tables.length, true);
  tables.forEach ((t, g) => view.setUint32 (20 + 4 * g, t.length, true));
  let at = header;
  for (const t of tables)
    for (let i = 0; i < t.length; ++i, at += floatBytes)
      if (floatBytes === 4) view.setFloat32 (at, t[i], true);
      else view.setFloat64 (at, t[i], true);
  return bytes;
}

export function formatTables (job, tables, digits = 17) {
  const out = ['xrate-emission-tables 1', `signatures ${job.signatures.length}`];
  job.signatures.forEach ((sig, g) => {
    out.push (`signature ${g} ${sig.kind} ${tables[g].length}`);
    const vals = new Array (tables[g].length);
    for (let i = 0; i < vals.length; ++i) {
      const v = tables[g][i];
      vals[i] = v === -Infinity ? '-inf' : Number (v.toPrecision (digits)).toString ();
    }
    out.push (vals.join (' '));
  });
  return out.join ('\n') + '\n';
}
