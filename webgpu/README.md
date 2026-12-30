# WebGPU emissions for xrate

The engine of the design in [doc/WebGPU.md](../doc/WebGPU.md): computing
xrate's phylogenetic emission log-likelihoods (Felsenstein pruning for every
emitting state and subsequence) on a GPU, from JavaScript, for the
WebAssembly build of xrate and the JBrowse plugin.

xrate describes the work as an **emission job** (`src/ecfg/emitjob.h`): the
alignment's leaf vectors, the tree, each chain's per-branch transition
matrices and root priors, and one **signature** per distinct kind of emission
(which columns it reads, how they map onto chain states, gap handling). A
signature is *left* (reads only the subsequence's start), *right* (only its
end) or *pair* (both); a left or right signature is computed once per column,
a pair signature once per subsequence of the envelope. The engine returns a
table of log-likelihoods per signature, which xrate uses in place of its own
`fill_up`.

The web front end and the JBrowse plugin load `src/` through
`web/xrate-emissions.js`, which asks for a device once per thread and turns
down a software adapter, since that prunes more slowly than xrate's own CPU
path. `XrateRunner.runWithEngine` then runs the two phases below for any job
that asks for `emissions: 'gpu'`, and prunes on the CPU if anything is
missing or fails.

## Layout

| Path | What |
| --- | --- |
| `src/job.js` | Reads an emission job (JSON) into typed arrays; the items (start, end) of each signature. |
| `src/oracle.js` | The reference engine: double precision, on the CPU, a line-by-line transcription of xrate's semantics. |
| `src/shader.js` | Generates the WGSL kernel for a signature shape. |
| `src/gpu.js` | `EmissionGPU`: the WebGPU engine (browser or Node.js). |
| `src/worker.js` | A dedicated Web Worker that owns the GPU device and computes jobs on request. |
| `src/compare.js` | Comparison with xrate's values. |
| `harness/` | `xrate-emitjob`, a C++ program linked with libxrate that writes a job and xrate's own emission values. |
| `test/cases.txt` | The test cases: grammars and alignments chosen to cover every feature of the job. |
| `test/make-jobs.sh` | Writes the jobs and reference values for the test cases. |
| `test/check.mjs` | Checks the oracle, or the WebGPU engine under Node.js, against xrate. |
| `test/browser.mjs` | Checks the WebGPU engine in headless Chromium, on the page and in a Worker. |
| `test/bench.mjs` | Times an engine on a job. |
| `test/compute-tables.mjs`, `src/tables.js` | Computes a job's emission tables and writes them in a format xrate reads (`ECFG_emission_job::read_tables`), text or binary. |
| `test/chain.mjs` | Checks the two-phase route in Chromium: the WebAssembly build writes the job, the kernels compute it, xrate reads the tables back. Needs `make web`. |
| `test/jspi.mjs` | Checks the in-process route in Chromium: the JSPI build suspends, the host answers from the oracle, the run resumes. Needs `make wasm-jspi` and `make web`. |
| `jspi/` | The in-process transport on its own, without xrate: C++ (WebAssembly, with wasm exceptions) waiting for an asynchronous WebGPU computation through JSPI. |

## Running the tests

Build xrate and the harness, then write the test cases (into any directory):

```sh
make -j4                          # at the top of the repository
make -C webgpu/harness            # build/release/xrate-emitjob
webgpu/test/make-jobs.sh /tmp/xrate-cases
```

The oracle needs only Node.js (18 or later):

```sh
cd webgpu
node test/check.mjs /tmp/xrate-cases            # oracle vs xrate, to 1e-9
```

The WebGPU engine under Node.js uses the `webgpu` npm package (Google's Dawn):

```sh
npm install                                     # installs 'webgpu' (optional dependency)
node test/check.mjs --backend=webgpu /tmp/xrate-cases
```

Without a GPU, Dawn can run on SwiftShader, a CPU implementation of Vulkan,
if it is told where SwiftShader's Vulkan driver is, e.g.

```sh
VK_ICD_FILENAMES=/path/to/vk_swiftshader_icd.json node test/check.mjs --backend=webgpu /tmp/xrate-cases
```

(Chromium ships one: `chrome-linux64/vk_swiftshader_icd.json` next to the
`chrome` binary that Playwright installs.)

In a browser (Playwright's Chromium, headless, with `--enable-unsafe-webgpu`;
without a GPU, Chromium uses SwiftShader):

```sh
node test/browser.mjs /tmp/xrate-cases          # main thread and Worker
make web && node test/chain.mjs                # the two-phase route, in Chromium
make wasm-jspi && make web && node test/jspi.mjs   # the in-process route, in Chromium
```

Both route tests take xrate's own arguments after the grammar and the
alignment, so any case can be checked and timed:

```sh
node test/chain.mjs grammars/XDecoder.eg data/xrate/Purine.stock -l 104
node test/jspi.mjs  grammars/XDecoder.eg data/xrate/Purine.stock -l 104
```

Each test prints, per case, the number of emissions compared and whether all
were within tolerance: 1e-9 for the oracle and 2e-3 + 2e-5·|value| nats for
WebGPU (single precision), against xrate's probability-space values
(`Fast_prune`). `VERBOSE=1` prints the largest difference per signature, and
the difference from xrate's default log-space values, which are less exact:
their sums use a lookup table (up to 0.25 nats off on a 58-sequence protein
alignment). The case `unattached` is a known difference, caused by a bug in
xrate (see doc/WebGPU.md).

SwiftShader runs on the CPU: times measured on it say nothing about GPU
speed. Shader compilation dominates the small cases (up to 17 s for Pfold's
73-node tree under Dawn, 3 s in Chromium); pipelines are cached per engine.

## Timing

```sh
xrate-emitjob -g ../grammars/XDecoder.eg -l 120 aln.stk -job big.job.json   # any job
node test/bench.mjs big.job.json --backend=oracle --kind=pair --limit=20000
node test/bench.mjs big.job.json --backend=webgpu --repeat=2
```

## JSPI on its own

```sh
source /path/to/emsdk/emsdk_env.sh
make -C webgpu/jspi                              # build/jspi/hook-demo.{mjs,wasm}
node webgpu/jspi/run.mjs                         # needs Node.js 24 (22 has an older JSPI API)
node webgpu/jspi/run.mjs --browser /tmp/xrate-cases xdecoder   # Chromium, real WebGPU engine
```

## Job format

`xrate-emitjob -job FILE` (C++: `ECFG_emission_job::write_json`) writes:

```
{ "format": "xrate-emission-job", "version": 1,
  "alphabet": { "size": A, "chars": "acgu", "complement": [..] },
  "columns": N, "rows": R,
  "leaf_prob": [R*N*A],          // (row*N + col)*A + sym: P(observed residue | sym), 1 for wildcards
  "gap": [R*N],                  // 1 if the alignment has a gap there
  "tree": { "nodes", "root", "branch_parent", "branch_child", "branch_length",
            "node2row", "unattached_rows" },      // branches in postorder; last is (-1, root)
  "chains": [ { "ecfg_chain", "states", "classes", "word_len",
                "trans": [nodes*S*S],   // per node: P(child state j | parent state i) on its branch
                "prior": [nodes*S] } ], // per node: equilibrium of the node's chain (the clique root's prior)
  "signatures": [ { "chain", "kind": "left"|"right"|"pair",
                    "l_context", "l_emit", "r_emit", "r_context",
                    "mul": [..], "comp": [..],  // per position: chain-state multiplier, complemented?
                    "gaps_ok", "wild_gaps", "states": [ecfg state names] } ],
  "state_signature": [..],       // per grammar state: its signature, or -1
  "envelope": { "max_subseq_len", "start": [..], "len": [..] } }
```

`-ref FILE` writes, per signature, xrate's values: indexed by start (left),
end (right), or envelope subsequence (pair), in log space (`values`) and,
with `-timefp`, in probability space (`values_fast_prune`); `null` where the
signature does not apply, `"-inf"` for impossible emissions.

## Feeding the tables back to xrate

`src/ecfg/emitjob.{h,cc}` reads tables back
(`ECFG_emission_job::read_tables`) and installs them in a DP matrix in place
of xrate's own pruning (`use_tables`). xrate's options `--emission-job FILE`
(write the job and skip the DP) and `--emission-tables FILE` (read tables
instead of pruning) make the two-phase run:

```sh
xrate -g grammars/XDecoder.eg -l 60 aln.stk --emission-job job.json
node webgpu/test/compute-tables.mjs --backend=webgpu --binary job.json tables.bin
xrate -g grammars/XDecoder.eg -l 60 aln.stk --emission-tables tables.bin -wig out.wig
```

Both options describe one DP matrix, so they need one alignment and one
grammar.

There are two table formats, and `read_tables` tells them apart. The binary
one is what a job of any size should use: the million values of a
1,000-column XDecoder run are 4 MB of f32 against 17 MB of text, and parsing
that text costs more than the GPU saves. `--binary[=4|8]` writes it, with 4-
or 8-byte values:

```
char    magic[8]      "xrateET\0"
uint32  version       1
uint32  float_bytes   4 or 8
uint32  signatures    as many as the job has
uint32  length[signatures]
        then the values, the tables one after another, little-endian.
```

An impossible emission travels as a negative infinity, which is what xrate's
own finite sentinel becomes in f32 anyway.

The text format is the readable one:

```
xrate-emission-tables 1
signatures G
signature 0 left N+1
v v v ...          (log-likelihood per start column; -inf where impossible)
signature 1 pair SUBSEQS
v v v ...          (per envelope subsequence, in xrate's order)
...
```

Right signatures are indexed by end column (N+1 values). The values are the
emission log-likelihoods without annotation terms, which xrate adds.
