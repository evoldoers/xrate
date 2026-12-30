# WebGPU emissions for xrate

This is a design for computing xrate's phylogenetic emission likelihoods on a
GPU from the WebAssembly build: in web pages, in the
[JBrowse plugin](../jbrowse/packages/plugin-xrate/README.md), and under
Node.js. A working prototype is in [`webgpu/`](../webgpu/README.md). xrate
itself does not use it yet: the C++ hook is proposed in
[C++ integration](#c-integration) below.

## Summary

- **Where the time goes.** xrate prunes once per distinct emission, not
  once per (subsequence, emitting state) pair: `ECFG_emit_loglike_table`
  stores a left or right signature's value once per column and shares the
  entries of states with the same signature, so XDecoder's 53 states need 24
  signatures, 15 by column and 9 by subsequence. What is left is dominated
  by the pair signatures, which do need one pruning per (i, j) in the
  envelope. Those are what is left, and they are nearly all of an annotation
  run: 72% of it on 8 sequences, 91% on 37 and 96% on 100, over 1,000
  columns at `-l 120` (see [Measurements](#measurements)). The DP that
  remains takes 1.6 to 2.8 seconds whatever the number of rows, as a DP over
  subsequences and states should. A GPU takes the emissions away, so its
  ceiling on those three cases is 3.6×, 11.6× and 27×.
- **What to build.** Put emissions behind a small interface. xrate describes
  the work as an *emission job*: leaf vectors, tree, per-branch transition
  matrices, and one *signature* per distinct kind of emission. An engine
  returns one table per signature, and xrate copies the tables into its DP
  matrix, the way it already does for BEAGLE. The engine is a WGSL kernel
  written for xrate and kept in this repository. Recommendation: **vendor it
  in dart; don't depend on subby.** subby is the reference for the method,
  not for the code (see [Options](#options)).
- **In place.** The job, the tables and the in-process hook are in C++
  (`src/ecfg/emitjob.{h,cc}`, `ECFG_main::prepare_emissions`), reached by
  `--emission-job`, `--emission-tables` and `--js-emissions`. There is a
  double-precision JavaScript oracle and a WebGPU engine that runs in
  Node.js and in browsers, on the main thread or in a Worker, and the web
  front end and the JBrowse plugin ask for it on every annotation run.
- **Correctness.**
  - The oracle matches xrate's probability-space emissions to 1.7e-13 on 27
    test grammars and alignments.
  - The f32 WebGPU kernel matches to within 1.2e-4 nats. That is closer to
    the exact values than xrate's default log-space arithmetic, which is off
    by up to 0.25 nats.
  - End to end, xrate fed the oracle's tables produces the same annotation
    as `xrate -fp`. Fed the WebGPU tables, it agrees except where two parses
    tie (see [Precision](#precision)).
- **Speed.** There is no GPU here: every WebGPU number below comes from
  SwiftShader, a CPU implementation, and only tests correctness. By
  arithmetic, a 10 kb XDecoder run at `-l 120` needs about 80 GFLOP of
  emissions. That should take from a fraction of a second to about a second,
  even on an integrated laptop GPU, against about 6 minutes for xrate's
  current CPU emissions.
- **What else is slow.** Once emissions cost nothing, the DP becomes the
  bottleneck: 79 s at 2,000 columns and `-l 120`. Three small fixes outside
  the emission code (an O(N²·L) loop in the envelope, bifurcation lists
  rebuilt for every state in Outside, and wiggle weights evaluated per cell)
  cut that to 14 s with byte-identical output (patch tested, not
  committed). One of those loops also makes today's xrate quadratic in
  length: XDecoder on 10 kb at `-l 120` projects to about 38 minutes now,
  about 8 minutes with the DP fixes alone, about 3 minutes with per-signature
  CPU emissions as well, and about 70 s plus GPU time with GPU emissions.
  Memory is unchanged at about 0.15 MB per column plus 340 MB, so long
  genomes still need windows in a browser.

## What xrate computes per emission

For emitting state `s` and envelope subsequence `[i, j)`,
`ECFG_EM_matrix::fill_up` computes the following:

1. **Leaf vectors.** The state reads `l_context + l_emit` columns from `i`
   and `r_emit + r_context` columns ending at `j`. For each alignment row
   that is a tree node, the chain-state likelihood vector is a Kronecker
   product over those positions. The state index is
   `Σ mul[p]·(comp[p] ? complement(c) : c)`, the per-position probabilities
   come from the alignment (ambiguity codes give partial vectors), and the
   vector is replicated across hidden classes (`ECFG_state_info::init_row`).
2. **Gaps.**
   - With `gaps-ok` (the default), a node whose emitted columns are all
     gapped drops out of the tree. Partly gapped columns are wildcards
     unless the grammar says `strict-gaps`, in which case the emission is
     impossible (−∞).
   - With `no-gaps`, any gap is −∞.
   - Gapped or out-of-range *context* columns are wildcards.
   - Nodes that are left out are pruned, along with lineages that lead only
     to them. What remains must be one connected subtree (a *clique*). Its
     root takes its prior from that node's chain (`lineage_matrix`), which
     matters for hybrid and non-stationary chains.
3. **Pruning** over that subtree. Each branch uses its own transition
   matrix: hybrid chains give different chains on different lineages, and
   branch lengths are rounded to the chain's time resolution. The default is
   log space (`Column_matrix`, which sums with a lookup table); `-fp`
   selects probability space (`Fast_prune`).
4. **Context conditioning.** If the state has context columns, the result
   is joint − marginal, where the marginal treats the emitted columns as
   wildcards. If the marginal is impossible, nothing is subtracted.
5. **Unattached rows**, i.e. alignment rows not in the tree. Each adds
   log Σ_x π_root(x)·leaf(x).
6. **Annotation terms** for `#=GC` tracks the grammar conditions on
   (`calc_annot_emit_ll`). These are cheap and stay on the CPU.

Each state's emission depends only on its **signature**: its chain,
`l_context`, `l_emit`, `r_emit`, `r_context`, `mul`, `comp`, `gaps_ok` and
`wild_gaps`. A signature is *left* if it reads only columns anchored at `i`,
*right* if it reads only columns anchored at `j`, and *pair* if it reads
both. A left or right signature needs N+1 values and a pair signature one
value per envelope subsequence. For XDecoder that is 24 signatures for 33
emitting states: 15 left signatures with 4 states each, and 9 pair
signatures with 16 states, each shared by two grammar states.

## What subby offers, and what xrate needs beyond it

[subby](https://github.com/ihh/subby) computes per-column log-likelihoods,
expected substitution counts, dwell times and root or branch posteriors. It
has four implementations: a Python oracle (the test reference), JAX (for
training), WebGPU (for browsers) and Rust/WASM (a fallback). Its WebGPU
pruning runs one thread per column, with one dispatch per branch (R−1 in
sequence). It keeps partial vectors for every node and column in one
global buffer of R·C·A floats, and rescales each node in f32, accumulating
the log of the scale.

| xrate needs | subby | Gap |
| --- | --- | --- |
| Per-column pruning | Yes | — |
| Per-branch matrices from any chain: reversible, irreversible, parametric, rounded branch lengths | Matrices come from one model's eigendecomposition and branch lengths | Accept the transition matrices themselves (xrate already exponentiates them) |
| Different chains on different branches (hybrid chains) | One model per call | Per-branch matrices from different chains |
| Pair emissions over (i, j) and words with complement | Single columns, plus contiguous k-mers as tokens | Arbitrary column tuples, Kronecker leaf vectors with complement |
| Ambiguity codes / arbitrary leaf vectors | Tokens; custom leaf vectors in the oracle and JAX only (not WebGPU) | Arbitrary leaf vectors in WebGPU |
| Gap semantics: subtree drop-out with the clique root's own prior, strict gaps, no gaps | A gap is an all-ones vector | Same as `gaps-ok` only for one stationary chain; strict, no-gaps and hybrid priors are missing |
| Hidden classes | Rate-class mixtures, in separate passes | xrate's classes are chain states (class × symbol); the leaf vectors only need replicating |
| Context conditioning | — | A second pass and a subtraction |
| Unattached rows | — | Cheap; CPU |
| Many small signatures per run | One model per sequence of dispatches | Batch several chains in one dispatch |
| Output per subsequence | Per column | Tables per signature |
| Memory for N·L items | R·C·A global floats | 10.8M pair items × 15 nodes × 16 states × 4 B = 10 GB, so the partials must stay in workgroup memory or be chunked |
| Expected counts for training (`fill_down`) | Yes (eigensubstitution accumulation) | Not needed for annotation; the reference design for GPU training later |

subby's WebGPU code also creates two buffers (uniforms and a matrix copy) for
every branch of every call and never destroys them. That is harmless for one
call and a leak for thousands.

## Options

**(a) Call subby's WebGPU kernels from JavaScript.** Each pair (i, j) would
become a pseudo-column of 16-state tokens, giving 10.8M pseudo-columns at
10 kb. That needs everything in the "Gap" column above: arbitrary leaf
vectors on WebGPU, direct per-branch matrices, gap semantics and a
chunked, workgroup-resident layout (its R·C·A buffer would be 10 GB). In
practice it means rewriting subby's pruning kernel, through a repository
this project can't change. **Rejected.**

**(b) subby's Rust/WASM as the CPU fallback.** It has the same semantic gaps
as (a). And the CPU fallback already exists: xrate's own `fill_up`, which
gets cheaper once emissions are computed per signature (milestone 0 below).
**Rejected.**

**(c) An xrate-specific WebGPU kernel, vendored in dart.** **Chosen and
prototyped.** It is about 350 lines of WGSL generator and 190 lines of host
code (`webgpu/src/shader.js`, `gpu.js`), plus a 125-line oracle that
transcribes xrate's semantics line by line. Every semantic point above is
implemented and tested against xrate itself.

**(d) Don't bother.** Not recommended, but most of the CPU-side gain is
available without a GPU (milestones 0 and 1). Emissions are about half of an
XDecoder run, and the other half has easy fixes. A CPU-only xrate with
those fixes and per-signature emissions should be about 4–5× faster on
XDecoder at 2,000 columns and `-l 120` (an estimate: 14 s measured for the
DP, plus 2.2M pair emissions at 8.9 µs), and much more on longer
alignments. A GPU then takes the remaining emission time to nearly zero, a
further 2–3×. It is worth adding for pair grammars (RNA structure,
XDecoder) on long alignments.

### Vendor a specialized copy, or depend on subby?

**Vendor.** Depending on subby would mean:

- getting the changes above into subby: direct matrices, WebGPU leaf
  vectors, column tuples, gap modes, batching, workgroup-resident partials,
  buffer cleanup;
- tracking subby's releases from xrate's web build;
- shipping subby's eigen and counts machinery, which annotation doesn't
  use.

The vendored kernel is small, has one job, and is tested against xrate,
which is the ground truth. What to keep from subby is its method:

- an exact oracle in a simple language;
- golden-file tests shared across backends;
- f32 with per-node rescaling and a log-scale accumulator.

If GPU *training* is ever wanted, subby's eigensubstitution counts are the
algorithm to port for `fill_down`. Even then a vendored kernel with xrate's
data layout is probably simpler than adapting subby's API. If the user
prefers a shared library, the list above is the change request for subby.

## Is the DP itself GPU-friendly?

Partly, but it isn't worth doing yet.

- **Banded part.** At `-l L` the envelope holds every subsequence of length
  ≤ L. These can be filled in L wavefronts, one per length, each with N
  independent cells. Each cell costs O(states × incoming transitions) plus
  O(len) bifurcation splits.
- **Prefixes and suffixes.** xrate's envelope also holds every prefix and
  suffix, so that the top-level rules can span the alignment. A prefix
  `[0, j)` bifurcates into `[0, k) + [k, j)`, with `[k, j)` banded, and so
  depends on shorter prefixes. That is a sequential chain of N steps of
  O(L·rules) each. A GPU would need N dependent dispatches (or a persistent
  kernel), and Outside has the same structure in reverse.
- **CYK traceback, Outside, posterior wiggles and GFF output** all use the
  same matrices and would have to move too, or the matrices would have to be
  copied back.

In the measurements, the DP itself is no longer the cost once emissions are
precomputed. CYK and Inside take a few seconds at 2,000 columns. The rest
was the envelope loops, Outside's per-state bifurcation lists and the
wiggle output, which needed algorithmic fixes, not a GPU (see
[Measurements](#measurements)). Porting a generic ECFG DP to WGSL is a
large project with small returns. Leave the DP on the CPU.

## Architecture

```
 xrate (C++/wasm)                       engine (JavaScript)
 ────────────────                       ───────────────────
 build envelope, DP matrix
 ECFG_emission_job job (matrix)   ──►   prepareJob(job)
   leaf vectors, tree, matrices,         group signatures by shape
   signatures, envelope                  one WGSL kernel per shape
                                         dispatch: items × chains
                                  ◄──   tables: per signature,
 job.use_tables (matrix, tables)          by start | end | subseq
   (adds annotation terms)
 CYK / Inside / Outside on the CPU
```

### Data layout

The job (`ECFG_emission_job`, written as JSON by `write_json`; format in
[webgpu/README.md](../webgpu/README.md#job-format)) contains:

- `leaf_prob[(row·N + col)·A + sym]` and `gap[row·N + col]`: the alignment
  as xrate sees it (`Aligned_score_profile`), from which the engine builds
  word leaf vectors.
- The tree as a postorder branch list, plus `node2row` and the unattached
  rows.
- Per chain: `trans[(node·S + i)·S + j]`, the transition matrix on the
  branch above each node (`exp` of xrate's own `timepoint_data(t).M`), and
  `prior[node·S + i]`, the node's prior should it be the root of the clique.
  The engine therefore needs no matrix exponentials, and irreversible,
  parametric and hybrid chains are all handled the same way.
- Per signature: chain, kind, the four column counts, `mul`, `comp`,
  `gaps_ok`, `wild_gaps`, states. `state_signature[state]` maps grammar
  states to signatures.
- The envelope's subsequences, in xrate's order.

The GPU gets:

| Binding | Buffer |
| --- | --- |
| 0 | uniform `{ nItems, nMembers, wildEmit, failValue }` |
| 1 | `leafProb` f32 `[R·N·A]` |
| 2 | `gap` u32 `[R·N]` |
| 3, 4 | all chains' `trans` and `prior`, concatenated, f32 |
| 5 | items: `vec2<i32>` (start, end) |
| 6 | members: `vec2<u32>` (offsets into trans and prior), one per signature sharing the kernel |
| 7 | results, f32 `[members × items]` (log-likelihoods) |

The kernel is specialized by text substitution. The tree, the alphabet and
the signature's shape (S, column positions, `mul`, `comp`, gap mode) become
constants, and the matrices stay data. That way the 15 left signatures of
XDecoder share one kernel and one dispatch, and so do its 9 pair
signatures. Each 64-invocation workgroup computes 64/T items, with T =
nextPow2(S) lanes per item (at most 64; lanes loop over larger state
spaces). Partial vectors live in workgroup memory, in slots allocated along
the postorder, so nothing per node goes to global memory. Each branch takes
two barriers:

1. write the child's leaf vector and find the child's maximum;
2. multiply the rescaled child message into the parent.

The scales are powers of two summed in log space. A pre-pass works out
which nodes drop out for each item. It is skipped when the tree is plain
(every leaf has a row and no internal node does) and gaps are wildcards,
because then every node always takes part.

Context signatures take two passes, the marginal (`wildEmit = 1`) and the
joint, and the host subtracts them. Unattached rows are added on the host.

Workgroup memory per workgroup is (slots + 1) × 64/T × S × 4 bytes. That is
well under the portable 16 KB for the grammars tested, the largest being
Pfold's 73-node tree and 64-state codon chains. Chains with several hundred
states would need a variant that keeps the partials in global memory.

## C++ integration

### The job, and copying tables in

`src/ecfg/emitjob.h` declares:

```cpp
struct ECFG_emission_job {
  ECFG_emission_job (const ECFG_EM_matrix& matrix);   // after the matrix is constructed
  void write_json (ostream& out) const;
  int table_length (int sig) const;   // N+1 (left, right) or env.subseqs() (pair)
  bool read_tables (istream& in, vector<vector<Loge> >& tables, sstring& error) const;
  void use_tables (ECFG_EM_matrix& matrix, const vector<vector<Loge> >& tables) const;
  ...
};
```

`use_tables` builds an `Emit_loglike_matrix` (subsequences × states). Each
emitting state reads its signature's table by start, end or subsequence
index, and gets −∞ if the subsequence is shorter than the emission.
`use_tables` then calls the existing `use_precomputed_phyloemit`, which
installs the matrix, clears `fill_up_flag` and adds the annotation terms.
That is the same path `compute_phylo_likelihoods_with_beagle` takes, so
ecfgdp needs no changes.

`read_tables` reads either of two formats, telling them apart by the second
one's `xrateET` magic:

- **Text**, `xrate-emission-tables 1`: a header per signature and its values
  as words, `-inf` for an impossible emission. Readable, and what a small job
  should use.
- **Binary**: version, 4 or 8 bytes a value, the signature lengths, then the
  values little-endian, with a negative infinity for an impossible emission
  (which is what xrate's finite sentinel becomes in f32 anyway). A job of any
  size wants this: the million values of a 1,000-column XDecoder run are 4 MB
  of f32 against 17 MB of text, and parsing that text costs more than the GPU
  saves. `webgpu/test/compute-tables.mjs --binary` writes it.

### The call site

`ecfgmain.cc` adds two options and one method:

```cpp
opts.add ("ej -emission-job", emission_job_filename, "...write the job and skip the DP", false);
opts.add ("et -emission-tables", emission_tables_filename, "...read tables instead of pruning", false);

bool ECFG_main::prepare_emissions (ECFG_EM_matrix& matrix);   // false: job written, skip the DP
```

`prepare_emissions` is called in `annotate_alignments` right after each of
the two places where `compute_phylo_likelihoods_with_beagle()` may be
called: after the `ECFG_CYK_matrix` is built, and after the Inside-only
`ECFG_inside_matrix` is built. In both places it runs before `fill()`.
The CYK emissions are already handed on to Inside-Outside with
`use_precomputed`, so one table read serves all three algorithms. The
options require exactly one alignment and one grammar.

### Next: the in-process hook for WebAssembly

For the browser, the job should go to the GPU without being written out as
JSON:

```cpp
#ifdef __EMSCRIPTEN__
// JavaScript reads the job's arrays straight from the wasm heap, runs the
// engine, writes each table into the buffers C++ allocated, and resolves.
EM_ASYNC_JS(int, xrate_js_emissions,
            (const char* meta_json, int meta_len,      // everything except the big arrays
             const double* leaf_prob, const int* gap,  // R·N·A, R·N
             const int* subseq_start, const int* subseq_len, int subseqs,
             double* const* tables, const int* table_lengths), { ... });
#endif

bool ECFG_emission_job::compute_in_js (vector<vector<Loge> >& tables) const;   // false: no GPU
```

A `-webgpu` option would call `compute_in_js` from `prepare_emissions`, and
fall back to `fill_up` (by returning without tables) when it fails. Inside
`EM_ASYNC_JS`, the heap views must be re-read after each `await`, because
memory can grow. The demonstration does this.

For **training**, the E-step (`ECFG_trainer` via
`ECFG_inside_outside_matrix`) needs emissions for each new set of
parameters, so `prepare_emissions` would be called on every iteration's
matrix. That works with the in-process transport but not with the
two-phase one. Only the Inside half of the E-step gets faster, though. The
Outside pass accumulates expected substitution counts with `fill_down`,
which prunes and peels each (subsequence, state) again on the CPU. Speeding
that up needs a GPU `fill_down` (milestone 5).

## Getting emissions from WebAssembly to the GPU

WebGPU is asynchronous. xrate's C++ is synchronous and runs inside
`callMain`. Four transports were considered:

1. **Two phases through the filesystem. In place.** Run xrate with
   `--emission-job job.json` (parse, build the envelope, write the job, skip
   the DP). Compute the tables in JavaScript. Run xrate again with
   `--emission-tables`. `XrateRunner.runWithEngine` does this
   (`web/xrate-runner.js`), for a job that asks for `emissions: 'gpu'`.
   - It needs no build change, and works wherever WebGPU does.
   - It parses the grammar twice (1.4 s for XDecoder natively).
   - It serves annotation only, not training.
   - The job is bulky JSON (2.8 MB at 2,000 columns with `-l 120`); the
     tables come back in the binary format above.

   Tested end to end natively and through the WebAssembly build (see
   [Testing](#testing)).
2. **JSPI (JavaScript Promise Integration), in process. In place.** Built
   with `-sJSPI`, xrate's `main` can `await` a JavaScript promise through
   `EM_ASYNC_JS`, which is compatible with `-fwasm-exceptions`, xrate's
   exception model. `--js-emissions` hands the job to
   `Module.xrateEmissions(json, count)` and waits for one f64 per value,
   straight into the heap (`ECFG_emission_job::compute_in_js`). One parse,
   one envelope, no files.
   - `make wasm-jspi` builds `bin/xrate-web-jspi.{mjs,wasm}`. It is a build
     variant of its own, since every object needs `-DXRATE_JSPI`, and it
     comes out 0.2% larger than the plain build.
   - `XrateRunner` loads it in place of the plain build when
     `WebAssembly.Suspending` is a function and there is an engine worth
     waiting for, and awaits `callMain`, which then returns a promise. No
     other browser downloads it, and a deployment that does not serve it
     leaves the plain build and the two-phase route, with a line in the log
     saying so.
   - Each matrix asks for itself, so a run over several alignments is served
     too, which the two-phase route refuses.
   - A host with no `Module.xrateEmissions`, and every build without JSPI,
     prunes for itself and says so. So the plain build and the two-phase
     route stay the fallback, and `--js-emissions` is safe to pass anywhere.
   - It serves annotation. Training would need the same hook where
     branch-length EM and the M-step build their own matrices.
   - JSPI needs Chromium 137 or later. Node.js 24 has it; Node.js 22 has
     only the older API, so `webgpu/test/jspi.mjs` drives Chromium.
3. **Asyncify. Possible fallback for browsers without JSPI.** Emscripten
   warns that Asyncify "is not compatible with `-fwasm-exceptions`", and
   that code mixing the two may not compile. Even so, the harness (all of
   libxrate, with an `await` inside `main`'s `try` block) built and ran
   correctly with `-sASYNCIFY -fwasm-exceptions`, and wrote the same job.
   The costs:
   - the wasm grew from 1.56 to 2.66 MB (+71%);
   - the CPU code got about 30% slower (Fast_prune 28 µs against 22 µs per
     pair emission; 3.9 s against 2.8 s in total);
   - `callMain` returns before the run finishes.

   The same harness built with `-sJSPI` was unchanged in size (+0.06%) and
   speed. Only consider Asyncify if JSPI is missing where it matters, and
   test it on the real hook first.
4. **SharedArrayBuffer and `Atomics.wait`. Rejected as the default.** The
   xrate worker would block until a GPU worker fills shared memory. That
   needs cross-origin isolation (COOP/COEP), which few JBrowse deployments
   have (see [jbrowse/DESIGN.md](../jbrowse/DESIGN.md)).

## JBrowse plugin integration

The plugin runs xrate in a pool of Web Workers, one per window of a long
alignment (`navigator.hardwareConcurrency − 1` of them).

- **Where the GPU device lives.** `webgpu/src/worker.js` is a dedicated GPU
  worker. It owns one device and computes jobs posted to it, transferring
  the result arrays back; it is tested in Chromium. There are two ways to
  connect it:
  1. *One device per xrate worker* (simplest): each worker creates its own
     `EmissionGPU` (WebGPU works in dedicated workers). It costs a pipeline
     compile per worker and some GPU memory each.
  2. *One shared GPU worker*: xrate workers send jobs over `MessageChannel`
     ports and get tables back. The GPU is one device anyway, so this
     serializes nothing that wasn't already serial, and compiles kernels
     once.

  Start with (1) and measure.
- **With the two-phase transport**, `XrateRunner.runWithEngine` runs both
  phases in the xrate worker that holds the window, computing the tables
  between them with that worker's own device. Approach (1), then: the device
  is created once per worker, on first use, and the answer is remembered, so a
  thread without a GPU looks once. With JSPI it is a single run per window.
- **What asks for it.** A job carries `emissions: 'gpu'`. The track adapter
  (`xrateJob`) always sets it, and `AnalysisContext.xrate` sets it for a run
  that is neither training nor over several alignments, which is what
  `--emission-job` takes. Everything else prunes on the CPU.
- **Windows.** GPU emissions remove most of the time cost of larger
  windows, but not the memory cost (see below), so windowing stays. For a
  COVID genome (30 kb) it is required.
- **Analysis framework.** An analysis declares that it can use precomputed
  emissions. The runner decides per run (GPU available? JSPI? training?)
  and records which engine was used, so that results can say so.

## Fallbacks

- If there is no WebGPU, no adapter, or the adapter is a fallback
  (`adapter.isFallbackAdapter`, or `info.architecture === 'swiftshader'`),
  use xrate's own CPU emissions. SwiftShader is slower than xrate's CPU path
  (12–19 µs per pair emission on 4 threads, against 8.9 µs native on one
  thread with `-fp`).
- If a device is lost or a dispatch fails, rerun that window on the CPU.
- If the browser has no JSPI, use the two-phase transport for annotation
  and the CPU for training.

## Precision

The kernel works in f32 and rescales each node by a power of two, so
underflow is not an issue. Against exact (double, probability-space)
values, the largest errors in the test set are:

| Case | Max error (nats) |
| --- | --- |
| XDecoder | 1.2e-4 |
| Protein, 58 sequences | 6.1e-5 |
| Pfold on 37 sequences | 4.4e-5 |
| Codons | 3e-6 |

xrate's *default* log-space emissions are much less exact, because
`NatsPSum` uses a lookup table: up to 0.04 nats on XDecoder (8 sequences),
0.13 on Pfold (37) and 0.25 on the protein case (58). With exact
emissions, XDecoder's CYK parse differs from the default in 25 and 27 of
200 columns of its `#=GC` lines.

f32 can break near-ties in CYK differently. The codon preset on
`tests/data/tree.stk` has two parses with the same score to 0.001 bits, and
the WebGPU tables pick the other one. Posterior-based outputs (wiggles,
`--postprob`) don't have this problem: their differences were at most 1.3e-9.

## Testing

All of the following run here, without a GPU:

- **xrate as reference.** `webgpu/harness/xrate-emitjob` (C++, linked with
  libxrate, native or wasm) writes a job and xrate's own `fill_up` values for
  every signature and item, in log space and with `Fast_prune`. It also
  spot-checks that left and right signatures really don't depend on the
  other end.
  - `webgpu/test/cases.txt` lists 27 cases. Between them they cover:
    - 4, 8, 16, 20 and 64 chain states, and hidden classes;
    - irreversible, hybrid and parametric chains;
    - context (dinucleotide and CpG) and complement;
    - left, right and pair signatures, and a fold envelope;
    - all three gap modes, ambiguity codes, internal-node rows, all-gap
      columns and unattached rows.
  - The wasm build of the harness writes the same jobs, apart from
    relative differences of up to 6e-6 in a few matrix entries (a different
    libm), and its reference passes the oracle.
- **Oracle** (`node test/check.mjs`): matches xrate's `Fast_prune` values
  to 1e-9 (actually ≤ 1.7e-13) on all 27 cases.
- **WebGPU under Node.js** (`--backend=webgpu`, Dawn on SwiftShader) and
  **in Chromium** (`test/browser.mjs`, on the main thread and in a Worker):
  all cases within 2e-3 + 2e-5·|value| nats.
- **End to end**: `--emission-job`, then `compute-tables.mjs`, then
  `--emission-tables`, compared with a run that prunes for itself:
  - Pfold over Purine with f64 tables: the whole output, byte for byte. The
    route itself loses nothing.
  - XDecoder over Purine (104 columns, 37 sequences): the same `#=GC RdFrame`,
    `SS_cons` and `SubRate` with f64 and with f32 tables. Its wiggle values
    differ by up to 7e-4, which is one unit in the last place: a posterior is
    the exponential of a sum of xrate's integer scores, and one of those is
    0.001 bits, or 6.9e-4 nats, so no engine reproduces a posterior near 1
    more closely than that.
  - XDecoder over the gap-stress alignment `test/data/gappy.stk`: f64 gives
    the same annotation; f32 reads a different frame in 2 of 36 columns, which
    is the tie described under [Precision](#precision).
  - Codon: the tie described under [Precision](#precision).
- **The route in a browser** (`node test/chain.mjs`, after `make web`): the
  WebAssembly build writes the job, the WGSL kernels compute it, and xrate
  reads the binary tables back, all in Chromium. Pfold's annotation comes out
  as pruning gives it.
- **The route in the plugin** (`jbrowse/packages/plugin-xrate`,
  `test/emissions.test.ts`): `runWithEngine` over the WebAssembly build with
  the oracle as its engine, and the three ways it falls back — no GPU, an
  engine that throws, and a run `--emission-job` will not take.
- **The in-process route in a browser** (`node webgpu/test/jspi.mjs`, after
  `make wasm-jspi` and `make web`): the JSPI build suspends, the host answers
  from the oracle, and the run resumes. Pfold over the gap-stress alignment
  and XDecoder over Purine's 104 columns both annotate exactly as pruning
  does; a run over two alignments asks the host twice and agrees too; a host
  with no engine prunes for itself; and a browser given a JSPI build that is
  not served falls back to the two-phase route. It needs no GPU, so the Pages
  workflow runs it. It takes xrate's own arguments, so any grammar and
  alignment can be checked:
  `node webgpu/test/jspi.mjs grammars/XDecoder.eg data/xrate/Purine.stock -l 104`.
- **JSPI on its own** (`webgpu/jspi/run.mjs`): the mechanism without xrate,
  in Node.js 24 and Chromium.
- **CI.** Playwright's Chromium includes SwiftShader, so `browser.mjs` can
  run in CI. The jobs and references could be stored as golden files,
  subby-style, so that CI needs no native xrate build. All 27 cases come to
  17 MB of JSON, most of it two cases (ny-phylohmm, xdecoder); they compress well, or
  could be trimmed.

## Measurements

All native, on this machine (4 cores, no GPU), XDecoder, unless stated
otherwise. The 8-row case is 15 nodes.

**How much is left for a GPU to take.** XDecoder at `-l 120` over 1,000
columns of random sequence, each run computing the same 1,021,776 emissions
(the envelope is the same; only the number of rows changes). Emission times
are `webgpu/harness/xrate-emitjob -timefp`, which prunes every entry with
`Fast_prune`, as the Inside algorithm does.

| | 8 rows | 37 rows | 100 rows |
| --- | --- | --- | --- |
| Whole annotation run (`-noa -s`) | 5.6 s | 30.8 s | 77.2 s |
| Emissions in it | 4.1 s | 28.1 s | 74.4 s |
| Emissions' share | 72% | 91% | 96% |
| Per emission | 4.0 µs | 27.5 µs | 72.8 µs |
| The rest of the run | 1.6 s | 2.7 s | 2.8 s |
| Ceiling if emissions cost nothing | 3.6× | 11.6× | 27× |

Pruning costs more per emission as rows are added, while the DP over
subsequences and states does not, so the wider the alignment the more
completely emissions dominate. Give the alignments no tree and the picture
changes for a different reason: neighbour-joining and branch-length EM come
on by default, and the branch-length EM builds its own CYK matrix over the
whole `-l 120` envelope, which costs several times the annotation it
precedes.

| | 200 cols, `-l 60` | 2,000 cols, `-l 120` |
| --- | --- | --- |
| phase 1: parse, write job | 1.4 s | 1.7 s |
| emissions, JS oracle (f64, one thread) | 3.7 s | 87 s |
| emissions, WebGPU on SwiftShader (CPU, 4 threads) | 3.7 s | 31 s |
| phase 2: xrate with tables | 2.3 s | 79 s |
| phase 2 with the three DP fixes | — | 14 s (644 MB peak) |

The JS and SwiftShader figures include Node.js start-up and shader
compilation.

Per emission:

| Engine | Time per emission |
| --- | --- |
| xrate, log space | 15.7 µs (pair, 8 sequences); 77–81 µs (pair, Pfold on 37 sequences) |
| xrate, `-fp` | 8.9 µs and 21 µs on the same two cases |
| xrate as wasm in Node.js | 101 µs and 22 µs on Pfold/Purine (log space and `-fp`) |
| JS oracle | 31 µs per pair, 3 µs per left (8 sequences) |
| WebGPU on SwiftShader | 12.3 µs (200 columns); 19.2 µs over 11M emissions (10,000 columns, `-l 120`: 210 s, 600 MB) |

**Expected real-GPU time** (an estimate; nothing was measured on a GPU). A
10,000-column XDecoder run at `-l 120` has 10.8M pair emissions. Each takes
14 branches × 16 × 16 multiply-adds, about 77 GFLOP in all, plus leaf setup
and 44 MB of results. The kernel is bound by workgroup memory and barriers,
so assume 5–10% of peak:

| GPU | Expected time |
| --- | --- |
| Discrete GPU (10–40 TFLOPS f32) | 0.02–0.15 s |
| Integrated laptop GPU (1–4 TFLOPS) | 0.2–1.5 s |
| For comparison: xrate's CPU emissions in log space (10.8M × 15.7 µs, plus the left states) | about 3 minutes |
| For comparison: per-signature CPU emissions with `-fp` | about 1.6 minutes |

**The DP after emissions.** Phase 2 at 2,000 columns spent its 79 s in
Outside (`ECFG_outside_matrix::fill`) and in `make_wiggle`, according to
stack samples. Three fixes, each giving byte-identical output, brought it
to 14 s:

1. `ECFG_envelope::get_bif_outl` and `get_bif_outr` scanned every start
   (respectively every end) of the sequence for every subsequence. That is
   O(N) per call and O(N²·L) per Outside fill. The code had a TODO saying
   so. Restricting the scan to the envelope makes it O(L): 79 s → 33 s.
2. `ECFG_outside_matrix::fill` rebuilt both bifurcation lists for every
   state of every subsequence, even states that are not bifurcation
   children. Its comment says "criminally inefficient… if gprof confirms
   this". Building the lists only for bifurcation children, once per source
   subsequence: 33 s → 19 s.
3. `ECFG_scores::make_wiggle` evaluated each component's weight (a
   parametric function) for every subsequence, and recomputed the same
   posterior for every track that used it. Evaluating weights once and
   caching posteriors per subsequence: 19 s → 14 s.

**Is a 10 kb genome practical?** xrate today is not linear in the
alignment's length. It took 156 s at 2,000 columns and 461 s at 4,000,
which fits 0.041·N + 1.9e-5·N² seconds; the quadratic part is the envelope
loops above. Extrapolating to XDecoder at `-l 120` on 10,000 columns,
natively (the fixed versions are linear):

| Configuration | Time |
| --- | --- |
| xrate now | about 38 minutes |
| DP fixes, with today's emissions | about 8 minutes (98 s at 2,000 columns) |
| DP fixes plus per-signature `-fp` CPU emissions | about 3 minutes |
| DP fixes plus GPU emissions | about 70 s plus the GPU time |

WebAssembly adds roughly 1.5–2× to the CPU parts. **Memory is the
remaining limit.** Peak memory was 644 MB at 2,000 columns and 948 MB at
4,000, i.e. about 0.15 MB per column plus 340 MB, or roughly 1.9 GB at
10 kb. That is at or beyond what one browser worker can have (wasm32
memory is capped at 2–4 GB), so windows stay. The DP keeps
several subsequences × states matrices of doubles (CYK, Inside, Outside,
emissions). Storing emissions per signature instead of per state, and the
matrices as floats, would roughly halve that. That is separate work.

### What the two-phase route costs

Measured natively on XDecoder at `-l 120`, 1,000 columns, 37 sequences,
annotating:

| Step | Time |
| --- | --- |
| A run that prunes for itself | 30.0 s |
| Phase 1: parse, build the envelope, write the 5.6 MB job | 0.34 s |
| Phase 2: parse, envelope, read the 4.2 MB tables, DP, annotate | 4.79 s |
| **The route without its engine** | **5.1 s** |

So the engine has 24.9 s of budget before the route loses, and the ceiling for
the route is 30.0/5.1, about **5.9×** — not the 11.6× an emission-free run
would reach, because the route pays for a second parse, a 5.6 MB job and a
4.2 MB table file. At 100 sequences the tables are the same size (a table has
one value per column or subsequence, whatever the number of rows), the job is
larger, and the ceiling is about 14×.

The in-process route removes the second parse, the second envelope and both
files, and pays instead for serialising the job inside wasm. What that is
worth, in Chromium with a host that answers at once, so that only the route
itself is timed (`--enable-unsafe-swiftshader`, so these are slow figures):

| XDecoder over | pruned | in process | two phases |
|---|---|---|---|
| Purine, 104 columns, 37 rows | 1.1 s | 1.1–1.5 s | 1.8–1.9 s |
| 1,000 columns, 37 rows, `-l 120` | 37–46 s | 6.1–7.6 s | 6.1–7.9 s |

The saving is a fixed cost — one parse of the grammar, one envelope, and the
two files — of about 0.7 s for XDecoder here. On a window of 1,000 columns
the banded DP dwarfs it and the two transports cost the same to within the
noise; on a small window it is the difference between a route that costs
about what pruning costs and one that costs twice as much before its engine
starts. What the in-process route is really for is everything else in the
list above: no files, several alignments in one run, and somewhere to put
training's emissions later.

### The smallest run worth a GPU

A GPU pays a fixed price per job — the dispatch, the readback, and on the
two-phase route the second parse — so below some size it loses to pruning on
the CPU. The engine therefore sizes each job before computing it
(`jobWork`, `webgpu/src/job.js`) and declines one that is too small, which
makes xrate prune for itself, in process or through the fallback, with a line
in the log saying how big the job was.

The size that matters is **emissions × tree nodes × the states of each
emission's chain**, not emissions × tree nodes. Pruning one emission costs
about a fixed amount plus a term per node per chain state; over the same
1,000-column alignment and tree, `Fast_prune` costs about

| chain | states | 15 nodes | 73 nodes | per node |
|---|---|---|---|---|
| `-p rev` | 4 | 2–3 µs | 9–10 µs | 0.10–0.14 µs |
| `-p dinuc` | 16 | 11 µs | | |
| `-p codon` | 64 | 15–24 µs | 116–117 µs | 1.6–1.7 µs |

(the ranges are repeated runs on this machine, which vary by about a fifth),
so 16× the states multiplies the per-node cost by 12 to 16: the marginal cost
tracks nodes × states, not nodes × states². Weighted that way, the measure
predicts the pruning it would replace to within about a factor of two over
four grammars, 4 to 64 states and 7 to 73 nodes:

| job | work | pruning | s per 1M of work |
|---|---|---|---|
| XDecoder, 1,000 columns, 37 rows, `-l 120` | 1,199M | 28.1 s | 0.023 |
| XDecoder, 104 columns, 37 rows | 7.9M | 0.21 s | 0.027 |
| codon, 1,000 columns, 37 rows | 9.6M | 0.35 s | 0.037 |
| `rev`, 1,000 columns, 8 rows | 0.06M | 0.003 s | 0.050 |

The unweighted count does not: that codon run comes to 0.22M emissions ×
nodes, a third of the 104-column XDecoder window's 0.58M, while costing
two-thirds more to prune.

`MIN_EMISSION_WORK` is 48M, which is the crossover measured on an Apple GPU —
about 3 million emissions × tree nodes for a nucleotide grammar, where the
weighting multiplies by about 16. Pass `minWork` to `emissionEngine` to
retune it. At that setting a 1,000-column window of any of these grammars
goes to the GPU and a window of a few hundred columns does not.

## xrate issues found along the way

- **Log-space emissions are inexact** (lookup-table `NatsPSum`): up to
  0.25 nats per emission (see [Precision](#precision)). For annotation,
  probability-space pruning with rescaling (what `Fast_prune` does, plus
  rescaling) would be both faster and exact.
- **XDecoder's parameters are not normalized.** The `PP` pgroup sums to
  1.000431 and the null-model groups to about 1.0003–1.0005. With `-fp`,
  each emission that comes out slightly positive gets a "positive emit
  log-likelihood" warning: 23,565 of them for 200 columns at `-l 60`. Its
  wiggle posteriors come out above 1 (1.0022 at 104 columns of Purine).
  Normalizing the grammar would change its published output.

## Milestones

In place, and the reason the GPU's remaining share is what it is:

- **CPU emissions per signature**, in `ECFG_emit_loglike_table`
  (`src/ecfg/ecfgdp.h`), with probability-space pruning and rescaling the
  default (`-fp`; `-lp` selects log space, for reproducing earlier results).
- **The three DP fixes** above, in `ECFG_envelope::get_bif_outl` and
  `get_bif_outr`, `ECFG_outside_matrix::fill_cell` and
  `ECFG_scores::make_wiggle`.

- **The two-phase transport**, in xrate (`--emission-job`,
  `--emission-tables`, `ECFG_main::prepare_emissions`), in the web runner
  (`XrateRunner.runWithEngine`), and in the plugin, which asks for it on every
  annotation run and keeps the CPU path for training and for a thread with no
  GPU to use. Annotation only.
- **The binary table format**, which both ends read and write.
- **The in-process route** (`--js-emissions`, `compute_in_js`, the
  `make wasm-jspi` variant, and the runner's choice between the two builds),
  which needs no files and parses the grammar once. Annotation only.

What a GPU would still need:

1. **Measure on real GPUs** (at least one discrete and one integrated) and
   tune: items per workgroup, ordering items for cache locality, chunking
   very large jobs, streaming the readback, perhaps subgroups. Every figure
   here is from SwiftShader, which the code turns down in earnest use.
2. *(Optional)* GPU `fill_down` for training, following subby's
   eigensubstitution counts; native GPU through Dawn or wgpu-native using
   the same WGSL.

What is left for the CPU after that is the DP itself, a couple of seconds at
1,000 columns, and it does not grow with the number of rows.

## Open questions

- Precision policy. GPU f32 emissions are closer to the exact values than
  xrate's default log space, but they can break CYK ties differently from
  `-fp`: on the gap-stress alignment XDecoder reads a different frame in 2 of
  36 columns, though on Purine's 104 columns every annotation row agrees. The
  scores of the two parses agree there to within a unit of the last place, so
  `chain.mjs` judges a near-tie by the scores and the posteriors rather than
  by the rows. Should results say which engine produced them?
- Should XDecoder's pgroups be normalized? It would change its published
  output, and until then its wiggle posteriors exceed 1.
