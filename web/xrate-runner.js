// Runs xrate's WebAssembly build (bin/xrate-web.mjs + bin/xrate-web.wasm)
// from JavaScript, in a browser (main thread or Web Worker) or in Node.js.
//
//   import { XrateRunner } from './xrate-runner.js';
//   const xrate = new XrateRunner({ moduleUrl: './xrate-web.mjs',
//                                   wasmUrl: './xrate-web.wasm' });
//   const result = await xrate.run({
//     args: ['-p', 'rev', '-t', 'trained.eg', 'alignment.stk'],
//     files: { 'alignment.stk': stockholmText },
//   });
//   // result.exitCode, result.stdout, result.stderr,
//   // result.files['trained.eg'] (files the run created or changed)
//
// xrate keeps global state, so every run gets a fresh instance of the
// program, with its own in-memory filesystem. The WebAssembly code is
// compiled once and shared between runs, so a new instance is cheap.
//
// A run is synchronous once it starts: in a browser, call this from a Web
// Worker (see xrate-worker.js and xrate-client.js) so the page stays
// responsive.

import { emissionEngine, skipNote } from './xrate-emissions.js';

// the files the two-phase emission route passes between its phases
const EMISSION_JOB = 'emissions.job.json';
const EMISSION_TABLES = 'emissions.tables.bin';

const WORKDIR = '/work';

/**
 * @typedef {object} XrateJob
 * @property {string[]} [args]  command-line arguments, without the program name
 * @property {Record<string, string | Uint8Array>} [files]  input files
 * @property {string} [stdin]  standard input
 * @property {(line: string) => void} [onStdout]  called with each line of output
 * @property {(line: string) => void} [onStderr]  called with each line of the log
 * @property {'gpu'} [emissions]  compute this run's emission log-likelihoods on
 *   the GPU, if there is one worth using, rather than pruning on the CPU. Only
 *   for a run over one alignment with one grammar: anything else falls back.
 */

/**
 * @typedef {object} XrateResult
 * @property {number} exitCode
 * @property {string} stdout
 * @property {string} stderr
 * @property {Record<string, string | Uint8Array>} files  files the run created or changed
 * @property {number} elapsedMs
 */

/**
 * @typedef {object} XrateRunnerOptions
 * @property {string} [moduleUrl]  URL of xrate-web.mjs
 * @property {string} [wasmUrl]  URL of xrate-web.wasm
 * @property {string} [jspiModuleUrl]  URL of xrate-web-jspi.mjs, the build that
 *   waits in process for its emission log-likelihoods; loaded in place of
 *   moduleUrl when the browser has JavaScript Promise Integration and there is
 *   an engine to answer it
 * @property {string} [jspiWasmUrl]  URL of xrate-web-jspi.wasm
 * @property {{ device: string, tables: Function, values: Function }} [engine]
 *   an emission engine to use instead of asking for a GPU device, for tests
 *   and for a host that has its own
 * @property {Function} [createModule]  the factory exported by xrate-web.mjs
 * @property {WebAssembly.Module} [wasmModule]  xrate-web.wasm, compiled
 * @property {BufferSource} [wasmBinary]  the bytes of xrate-web.wasm
 * @property {string} [emissionsUrl]  where the emission engine's modules are
 *   served from (default: emissions/ next to xrate-emissions.js)
 */

export class XrateRunner {
  // options:
  //   moduleUrl   URL of xrate-web.mjs (required unless createModule is given)
  //   wasmUrl     URL of xrate-web.wasm (default: next to moduleUrl)
  //   createModule  the factory exported by xrate-web.mjs, if already imported
  //   wasmModule  a compiled WebAssembly.Module, or
  //   wasmBinary  the bytes of xrate-web.wasm (e.g. read from disk in Node.js)
  //   emissionsUrl  where the emission engine's modules are served from
  //             (default: emissions/ next to xrate-emissions.js)
  /** @param {XrateRunnerOptions} [options] */
  constructor(options = {}) {
    this.options = options;
    this.ready = null;
  }

  // Loads and compiles xrate. Called by run(); call it early to start the
  // download before the first run.
  init() {
    if (!this.ready) {
      this.ready = this._load().catch((err) => {
        this.ready = null;
        throw err;
      });
    }
    return this.ready;
  }

  async _load() {
    // Prefer the JSPI build, which waits in process for the emissions instead
    // of writing a job out and being run twice. It is worth loading only if
    // there is an engine to wait for; it behaves like the plain build for
    // every other run. A build that was not deployed beside this one, or that
    // will not load for any other reason, leaves the plain build and the
    // two-phase route, which is what every browser without JSPI uses.
    this.engine = undefined;
    const { jspiModuleUrl, jspiWasmUrl } = this.options;
    if (jspiModuleUrl && typeof WebAssembly.Suspending === 'function' && !this.options.createModule)
      this.engine = this.options.engine ?? await emissionEngine(this.options.emissionsUrl);
    if (this.engine) {
      try {
        await this._loadVariant(jspiModuleUrl, jspiWasmUrl, undefined, undefined);
        this.inProcess = true;
        return;
      } catch (err) {
        this.loadNote = `The JSPI build did not load (${err && err.message ? err.message : err}),`
          + ' so this run writes its emission job out instead of waiting for it';
      }
    }
    this.inProcess = false;
    await this._loadVariant(this.options.moduleUrl, this.options.wasmUrl,
                            this.options.wasmBinary, this.options.wasmModule);
  }

  async _loadVariant(moduleUrl, wasmUrl, wasmBinary, module) {
    let createModule = this.options.createModule;
    if (!createModule) {
      if (!moduleUrl) throw new Error('XrateRunner: moduleUrl is required');
      createModule = (await import(/* webpackIgnore: true */ moduleUrl)).default;
    }
    let wasmModule = module;
    if (!wasmModule) {
      if (wasmBinary) {
        wasmModule = await WebAssembly.compile(wasmBinary);
      } else {
        const url = wasmUrl || new URL('xrate-web.wasm', new URL(moduleUrl, baseUrl())).href;
        wasmModule = await compileFromUrl(url);
      }
    }
    this.createModule = createModule;
    this.wasmModule = wasmModule;
  }

  // Runs xrate, for a job as described below. A job that asks for its
  // emissions on the GPU (emissions: 'gpu') runs in two phases, and falls back
  // to one if there is no GPU to use (xrate-emissions.js).
  //   args      command-line arguments (without the program name)
  //   files     input files: { name: string | Uint8Array }; names are
  //             relative to the working directory, and may contain '/'
  //   stdin     text for standard input (default: empty)
  //   onStdout, onStderr   called with each line of output as it is
  //             written (the same text is also returned in the result)
  // Returns { exitCode, stdout, stderr, files, elapsedMs }, where files holds
  // every file that the run created or changed, as text if it is valid
  // UTF-8 and as a Uint8Array otherwise. Errors reported by xrate give a
  // non-zero exitCode rather than an exception.
  /**
   * @param {XrateJob} [job]
   * @returns {Promise<XrateResult>}
   */
  async run(job = {}) {
    await this.init();
    if (job.emissions !== 'gpu') return this.runOnce(job);
    if (this.loadNote) {
      if (job.onStderr) job.onStderr(this.loadNote);
      this.loadNote = undefined;   // say it once, not once a window
    }
    if (this.inProcess) {
      const note = (line) => { if (job.onStderr) job.onStderr(line); };
      return this.runOnce({ ...job, args: [...(job.args || []), '--js-emissions'],
                            xrateEmissions: async (text) => {
                              const values = await this.engine.values(text);
                              // undefined: too small to be worth the GPU, and
                              // xrate prunes it, so say which it was
                              if (!values) note(skipNote(this.engine) ?? '');
                              return values;
                            } });
    }
    const engine = this.engine ?? this.options.engine ?? await emissionEngine(this.options.emissionsUrl);
    if (!engine) return this.runOnce(job);
    return this.runWithEngine(job, engine);
  }

  // The two phases of a run whose emissions come from the engine: xrate
  // describes the job, the engine computes it, xrate reads the answers back.
  // Anything that goes wrong falls back to a run that prunes for itself, since
  // the engine is an optimization and the CPU path is the definition.
  /**
   * @param {XrateJob} job
   * @param {{ device: string, tables: (jobText: string) => Promise<Uint8Array> }} engine
   * @returns {Promise<XrateResult>}
   */
  async runWithEngine(job, engine) {
    const args = job.args || [];
    const note = (line) => { if (job.onStderr) job.onStderr(line); };
    const described = await this.runOnce({ ...job, args: [...args, '--emission-job', EMISSION_JOB] });
    const text = described.files[EMISSION_JOB];
    if (described.exitCode !== 0 || typeof text !== 'string') {
      // the run is one the engine cannot take (several alignments, say), or it
      // fails for a reason xrate will report again
      note(`This run does not describe its emissions as a job, so ${engine.device} is not computing them`);
      return this.runOnce(job);
    }
    let tables;
    try {
      tables = await engine.tables(text);
    } catch (err) {
      note(`${engine.device} could not compute this run's emissions (${err && err.message ? err.message : err}), so xrate is computing them itself`);
      return this.runOnce(job);
    }
    if (!tables) {
      // too small to be worth the round trip (xrate-emissions.js)
      note(skipNote(engine) ?? `This run is too small for ${engine.device}, so xrate is pruning it`);
      return this.runOnce(job);
    }
    note(`${engine.device} computed this run's emission log-likelihoods`);
    const annotated = await this.runOnce({
      ...job,
      args: [...args, '--emission-tables', EMISSION_TABLES],
      files: { ...(job.files || {}), [EMISSION_TABLES]: tables },
    });
    return {
      ...annotated,
      stderr: joinLines([described.stderr, annotated.stderr].filter(Boolean).map((s) => s.replace(/\n$/, ''))),
      elapsedMs: described.elapsedMs + annotated.elapsedMs,
    };
  }

  // Runs xrate once.
  /**
   * @param {XrateJob} [job]
   * @returns {Promise<XrateResult>}
   */
  async runOnce({ args = [], files = {}, stdin = '', xrateEmissions, onStdout, onStderr } = {}) {
    await this.init();
    const stdout = [];
    const stderr = [];
    const input = new TextEncoder().encode(stdin);
    let inputPos = 0;
    const module = await this.createModule({
      noInitialRun: true,
      // the C++ awaits this for a run's emission log-likelihoods, through JSPI
      xrateEmissions,
      print: (line) => { stdout.push(line); if (onStdout) onStdout(line); },
      printErr: (line) => { stderr.push(line); if (onStderr) onStderr(line); },
      stdin: () => (inputPos < input.length ? input[inputPos++] : null),
      instantiateWasm: (imports, done) => {
        WebAssembly.instantiate(this.wasmModule, imports).then(
          (instance) => done(instance, this.wasmModule));
        return {};
      },
    });
    const { FS } = module;
    FS.mkdirTree(WORKDIR);
    FS.chdir(WORKDIR);
    for (const [name, content] of Object.entries(files)) {
      checkName(name);
      const dir = name.includes('/') ? name.slice(0, name.lastIndexOf('/')) : '';
      if (dir) FS.mkdirTree(`${WORKDIR}/${dir}`);
      FS.writeFile(`${WORKDIR}/${name}`, content);
    }
    const before = snapshot(FS, WORKDIR);
    const start = now();
    let exitCode;
    try {
      // in the JSPI build main suspends, so callMain gives a promise
      exitCode = await module.callMain(args.map(String));
    } catch (err) {
      // callMain normally turns exit() and uncaught C++ exceptions into an
      // exit status; anything else is a crash of the WebAssembly program.
      if (err && typeof err.status === 'number') {
        exitCode = err.status;
      } else {
        const message = `xrate crashed: ${err && err.message ? err.message : err}`;
        stderr.push(message);
        if (onStderr) onStderr(message);
        exitCode = 134;
      }
    }
    const elapsedMs = now() - start;
    const outputs = {};
    for (const [path, mtime] of snapshot(FS, WORKDIR)) {
      if (before.get(path) !== mtime) {
        outputs[path.slice(WORKDIR.length + 1)] = decode(FS.readFile(path));
      }
    }
    return {
      exitCode,
      stdout: joinLines(stdout),
      stderr: joinLines(stderr),
      files: outputs,
      elapsedMs,
    };
  }
}

function checkName(name) {
  if (!name || name.startsWith('/') || name.split('/').some((part) => part === '..' || part === '')) {
    throw new Error(`XrateRunner: bad input file name '${name}'`);
  }
}

// Maps each regular file under dir to its modification time.
function snapshot(FS, dir, map = new Map()) {
  for (const entry of FS.readdir(dir)) {
    if (entry === '.' || entry === '..') continue;
    const path = `${dir}/${entry}`;
    const stat = FS.stat(path);
    if (FS.isDir(stat.mode)) snapshot(FS, path, map);
    else if (FS.isFile(stat.mode)) map.set(path, `${+stat.mtime}:${stat.size}`);
  }
  return map;
}

function decode(bytes) {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
  } catch {
    return bytes;
  }
}

function joinLines(lines) {
  return lines.length ? `${lines.join('\n')}\n` : '';
}

function now() {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

function baseUrl() {
  if (typeof location !== 'undefined') return location.href;
  return import.meta.url;
}

async function compileFromUrl(url) {
  if (WebAssembly.compileStreaming) {
    try {
      return await WebAssembly.compileStreaming(fetch(url));
    } catch (err) {
      // Servers that send the wrong MIME type for .wasm defeat streaming
      // compilation; fall back to downloading the bytes first.
      if (!(err instanceof TypeError)) throw err;
    }
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not load ${url}: ${response.status} ${response.statusText}`);
  return WebAssembly.compile(await response.arrayBuffer());
}
