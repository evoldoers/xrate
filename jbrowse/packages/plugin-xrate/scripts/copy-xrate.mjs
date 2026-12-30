// Copies xrate's WebAssembly build and JavaScript interface into the plugin.
//   src/xrate/   xrate-runner.js, xrate-client.js and xrate-emissions.js,
//                bundled into the plugin
//   dist/xrate/  the files loaded at run time: the worker script, the
//                runner it imports, and xrate-web.mjs/.wasm (built by
//                'make wasm' in the repository root), and the licenses
//   dist/emissions/ and dist/xrate/emissions/  the emission engine
//                (webgpu/src/), which computes a run's emission
//                log-likelihoods on the GPU. Two copies, because
//                xrate-emissions.js looks for it next to itself, and that is
//                the plugin bundle in one case and dist/xrate/ in the other.
//   dist/aligner/ Nextclade's aligner as WebAssembly and its JavaScript
//                bindings (built by 'make aligner-wasm'), and its license
//   dist/fasttree/ FastTree as WebAssembly (built by 'make fasttree-wasm'),
//                 if this build has it, and its license
//   dist/grammars/ the grammars offered for training, fetched one at a time,
//                with the index the plugin reads to list them. Which grammars
//                these are is decided by tests/tools/grammar-library.py and
//                recorded in grammars/library.json.
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const plugin = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const repo = path.resolve(plugin, '../../..')
// The emission engine (webgpu/src/), which computes a run's emission
// log-likelihoods on the GPU in place of xrate's own pruning. It goes to two
// places because xrate-emissions.js looks for it next to itself: bundled into
// the plugin, that is dist/emissions/; loaded as a file by the worker, it is
// dist/xrate/emissions/.
const engine = ['job.js', 'gpu.js', 'oracle.js', 'shader.js', 'tables.js']
const copies = [
  ['web/xrate-runner.js', 'src/xrate/xrate-runner.js'],
  ['web/xrate-client.js', 'src/xrate/xrate-client.js'],
  ['web/xrate-emissions.js', 'src/xrate/xrate-emissions.js'],
  ['web/xrate-runner.js', 'dist/xrate/xrate-runner.js'],
  ['web/xrate-worker.js', 'dist/xrate/xrate-worker.js'],
  ['web/xrate-emissions.js', 'dist/xrate/xrate-emissions.js'],
  ...engine.flatMap((name) => [
    [`webgpu/src/${name}`, `dist/emissions/${name}`],
    [`webgpu/src/${name}`, `dist/xrate/emissions/${name}`],
  ]),
  ['bin/xrate-web.mjs', 'dist/xrate/xrate-web.mjs'],
  ['bin/xrate-web.wasm', 'dist/xrate/xrate-web.wasm'],
  // xrate's licenses, and chibi-scheme's, which is built into the wasm
  ['LICENSE', 'dist/xrate/LICENSE'],
  ['LICENSE-GPL-2.0', 'dist/xrate/LICENSE-GPL-2.0'],
  ['LICENSE-APACHE-2.0', 'dist/xrate/LICENSE-APACHE-2.0'],
  ['third_party/chibi-scheme/COPYING', 'dist/xrate/LICENSE-chibi-scheme'],
  // Nextclade's aligner, built by 'make aligner-wasm' in the repository root
  ['third_party/nextclade-align/pkg/nextclade-align.js', 'dist/aligner/nextclade-align.js'],
  ['third_party/nextclade-align/pkg/nextclade-align_bg.wasm', 'dist/aligner/nextclade-align_bg.wasm'],
  ['third_party/nextclade-align/pkg/nextclade-align.d.ts', 'dist/aligner/nextclade-align.d.ts'],
  ['third_party/nextclade-align/LICENSE', 'dist/aligner/LICENSE-nextclade'],
]
for (const [from, to] of copies) {
  const source = path.join(repo, from)
  if (!fs.existsSync(source)) {
    const how = from.startsWith('third_party/nextclade-align/') ? 'make aligner-wasm' : 'make wasm'
    console.error(`${from} not found: run '${how}' in ${repo} first`)
    process.exit(1)
  }
  fs.mkdirSync(path.dirname(path.join(plugin, to)), { recursive: true })
  fs.copyFileSync(source, path.join(plugin, to))
}
// FastTree, if this build has it. It is GPL-2.0-or-later and xrate is
// dual-licensed, so 'make fasttree-wasm' is a deliberate step and its absence
// is not an error: the plugin falls back to xrate's own neighbor-joining. A
// build that does include it can only be conveyed under the GPL, which is
// what the message below is for (third_party/fasttree/README.md).
const fastTree = [
  ['bin/fasttree-web.mjs', 'dist/fasttree/fasttree-web.mjs'],
  ['bin/fasttree-web.wasm', 'dist/fasttree/fasttree-web.wasm'],
  ['third_party/fasttree/LICENSE', 'dist/fasttree/LICENSE-fasttree'],
  ['third_party/fasttree/README.md', 'dist/fasttree/README-fasttree.md'],
]
// The JSPI build, if this build has it ('make wasm-jspi'). The runner loads it
// in place of the plain one when the browser has JSPI and a GPU worth using,
// and xrate then waits in process for its emission log-likelihoods; no other
// browser downloads it, and without it they all use the two-phase route.
const haveJspi = fs.existsSync(path.join(repo, 'bin/xrate-web-jspi.mjs'))
if (haveJspi) {
  for (const name of ['xrate-web-jspi.mjs', 'xrate-web-jspi.wasm']) {
    fs.mkdirSync(path.join(plugin, 'dist/xrate'), { recursive: true })
    fs.copyFileSync(path.join(repo, 'bin', name), path.join(plugin, 'dist/xrate', name))
  }
}

const haveFastTree = fs.existsSync(path.join(repo, 'bin/fasttree-web.mjs'))
if (haveFastTree) {
  for (const [from, to] of fastTree) {
    const source = path.join(repo, from)
    if (!fs.existsSync(source)) {
      console.error(`${from} not found: run 'make fasttree-wasm' in ${repo} first`)
      process.exit(1)
    }
    fs.mkdirSync(path.dirname(path.join(plugin, to)), { recursive: true })
    fs.copyFileSync(source, path.join(plugin, to))
  }
  console.log('Included FastTree (GPL-2.0-or-later): this build of the plugin is GPL-2.0-only, not dual-licensed')
}
// The grammar library: the index, and each grammar it names. The plugin
// fetches these at run time, so they are copied rather than bundled.
const libraryFile = path.join(repo, 'grammars/library.json')
if (!fs.existsSync(libraryFile)) {
  console.error(`grammars/library.json not found: run 'python3 tests/tools/grammar-library.py' in ${repo} first`)
  process.exit(1)
}
const library = JSON.parse(fs.readFileSync(libraryFile, 'utf8'))
let libraryBytes = 0
for (const grammar of library.grammars) {
  const source = path.join(repo, 'grammars', grammar.path)
  if (!fs.existsSync(source)) {
    console.error(`grammars/${grammar.path} is in library.json but not in the repository`)
    process.exit(1)
  }
  const target = path.join(plugin, 'dist/grammars', grammar.path)
  fs.mkdirSync(path.dirname(target), { recursive: true })
  fs.copyFileSync(source, target)
  libraryBytes += grammar.bytes
}
// the index the plugin fetches: what it needs to list them, and no more
fs.writeFileSync(
  path.join(plugin, 'dist/grammars/index.json'),
  `${JSON.stringify(
    {
      comment: library.comment,
      grammars: library.grammars.map(({ path: file, bytes, grammars, alphabets }) => ({ path: file, bytes, grammars, alphabets })),
    },
    undefined,
    1,
  )}\n`,
)

// A hash of the build, part of the key of every saved result (see
// src/core/cache.ts), so that a new build of xrate reruns everything.
const hash = crypto.createHash('sha256')
for (const file of ['bin/xrate-web.wasm', 'bin/xrate-web.mjs', 'web/xrate-runner.js']) hash.update(fs.readFileSync(path.join(repo, file)))
fs.writeFileSync(
  path.join(plugin, 'src/xrate/build.js'),
  `// Written by scripts/copy-xrate.mjs: a hash of xrate's WebAssembly build\nexport const xrateBuild = '${hash.digest('hex').slice(0, 16)}'\n`,
)
console.log(
  `Copied xrate${haveJspi ? ' (with its JSPI build)' : ''} into src/xrate and dist/xrate, the emission engine into dist/emissions, the aligner into dist/aligner, ` +
    `${haveFastTree ? 'FastTree into dist/fasttree, ' : ''}` +
    `and ${library.grammars.length} grammars (${Math.round(libraryBytes / 1024)} kB) into dist/grammars`,
)
