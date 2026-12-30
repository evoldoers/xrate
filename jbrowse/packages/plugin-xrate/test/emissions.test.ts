// The two-phase emission route: xrate describes its emission log-likelihoods
// as a job, an engine computes them, and xrate reads them back in place of
// pruning (web/xrate-emissions.js, doc/WebGPU.md).
//
// The engine here is the prototype's oracle rather than its WGSL kernels,
// because these tests run in Node.js, which has no GPU: the plumbing is what
// is under test, and the oracle computes the same values exactly. The kernels
// themselves are checked against xrate over 27 cases by webgpu/test/check.mjs
// and, in a browser, webgpu/test/browser.mjs.
import { describe, expect, it } from 'vitest'

import { itemsForSignature, jobWork, prepareJob } from '../../../../webgpu/src/job.js'
import { computeSignature } from '../../../../webgpu/src/oracle.js'
import { emissionTables, packTables } from '../../../../webgpu/src/tables.js'

import { read, xrateRunner } from './simulate'

import type { XrateResult } from '../src/core/xrateOutput'

// The oracle as an emission engine, in f64: exactly what xrate's own pruning
// is defined to compute.
function oracleEngine(onJob?: (text: string) => void) {
  return {
    device: 'the oracle',
    tables: async (text: string) => {
      onJob?.(text)
      const job = prepareJob(text)
      const results: Record<number, unknown> = {}
      for (const sig of job.signatures) {
        const items = itemsForSignature(job, sig)
        results[sig.index] = { items, values: computeSignature(job, sig, items) }
      }
      return packTables(job, emissionTables(job, results), 8)
    },
  }
}

const gc = (result: XrateResult) => result.stdout.split('\n').filter((line) => line.startsWith('#=GC'))

describe('emissions on an engine', () => {
  const files = {
    'alignment.stk': read('webgpu/test/data/gappy.stk'),
    'grammar.eg': read('grammars/pfold.eg'),
  }
  const args = ['-g', 'grammar.eg', 'alignment.stk']

  it('annotates as pruning does', async () => {
    const runner = xrateRunner()
    const pruned = await runner.run({ args, files })
    const jobs: string[] = []
    const computed = await runner.runWithEngine({ args, files }, oracleEngine((text) => jobs.push(text)))
    expect(pruned.exitCode).toBe(0)
    expect(computed.exitCode).toBe(0)
    expect(gc(computed)).toEqual(gc(pruned))
    expect(gc(computed).length).toBeGreaterThan(0)
    // the job describes every emission signature of pfold's two chains
    const job = JSON.parse(jobs[0]!)
    expect(job.format).toBe('xrate-emission-job')
    expect(job.signatures.length).toBeGreaterThan(0)
  })

  it('prunes for itself for a run too small to be worth the engine', async () => {
    // an engine that declines the job, as one does below its minimum work
    // (MIN_EMISSION_WORK, web/xrate-emissions.js)
    const runner = xrateRunner()
    const log: string[] = []
    const small = { device: 'a choosy engine', tables: async () => undefined,
                    lastSkip: { emissions: 740, nodes: 7, work: 2e6, minWork: 48e6 } }
    const result = await runner.runWithEngine({ args, files, onStderr: (line: string) => log.push(line) }, small)
    expect(result.exitCode).toBe(0)
    expect(gc(result)).toEqual(gc(await runner.run({ args, files })))
    expect(log.join('\n')).toMatch(/740 emissions over 7 tree nodes come to 2.00M of work, under the 48.00M/)
  })

  it('sizes a job without enumerating its items', async () => {
    // jobWork counts what itemsForSignature would produce, which is what makes
    // it cheap enough to decide on before computing anything
    const runner = xrateRunner()
    const jobs: string[] = []
    await runner.runWithEngine({ args, files }, oracleEngine((text) => jobs.push(text)))
    const job = prepareJob(jobs[0]!)
    const size = jobWork(job)
    let emissions = 0
    let weighted = 0
    for (const sig of job.signatures) {
      const items = itemsForSignature(job, sig).start.length
      emissions += items
      weighted += items * job.chains[sig.chain].states
    }
    expect(size.emissions).toBe(emissions)
    expect(size.nodes).toBe(job.nodes)
    expect(size.work).toBe(weighted * job.nodes)
    expect(size.work).toBeGreaterThan(0)
  })

  it('prunes for itself when the engine fails', async () => {
    const runner = xrateRunner()
    const log: string[] = []
    const broken = { device: 'a broken engine', tables: async () => { throw new Error('no device') } }
    const result = await runner.runWithEngine({ args, files, onStderr: (line: string) => log.push(line) }, broken)
    expect(result.exitCode).toBe(0)
    expect(gc(result)).toEqual(gc(await runner.run({ args, files })))
    expect(log.join('\n')).toMatch(/a broken engine could not compute this run's emissions \(no device\)/)
  })

  it('prunes for itself for a run the engine cannot take', async () => {
    // two alignments in one job: --emission-job describes one matrix, so xrate
    // refuses, and the run goes ahead on the CPU
    const two = { ...files, 'alignment.stk': files['alignment.stk'] + files['alignment.stk'] }
    const runner = xrateRunner()
    const log: string[] = []
    const result = await runner.runWithEngine({ args, files: two, onStderr: (line: string) => log.push(line) },
                                              oracleEngine())
    expect(result.exitCode).toBe(0)
    expect(gc(result).length).toBeGreaterThan(0)
    expect(log.join('\n')).toMatch(/does not describe its emissions as a job/)
  })

  it('runs as usual when asked for a GPU there is none of', async () => {
    // Node.js has no navigator.gpu, so the route is not taken at all
    const runner = xrateRunner()
    const asked = await runner.run({ args, files, emissions: 'gpu' })
    expect(asked.exitCode).toBe(0)
    expect(gc(asked)).toEqual(gc(await runner.run({ args, files })))
  })

  it('leaves the JSPI build alone where there is no JSPI', async () => {
    // Node.js has no WebAssembly.Suspending either, so naming the JSPI build
    // must not make the runner fetch it; the in-process route is checked in a
    // browser by webgpu/test/jspi.mjs
    const runner = xrateRunner({ jspiModuleUrl: 'file:///nonexistent/xrate-web-jspi.mjs',
                                 jspiWasmUrl: 'file:///nonexistent/xrate-web-jspi.wasm' })
    const asked = await runner.run({ args, files, emissions: 'gpu' })
    expect(asked.exitCode).toBe(0)
    expect(gc(asked)).toEqual(gc(await runner.run({ args, files })))
  })
})
