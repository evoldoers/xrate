// Alignments taken from a whole-genome alignment track, as JBrowse 5's MAF
// plugin serves them: BigMaf, MAF with tabix, bgzipped MAF or bgzipped TAF.
// Nothing is aligned here. The track already holds an alignment in the
// reference's coordinates, which is what the analyses want, so a region of it
// becomes a Stockholm alignment and the run proceeds as it would on a file.
//
// The adapter types and RPC methods are named as strings and looked for in the
// session, so mafTracks answers with nothing in a JBrowse without them.

import { getSnapshot, isStateTreeNode } from '@jbrowse/mobx-state-tree'

import { leavesPresent, pruneTree } from '../core/newick'

import type { Alignment } from '../core/alignment'
import type { ReferenceMapping } from '../core/annotations'
import type { GenomeRegion } from '../core/run'

// the MAF plugin's adapters, which all answer MafGetSequences
const MAF_ADAPTERS = new Set(['BigMafAdapter', 'MafTabixAdapter', 'BgzipMafAdapter', 'BgzipTaffyAdapter'])

// How many columns to take in one go. The alignment is held as text in the
// view, which is saved with the session, so this bounds what a session carries
// rather than what the track can answer; the analyses window anything longer
// than they can run on at once.
export const MAF_COLUMN_LIMIT = 20000

// A configuration as data. Configurations are nodes of the session's tree,
// which cannot be sent over RPC, so what goes to a worker is a snapshot.
function plain(value: unknown): Record<string, unknown> | undefined {
  if (!value || typeof value !== 'object') return undefined
  return isStateTreeNode(value) ? (getSnapshot(value) as Record<string, unknown>) : (value as Record<string, unknown>)
}

interface TrackConf {
  trackId?: string
  type?: string
  name?: string
  adapter?: { type?: string }
}

interface SessionLike {
  tracks?: unknown[]
  sessionTracks?: unknown[]
  rpcManager?: { call: (sessionId: string, method: string, args: Record<string, unknown>) => Promise<unknown> }
  assemblyManager?: { get: (name: string) => unknown }
}

function confs(session: SessionLike): TrackConf[] {
  return [...(session.tracks ?? []), ...(session.sessionTracks ?? [])] as unknown as TrackConf[]
}

export interface MafTrackChoice {
  trackId: string
  name: string
}

/** The whole-genome alignment tracks of the session. */
export function mafTracks(session: SessionLike): MafTrackChoice[] {
  return confs(session)
    .filter((conf) => conf.trackId && MAF_ADAPTERS.has(String(conf.adapter?.type ?? '')))
    .map((conf) => ({ trackId: conf.trackId!, name: conf.name || conf.trackId! }))
}

// A species of the track, by the name the RPC methods know it by.
interface Species {
  name: string
  label?: string
}

// What LinearMafGetAlignmentData says of a region: the track's species and tree
// as its adapter resolves them, and which species the file's parser read as the
// reference. That is undefined where the track does not list the reference.
interface MafRegion {
  samples: Species[]
  treeNewick?: string
  regionData: { refSampleId?: string }
}

// A later row of a species that is in one block more than once is listed as
// `mm10~2`. It is a paralogous copy and not a species of its own.
function isCopy(name: string, listed: Set<string>) {
  const parent = /^(.+)~\d+$/.exec(name)?.[1]
  return parent !== undefined && listed.has(parent)
}

// A name both Stockholm and a tree can carry, distinct from the names already
// taken: no whitespace or Newick punctuation, and no #, since xrate leaves out
// a row with one in its name (PanSN's HG002#1) and says so only in its log.
function stockholmName(name: string, taken: Set<string>, coordinates = false) {
  let clean = name.trim().replace(/[\s(),:;#]+/g, '_') || 'unnamed'
  // a species name of this shape would be read as a reference position, which
  // is what the reference row's own name is for
  if (!coordinates && /\/\d+-\d+$/.test(clean)) clean += '_'
  let unique = clean
  for (let n = 2; taken.has(unique); n++) unique = `${clean}_${n}`
  taken.add(unique)
  return unique
}

/**
 * A region of a whole-genome alignment track, as an alignment anchored on the
 * reference. The reference's own sequence is the first row, read from the
 * assembly, since the alignment need not cover the whole region; the track's
 * row for it is left out.
 *
 * Insertions relative to the reference are left out, so every column is a
 * reference base and the analyses' coordinates are the genome's.
 */
export async function mafAlignment(
  session: SessionLike,
  trackId: string,
  within: GenomeRegion,
  assemblyName: string,
): Promise<{ alignment: Alignment; reference: ReferenceMapping & { row: string }; note: string }> {
  const conf = confs(session).find((c) => c.trackId === trackId)
  if (!conf) throw new Error(`the session has no track "${trackId}"`)
  const adapterConfig = plain(conf.adapter)
  if (!MAF_ADAPTERS.has(String(conf.adapter?.type ?? ''))) {
    throw new Error(`"${conf.name || trackId}" is not a whole-genome alignment track`)
  }
  const rpcManager = session.rpcManager
  if (!rpcManager) throw new Error('this session has no RPC manager, so a track cannot be read')
  // a visible region starts and ends within a base, and MafGetSequences leaves
  // out every base it would write at a fraction of a column
  const region = { ...within, start: Math.max(0, Math.floor(within.start)), end: Math.ceil(within.end) }
  const columns = region.end - region.start
  if (columns <= 0) throw new Error('that region has no columns in it')
  if (columns > MAF_COLUMN_LIMIT) {
    throw new Error(`that region is ${columns} columns; take ${MAF_COLUMN_LIMIT} or fewer`)
  }

  const sessionId = `xrate-maf-${trackId}`
  const rpcRegion = { ...region, assemblyName }
  const { samples: listed, treeNewick: tree, regionData } = (await rpcManager.call(sessionId, 'LinearMafGetAlignmentData', {
    sessionId,
    regions: [rpcRegion],
    adapterConfig,
  })) as MafRegion
  // the reference is one of the species and is read from the assembly instead
  const referenceSpecies = regionData.refSampleId
  const listedNames = new Set(listed.map((sample) => sample.name))
  const samples = listed.filter((sample) => sample.name !== referenceSpecies && !isCopy(sample.name, listedNames))
  const copies = listed.filter((sample) => isCopy(sample.name, listedNames)).length
  if (!samples.length) throw new Error(`"${conf.name || trackId}" reports no species in that region`)

  const assembly = session.assemblyManager?.get(assemblyName) as { configuration?: { sequence?: { adapter?: unknown } } } | undefined
  const sequenceAdapter = plain(assembly?.configuration?.sequence?.adapter)
  if (!sequenceAdapter) throw new Error(`the assembly "${assemblyName}" has no sequence to anchor the alignment on`)

  // the rows and the reference they are aligned to are two fetches that do not
  // wait on each other
  const [sequences, referenceSequence] = (await Promise.all([
    rpcManager.call(sessionId, 'MafGetSequences', {
      sessionId,
      regions: [rpcRegion],
      adapterConfig,
      samples,
      // every residue written out, not a dot where it matches the reference
      showAllLetters: true,
      // keep the columns the reference's, so a column is a genome position
      includeInsertions: false,
    }),
    rpcManager.call(sessionId, 'CoreGetSequence', { region: rpcRegion, adapterConfig: sequenceAdapter }),
  ])) as [{ rows?: unknown } | undefined, unknown]
  const rows = sequences?.rows

  if (!Array.isArray(rows) || rows.length !== samples.length) {
    throw new Error(`"${conf.name || trackId}" answered ${Array.isArray(rows) ? rows.length : 'nothing'} rows for ${samples.length} species`)
  }
  if (typeof referenceSequence !== 'string' || !referenceSequence.length) {
    throw new Error(`the assembly "${assemblyName}" returned no sequence for that region`)
  }

  // the rows a species is absent from are all gaps, which tells the analyses
  // nothing
  const absent: string[] = []
  const taken = new Set<string>()
  const names = [stockholmName(`${region.refName}/${region.start + 1}-${region.end}`, taken, true)]
  // one case throughout: the track's rows arrive lowercased, and a reference
  // is often soft-masked, which xrate has no notion of
  const kept = [referenceSequence.toUpperCase()]
  // the tree names its leaves by species, and a row is named by the label the
  // track shows; the reference's leaf is the row read from the assembly
  const leaves = new Map<string, string>()
  if (referenceSpecies !== undefined) leaves.set(referenceSpecies, names[0]!)
  for (const [i, sample] of samples.entries()) {
    const row = String(rows[i] ?? '').toUpperCase()
    if (!/[^-.\s]/.test(row)) {
      absent.push(sample.label || sample.name)
      continue
    }
    const name = stockholmName(sample.label || sample.name, taken)
    leaves.set(sample.name, name)
    names.push(name)
    kept.push(row)
  }
  if (kept.length < 2) throw new Error(`no species of "${conf.name || trackId}" is aligned in that region`)

  const width = Math.max(...kept.map((row) => row.length))
  const alignment: Alignment = {
    names,
    // the reference may be shorter than the region at the end of a contig
    rows: kept.map((row) => row.padEnd(width, '-')),
  }

  // The track's tree is of every species it holds, so it is cut down to the
  // rows of this region. Its shape is what is worth having: the branch
  // lengths were fitted to the whole alignment under another model, so xrate
  // refits them to this region under the analysis's own.
  const trackName = conf.name || trackId
  const topology = tree ? pruneTree(tree, leaves) : undefined
  if (topology) {
    alignment.topology = topology
    alignment.topologyFrom = `${trackName} track`
  }

  const notes = [`${names.length} rows, ${width} columns from ${trackName}`]
  if (absent.length) notes.push(`not in this region: ${absent.join(', ')}`)
  if (copies) notes.push(`${copies} duplicated ${copies === 1 ? 'row' : 'rows'} left out`)
  if (topology) notes.push('the shape of the track\u2019s tree, with branch lengths fitted to this region')
  else if (tree) {
    // naming them is what tells a configuration problem, such as a tree of
    // UCSC's names over a track of its own, from a region that simply has
    // fewer species in it than the tree
    const { readable, missing } = leavesPresent(tree, [...leaves.keys()])
    const why = !readable
      ? 'cannot be read'
      : missing.length
        ? `does not name ${missing.join(', ')}`
        : 'leaves fewer than two of these rows'
    notes.push(`the track\u2019s tree ${why}, so one is estimated from this region`)
  } else notes.push('no tree on the track, so one is estimated')
  // the contig as the genome names it, which the row's name need not be
  const reference = { row: names[0]!, refName: region.refName, start: region.start + 1, reverse: false }
  return { alignment, reference, note: notes.join('; ') }
}
