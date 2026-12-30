import { describe, expect, it } from 'vitest'

import { parseAlignment, referencePositions, toStockholm } from '../src/core/alignment'
import { parseRowName } from '../src/core/annotations'
import { MAF_COLUMN_LIMIT, mafAlignment, mafTracks } from '../src/XrateAnalysisView/mafAlignment'

const REFERENCE = 'ACGTACGTAC'

const ROWS: Record<string, string> = {
  GRCh38: REFERENCE,
  panTro4: 'ACGTACGTAC',
  mm10: 'ACG-ACGTAT',
  rn5: 'ACGTACCTAC',
}

// A session of JBrowse 5 holding one whole-genome alignment track, and an
// assembly to read the reference from. The RPC methods answer the way JBrowse's
// do: LinearMafGetAlignmentData lists the species with the track's tree and
// says which is the reference, and MafGetSequences returns an object whose rows
// answer the samples it was given by name. test/e2e.mjs asks JBrowse itself.
function session(options: {
  sources?: { name: string; label?: string }[]
  rows?: Record<string, string>
  reference?: string
  tree?: string
  // the species the parser read as the reference, if the track lists it
  refSampleId?: string | null
  adapter?: string
  dropRow?: boolean
  calls?: { method: string; args: Record<string, unknown> }[]
} = {}) {
  const rows = options.rows ?? ROWS
  return {
    tracks: [
      {
        trackId: 'hg38.100way',
        type: 'MafTrack',
        name: '100-way alignment',
        adapter: { type: options.adapter ?? 'BigMafAdapter' },
      },
      { trackId: 'genes', type: 'FeatureTrack', name: 'Genes', adapter: { type: 'Gff3TabixAdapter' } },
    ],
    assemblyManager: {
      get: (name: string) =>
        name === 'hg38' ? { configuration: { sequence: { adapter: { type: 'BgzipFastaAdapter' } } } } : undefined,
    },
    rpcManager: {
      call: (_sessionId: string, method: string, args: Record<string, unknown>) => {
        options.calls?.push({ method, args })
        if (method === 'LinearMafGetAlignmentData') {
          return Promise.resolve({
            samples: options.sources ?? Object.keys(ROWS).map((name) => ({ name, label: name })),
            treeNewick: options.tree,
            regionData: { refSampleId: options.refSampleId === null ? undefined : 'GRCh38' },
          })
        }
        if (method === 'MafGetSequences') {
          const asked = (args.samples as { name: string }[]).map(({ name }) => rows[name] ?? '----------')
          return Promise.resolve({ rows: options.dropRow ? asked.slice(1) : asked, colToGenomePos: [], regionStartCols: [0] })
        }
        if (method === 'CoreGetSequence') return Promise.resolve(options.reference ?? REFERENCE)
        return Promise.reject(new Error(`no such method ${method}`))
      },
    },
  }
}

const region = { refName: 'chr1', start: 1000, end: 1010 }

describe('alignments from a whole-genome alignment track', () => {
  it('offers the alignment tracks of the session and no others', () => {
    expect(mafTracks(session())).toEqual([{ trackId: 'hg38.100way', name: '100-way alignment' }])
    expect(mafTracks({ tracks: [] })).toEqual([])
    expect(mafTracks({ tracks: [{ trackId: 'genes', adapter: { type: 'Gff3TabixAdapter' } }] })).toEqual([])
  })

  it.each(['BigMafAdapter', 'MafTabixAdapter', 'BgzipMafAdapter', 'BgzipTaffyAdapter'])('offers a track of %s', (adapter) => {
    expect(mafTracks(session({ adapter }))).toHaveLength(1)
  })

  it('puts the reference first and the species after it', async () => {
    const { alignment, reference, note } = await mafAlignment(session(), 'hg38.100way', region, 'hg38')
    // the row name carries the coordinates, so the view reads the reference
    // position off it as it does for a file
    expect(reference).toEqual({ row: 'chr1/1001-1010', refName: 'chr1', start: 1001, reverse: false })
    expect(alignment.names).toEqual(['chr1/1001-1010', 'panTro4', 'mm10', 'rn5'])
    expect(alignment.rows).toEqual(['ACGTACGTAC', 'ACGTACGTAC', 'ACG-ACGTAT', 'ACGTACCTAC'])
    expect(note).toMatch(/4 rows, 10 columns from 100-way alignment/)
  })

  it('asks for every residue, in the reference\u2019s own columns', async () => {
    const calls: { method: string; args: Record<string, unknown> }[] = []
    await mafAlignment(session({ calls }), 'hg38.100way', region, 'hg38')
    const sequences = calls.find((c) => c.method === 'MafGetSequences')!
    // a dot for a residue that matches the reference would be read as a gap,
    // and a column that is not a reference base has no genome position
    expect(sequences.args.showAllLetters).toBe(true)
    expect(sequences.args.includeInsertions).toBe(false)
    expect(sequences.args.regions).toEqual([{ ...region, assemblyName: 'hg38' }])
    // configurations go over RPC as data, not as nodes of the session's tree
    expect(sequences.args.adapterConfig).toMatchObject({ type: 'BigMafAdapter' })
    expect(calls.find((c) => c.method === 'CoreGetSequence')!.args.adapterConfig).toEqual({ type: 'BgzipFastaAdapter' })
    // the rows are matched by name, and the reference is not one of them
    expect(sequences.args.samples).toEqual(['panTro4', 'mm10', 'rn5'].map((name) => ({ name, label: name })))
  })

  it('asks for whole bases, whatever the view shows', async () => {
    const calls: { method: string; args: Record<string, unknown> }[] = []
    const visible = { ...region, start: 1000.6, end: 1009.4 }
    const { reference } = await mafAlignment(session({ calls }), 'hg38.100way', visible, 'hg38')
    expect(reference).toEqual({ row: 'chr1/1001-1010', refName: 'chr1', start: 1001, reverse: false })
    for (const { args } of calls.filter((c) => c.args.regions)) {
      expect(args.regions).toEqual([{ ...region, assemblyName: 'hg38' }])
    }
  })

  it('keeps every species when the track leaves the reference out', async () => {
    // panTro4 has the reference's bases here and is still a species of its own
    const sources = [{ name: 'panTro4' }, { name: 'mm10' }, { name: 'rn5' }]
    const unlisted = session({ sources, refSampleId: null })
    const { alignment } = await mafAlignment(unlisted, 'hg38.100way', region, 'hg38')
    expect(alignment.names).toEqual(['chr1/1001-1010', 'panTro4', 'mm10', 'rn5'])
  })

  it('leaves out the copies of a duplicated species, and says so', async () => {
    const sources = ['GRCh38', 'panTro4', 'mm10', 'mm10~2', 'rn5', 'odd~1'].map((name) => ({ name }))
    const rows = { ...ROWS, 'mm10~2': 'ACGTACGTTT', 'odd~1': 'ACGTACGTTT' }
    const { alignment, note } = await mafAlignment(session({ sources, rows }), 'hg38.100way', region, 'hg38')
    // a name of that shape with no species it is a copy of is only a name
    expect(alignment.names.slice(1)).toEqual(['panTro4', 'mm10', 'rn5', 'odd~1'])
    expect(note).toMatch(/1 duplicated row left out/)
  })

  it('takes the label of a species that has one', async () => {
    const sources = [{ name: 'panTro4', label: 'chimp' }, { name: 'mm10', label: 'mouse' }, { name: 'rn5' }]
    const { alignment } = await mafAlignment(session({ sources }), 'hg38.100way', region, 'hg38')
    expect(alignment.names.slice(1)).toEqual(['chimp', 'mouse', 'rn5'])
  })

  it('makes every name one Stockholm can carry, and keeps them distinct', async () => {
    const sources = [
      { name: 'panTro4', label: 'Pan troglodytes' },
      { name: 'mm10', label: 'Pan troglodytes' },
      { name: 'rn5', label: 'mm10/1-99' },
    ]
    const { alignment } = await mafAlignment(session({ sources }), 'hg38.100way', region, 'hg38')
    // a name with a space in it would be two fields of a Stockholm line, and a
    // name shaped like coordinates would be read as a reference position
    expect(alignment.names.slice(1)).toEqual(['Pan_troglodytes', 'Pan_troglodytes_2', 'mm10/1-99_'])
  })

  it('takes the punctuation of a tree out of a name', async () => {
    const sources = [{ name: 'panTro4', label: 'Chimp (panTro4)' }, { name: 'mm10' }, { name: 'rn5' }]
    const { alignment } = await mafAlignment(session({ sources }), 'hg38.100way', region, 'hg38')
    expect(alignment.names[1]).toBe('Chimp_panTro4_')
    expect(parseAlignment(toStockholm(alignment))!.names).toEqual(alignment.names)
  })

  it('leaves out a species that is not aligned in the region', async () => {
    const { alignment, note } = await mafAlignment(
      session({ rows: { ...ROWS, mm10: '----------' } }),
      'hg38.100way',
      region,
      'hg38',
    )
    // an all-gap row tells the analyses nothing and leaves the tree a branch
    // it cannot place
    expect(alignment.names).toEqual(['chr1/1001-1010', 'panTro4', 'rn5'])
    expect(note).toMatch(/not in this region: mm10/)
  })

  it('squares off a reference that runs out at the end of a contig', async () => {
    const { alignment } = await mafAlignment(session({ reference: 'ACGTAC' }), 'hg38.100way', region, 'hg38')
    expect(alignment.rows.map((row) => row.length)).toEqual([10, 10, 10, 10])
    expect(alignment.rows[0]).toBe('ACGTAC----')
  })

  it('estimates a tree when the track has none', async () => {
    const { alignment, note } = await mafAlignment(session(), 'hg38.100way', region, 'hg38')
    expect(alignment.tree).toBeUndefined()
    expect(note).toMatch(/no tree on the track, so one is estimated/)
  })

  it('takes the shape of the track\u2019s tree, under the names of these rows', async () => {
    const tree = '((GRCh38:0.1,panTro4:0.12):0.05,(mm10:0.3,rn5:0.28):0.07);'
    const { alignment, note } = await mafAlignment(session({ tree }), 'hg38.100way', region, 'hg38')
    // the reference's leaf becomes the row read from the assembly, and the
    // species keep the names their rows were given
    expect(alignment.topology).toBe('((chr1/1001-1010:0.1,panTro4:0.12):0.05,(mm10:0.3,rn5:0.28):0.07);')
    expect(alignment.topologyFrom).toBe('100-way alignment track')
    // the lengths are a whole-genome fit under another model, so they are not
    // the tree to run on
    expect(alignment.tree).toBeUndefined()
    expect(note).toMatch(/the shape of the track\u2019s tree, with branch lengths fitted to this region/)
    // the view holds the alignment as Stockholm text, so the shape has to
    // survive a round trip through it
    const text = toStockholm(alignment)
    expect(text).toContain('#=GF TOPOLOGY  ((chr1/1001-1010:0.1,panTro4:0.12):0.05,(mm10:0.3,rn5:0.28):0.07);')
    // the tag is longer than the names, so it takes one space and does not
    // widen every row of the file
    expect(text).toContain('#=GF TOPOLOGY_FROM 100-way alignment track')
    expect(text).toContain('chr1/1001-1010 ACGTACGTAC')
    expect(text).not.toContain('#=GF NH')
    const again = parseAlignment(text)
    expect(again.topology).toBe(alignment.topology)
    expect(again.topologyFrom).toBe('100-way alignment track')
    expect(again.tree).toBeUndefined()
  })

  it('cuts the tree down to the species the region has', async () => {
    const tree = '((GRCh38:0.1,panTro4:0.12):0.05,(mm10:0.3,rn5:0.28):0.07);'
    const { alignment } = await mafAlignment(
      session({ tree, rows: { ...ROWS, mm10: '----------' } }),
      'hg38.100way',
      region,
      'hg38',
    )
    // mm10 is not aligned here, so its leaf goes and rn5 takes its parent's
    // place, the two branches joining
    expect(alignment.topology).toBe('((chr1/1001-1010:0.1,panTro4:0.12):0.05,rn5:0.35);')
  })

  it('names the rows a tree does not have, which is what tells a wrong tree', async () => {
    // a tree of UCSC's names over a track that uses its own
    const { alignment, note } = await mafAlignment(
      session({ tree: '((hg38:0.1,chimp:0.12):0.05,(mouse:0.3,rat:0.28):0.07);' }),
      'hg38.100way',
      region,
      'hg38',
    )
    expect(alignment.topology).toBeUndefined()
    expect(note).toMatch(/the track\u2019s tree does not name GRCh38, panTro4, mm10, rn5, so one is estimated/)
  })

  it('says a tree it cannot read cannot be read', async () => {
    // not that it names other species, which is a different thing to fix
    const { alignment, note } = await mafAlignment(session({ tree: '((GRCh38:0.1,panTro4:0.1);' }), 'hg38.100way', region, 'hg38')
    expect(alignment.topology).toBeUndefined()
    expect(note).toMatch(/the track\u2019s tree cannot be read, so one is estimated from this region/)
  })

  it('still takes the shape when the track does not list the reference', async () => {
    const tree = '((panTro4:0.12,mm10:0.3):0.05,rn5:0.28);'
    const { alignment } = await mafAlignment(session({ tree, refSampleId: null }), 'hg38.100way', region, 'hg38')
    // with no reference species named, the reference row is not in the tree
    // and xrate roots the fitted tree itself
    expect(alignment.topology).toBe('((panTro4:0.12,mm10:0.3):0.05,rn5:0.28);')
  })

  it('takes a contig and species of any name', async () => {
    // xrate leaves out a row with a # in its name, and a tree cannot name one with a :
    const contig = { refName: 'HLA-A*01:01#1', start: 1000, end: 1010 }
    const sources = [{ name: 'GRCh38' }, { name: 'panTro4', label: 'HG002#1' }, { name: 'mm10' }, { name: 'rn5' }]
    const { alignment, reference } = await mafAlignment(session({ sources }), 'hg38.100way', contig, 'hg38')
    expect(alignment.names.slice(0, 2)).toEqual(['HLA-A*01_01_1/1001-1010', 'HG002_1'])
    expect(reference).toEqual({ row: 'HLA-A*01_01_1/1001-1010', refName: 'HLA-A*01:01#1', start: 1001, reverse: false })
    expect(parseAlignment(toStockholm(alignment))!.names).toEqual(alignment.names)
  })

  it('does not ask for bases before the start of a contig', async () => {
    const { reference } = await mafAlignment(session(), 'hg38.100way', { ...region, start: -3.5, end: 10 }, 'hg38')
    expect(reference.start).toBe(1)
  })

  it('gives every column a genome position, through the text the view holds', async () => {
    const { alignment, reference } = await mafAlignment(session(), 'hg38.100way', region, 'hg38')
    // the view keeps the alignment as Stockholm and reads it back, as it does
    // for one that came from a file
    const reread = parseAlignment(toStockholm(alignment))!
    expect(reread.names).toEqual(alignment.names)
    expect(reread.rows).toEqual(alignment.rows)
    // the row name is where the reference position comes from, and because the
    // insertions are left out every column is one base of the reference
    const coordinates = parseRowName(reference.row)!
    expect(coordinates).toEqual({ refName: 'chr1', start: 1001, reverse: false })
    const positions = referencePositions(reread, { row: reference.row, ...coordinates })
    expect([...positions]).toEqual([1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009])
  })

  it('says what it cannot do', async () => {
    await expect(mafAlignment(session(), 'nowhere', region, 'hg38')).rejects.toThrow(/no track "nowhere"/)
    await expect(mafAlignment(session(), 'genes', region, 'hg38')).rejects.toThrow(/not a whole-genome alignment track/)
    await expect(mafAlignment(session(), 'hg38.100way', { ...region, end: 1000 }, 'hg38')).rejects.toThrow(/no columns/)
    await expect(
      mafAlignment(session(), 'hg38.100way', { ...region, end: region.start + MAF_COLUMN_LIMIT + 1 }, 'hg38'),
    ).rejects.toThrow(new RegExp(`take ${MAF_COLUMN_LIMIT} or fewer`))
    // an assembly the session does not hold has no sequence to anchor on
    await expect(mafAlignment(session(), 'hg38.100way', region, 'mm10')).rejects.toThrow(/no sequence to anchor/)
    await expect(mafAlignment(session({ reference: '' }), 'hg38.100way', region, 'hg38')).rejects.toThrow(/returned no sequence/)
    // a track that answers a different number of rows than it has species
    // cannot be paired up with them
    await expect(mafAlignment(session({ dropRow: true }), 'hg38.100way', region, 'hg38')).rejects.toThrow(/2 rows for 3 species/)
    await expect(
      mafAlignment(session({ rows: { GRCh38: REFERENCE } }), 'hg38.100way', region, 'hg38'),
    ).rejects.toThrow(/no species .* is aligned in that region/)
  })
})
