// Reading, writing and pruning Newick trees.
import { describe, expect, it } from 'vitest'

import { leafNames, leavesPresent, parseNewick, pruneTree, writeNewick } from '../src/core/newick'

const keep = (...names: string[]) => new Map(names.map((name) => [name, name]))

describe('reading a tree', () => {
  it('reads names, lengths and nesting', () => {
    const root = parseNewick('((a:0.1,b:0.2)ab:0.05,(c:0.3,d:0.28):0.07);')
    expect(leafNames(root)).toEqual(['a', 'b', 'c', 'd'])
    expect(root.children).toHaveLength(2)
    expect(root.children[0]!.name).toBe('ab')
    expect(root.children[0]!.length).toBe(0.05)
    expect(root.children[0]!.children[1]).toEqual({ name: 'b', length: 0.2, children: [] })
  })

  it('reads a tree written over several lines, as a .nh file is', () => {
    expect(leafNames(parseNewick('((human:0.1,\n  chimp:0.12):0.05,\n (mouse:0.3,\n  rat:0.28):0.07);'))).toEqual([
      'human',
      'chimp',
      'mouse',
      'rat',
    ])
  })

  it('reads lengths in exponent form, and a tree with none', () => {
    expect(parseNewick('(a:1e-5,b:2.5E2);').children.map((c) => c.length)).toEqual([1e-5, 250])
    expect(parseNewick('(a,b);').children.map((c) => c.length)).toEqual([undefined, undefined])
  })

  it('reads a quoted name, and drops a comment', () => {
    expect(leafNames(parseNewick("('Homo sapiens':0.1,'it''s':0.2);"))).toEqual(['Homo sapiens', "it's"])
    expect(leafNames(parseNewick('(a[&&NHX:S=human]:0.1,b:0.2);'))).toEqual(['a', 'b'])
  })

  it('says what is wrong rather than guessing', () => {
    expect(() => parseNewick('((a,b);')).toThrow(/comma or a close bracket/)
    expect(() => parseNewick('(a:x,b);')).toThrow(/where a branch length should be/)
    expect(() => parseNewick('(a,b);(c,d);')).toThrow(/after its end/)
    expect(() => parseNewick('')).toThrow(/empty/)
  })

  it('writes back what it read', () => {
    for (const tree of ['((a:0.1,b:0.2):0.05,(c:0.3,d:0.28):0.07);', '(a,b,c);', "('a b':1,c:2);"]) {
      expect(writeNewick(parseNewick(tree))).toBe(tree)
    }
  })
})

describe('pruning a tree to a set of leaves', () => {
  it('drops the leaves that are not named', () => {
    expect(pruneTree('((a:0.1,b:0.2):0.05,(c:0.3,d:0.28):0.07);', keep('a', 'c', 'd'))).toBe('(a:0.15,(c:0.3,d:0.28):0.07);')
  })

  it('joins the branches of a node it takes out', () => {
    // b goes, so a's branch and its parent's become one: 0.1 + 0.05
    expect(pruneTree('((a:0.1,b:0.2):0.05,c:0.4);', keep('a', 'c'))).toBe('(a:0.15,c:0.4);')
    // and when a whole clade goes, the lengths join through it
    expect(pruneTree('(((a:0.1,b:0.2):0.05,c:0.4):0.5,d:0.6);', keep('c', 'd'))).toBe('(c:0.9,d:0.6);')
  })

  it('does not make up a length the tree never gave', () => {
    // joining a length to an absent one gives the length, not a sum with zero
    expect(pruneTree('((a,b):0.05,c:0.4);', keep('a', 'c'))).toBe('(a:0.05,c:0.4);')
    expect(pruneTree('((a:0.1,b):0.05,c);', keep('a', 'c'))).toBe('(a:0.15,c);')
    expect(pruneTree('((a,b),c);', keep('a', 'c'))).toBe('(a,c);')
  })

  it('renames the leaves it keeps', () => {
    // the names a row carries are not the names the tree gives its species
    expect(pruneTree('((human:0.1,chimp:0.12):0.05,(mouse:0.3,rat:0.28):0.07);', new Map([
      ['human', 'chrT/1001-1046'],
      ['mouse', 'mm10'],
      ['rat', 'rn6'],
    ]))).toBe('(chrT/1001-1046:0.15,(mm10:0.3,rn6:0.28):0.07);')
  })

  it('drops the length above the root, which is not a branch', () => {
    expect(pruneTree('((a:0.1,b:0.2):0.05,c:0.4):0.9;', keep('a', 'b', 'c'))).toBe('((a:0.1,b:0.2):0.05,c:0.4);')
    // the root is the one node left when a clade is all that survives
    expect(pruneTree('(((a:0.1,b:0.2):0.05,c:0.4):0.5,d:0.6);', keep('a', 'b'))).toBe('(a:0.1,b:0.2);')
  })

  it('leaves out an internal name, which pruning can make untrue', () => {
    // 0.9 is a support value for a split that is not in the pruned tree
    expect(pruneTree('((a:0.1,b:0.2)0.9:0.05,(c:0.3,d:0.4)0.8:0.07);', keep('a', 'c', 'd'))).toBe('(a:0.15,(c:0.3,d:0.4):0.07);')
  })

  it('gives nothing back where there is no tree to give', () => {
    expect(pruneTree('((a:0.1,b:0.2):0.05,c:0.4);', keep('a'))).toBeUndefined()
    expect(pruneTree('((a:0.1,b:0.2):0.05,c:0.4);', keep('x', 'y'))).toBeUndefined()
    expect(pruneTree('((a,b);', keep('a', 'b'))).toBeUndefined()
  })

  it('writes a tree xrate can read back', () => {
    const pruned = pruneTree('((human:0.1,chimp:0.12):0.05,(mouse:0.3,rat:0.28):0.07);', keep('human', 'mouse', 'rat'))!
    expect(leafNames(parseNewick(pruned))).toEqual(['human', 'mouse', 'rat'])
  })
})

describe('which rows a tree names', () => {
  it('separates the ones it has from the ones it has not', () => {
    expect(leavesPresent('((a:0.1,b:0.2):0.05,c:0.4);', ['a', 'c', 'x'])).toEqual({ readable: true, present: ['a', 'c'], missing: ['x'] })
    // an internal name is not a row the tree can place
    expect(leavesPresent('((a:0.1,b:0.2)ab:0.05,c:0.4);', ['ab']).missing).toEqual(['ab'])
    // a tree that cannot be read names nothing, which is not the same as a
    // tree that names other species
    expect(leavesPresent('((a,b);', ['a'])).toEqual({ readable: false, present: [], missing: ['a'] })
    expect(leavesPresent('(a,b);', ['a']).readable).toBe(true)
  })
})
