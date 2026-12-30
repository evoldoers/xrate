// Newick trees: parsing, writing, and cutting one down to a set of leaves.
//
// A tree that comes with an alignment is a tree of everything the alignment
// could hold — every species of a whole-genome alignment track, say — while
// an analysis runs on the rows of one region, which is some of them under
// whatever names that region's rows were given. Pruning is what makes the
// one into the other.

export interface NewickNode {
  name?: string
  length?: number
  children: NewickNode[]
}

export function isLeaf(node: NewickNode) {
  return node.children.length === 0
}

/** Every leaf name, in the order they are written. */
export function leafNames(node: NewickNode): string[] {
  if (isLeaf(node)) return node.name === undefined ? [] : [node.name]
  return node.children.flatMap(leafNames)
}

const PUNCTUATION = '(),:;'

/**
 * Parse a Newick tree. Comments in square brackets, which is where NHX
 * annotations live, are dropped; a name in single quotes may hold anything,
 * with '' for a quote.
 */
export function parseNewick(text: string): NewickNode {
  let at = 0

  const skip = () => {
    for (;;) {
      if (at < text.length && /\s/.test(text[at]!)) at++
      else if (text[at] === '[') {
        const close = text.indexOf(']', at)
        if (close < 0) throw new Error('the tree has an unterminated comment')
        at = close + 1
      } else return
    }
  }

  const name = () => {
    skip()
    if (text[at] !== "'") {
      const from = at
      while (at < text.length && !PUNCTUATION.includes(text[at]!) && text[at] !== '[' && !/\s/.test(text[at]!)) at++
      return text.slice(from, at)
    }
    at++
    let quoted = ''
    for (;;) {
      if (at >= text.length) throw new Error('the tree has an unterminated quoted name')
      if (text[at] === "'") {
        if (text[at + 1] !== "'") break
        quoted += "'"
        at += 2
        continue
      }
      quoted += text[at]
      at++
    }
    at++
    return quoted
  }

  const node = (): NewickNode => {
    skip()
    const children: NewickNode[] = []
    if (text[at] === '(') {
      at++
      for (;;) {
        children.push(node())
        skip()
        if (text[at] === ',') {
          at++
          continue
        }
        if (text[at] === ')') {
          at++
          break
        }
        throw new Error(`the tree has "${text[at] ?? 'nothing'}" where a comma or a close bracket should be, at character ${at + 1}`)
      }
    }
    const label = name()
    let length: number | undefined
    skip()
    if (text[at] === ':') {
      at++
      skip()
      const from = at
      while (at < text.length && !PUNCTUATION.includes(text[at]!) && !/\s/.test(text[at]!)) at++
      const written = text.slice(from, at)
      length = Number(written)
      if (!Number.isFinite(length)) throw new Error(`the tree has "${written}" where a branch length should be`)
    }
    return { ...(label ? { name: label } : {}), ...(length === undefined ? {} : { length }), children }
  }

  const root = node()
  skip()
  if (text[at] === ';') at++
  skip()
  if (at < text.length) throw new Error(`the tree has "${text.slice(at, at + 20)}" after its end`)
  if (!root.children.length && root.name === undefined) throw new Error('the tree is empty')
  return root
}

function quote(name: string) {
  return /[\s(),:;'[\]]/.test(name) ? `'${name.replaceAll("'", "''")}'` : name
}

export function writeNewick(node: NewickNode, root = true): string {
  const inner = node.children.length ? `(${node.children.map((child) => writeNewick(child, false)).join(',')})` : ''
  const label = node.name === undefined ? '' : quote(node.name)
  const length = node.length === undefined || root ? '' : `:${node.length}`
  return `${inner}${label}${length}${root ? ';' : ''}`
}

// Two branch lengths in series, where a node between them is taken out. An
// absent length is not a zero: it is a tree that does not give lengths, and
// summing it as zero would make up a number.
function joined(above: number | undefined, below: number | undefined) {
  if (above === undefined) return below
  if (below === undefined) return above
  // to more digits than a branch length carries, which keeps the sum of two
  // of them from reading as 0.15000000000000002
  return Number((above + below).toPrecision(12))
}

function pruned(node: NewickNode, keep: Map<string, string>): NewickNode | undefined {
  if (isLeaf(node)) {
    const name = node.name === undefined ? undefined : keep.get(node.name)
    return name === undefined ? undefined : { ...node, name }
  }
  const children = node.children.map((child) => pruned(child, keep)).filter((child): child is NewickNode => child !== undefined)
  if (!children.length) return undefined
  // a node with one child left says nothing about how the tree branches: its
  // child takes its place, and the two branches become one
  if (children.length === 1) {
    const only = children[0]!
    return { ...only, length: joined(node.length, only.length) }
  }
  // an internal name does not survive: a node that took another's place can
  // carry neither name honestly, and a support value is about a split that
  // pruning may have changed
  return { length: node.length, children }
}

/**
 * The tree over just the named leaves, under the names they are given here:
 * the leaves not named are dropped, and every node left with one child is
 * taken out, its branch joined to its child's.
 *
 * Undefined when fewer than two of the leaves are in the tree, which is no
 * tree at all, or when the tree cannot be read.
 */
export function pruneTree(tree: string, keep: Map<string, string>): string | undefined {
  let root: NewickNode
  try {
    root = parseNewick(tree)
  } catch {
    return undefined
  }
  const kept = pruned(root, keep)
  if (!kept || leafNames(kept).length < 2) return undefined
  return writeNewick({ ...kept, length: undefined })
}

/**
 * Which of the names are leaves of the tree and which are not, and whether
 * the tree could be read at all: a tree that cannot be read names nothing,
 * which is not the same as a tree that names other species.
 */
export function leavesPresent(tree: string, names: string[]) {
  let leaves: Set<string>
  try {
    leaves = new Set(leafNames(parseNewick(tree)))
  } catch {
    return { readable: false, present: [], missing: names }
  }
  return {
    readable: true,
    present: names.filter((name) => leaves.has(name)),
    missing: names.filter((name) => !leaves.has(name)),
  }
}
