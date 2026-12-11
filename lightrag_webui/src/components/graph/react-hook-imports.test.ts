import { describe, expect, it } from 'vitest'
import { readFileSync, readdirSync, statSync } from 'node:fs'
import { join, relative } from 'node:path'

/**
 * A component that calls a React hook it never imported compiles fine: the
 * hook is just an unresolved global reference until that component renders,
 * and then the throw unmounts the whole tree — a black page, no message.
 *
 * That is exactly what shipped in PropertiesView: `DeletionButton` called
 * `useState` while the module imported only `useMemo`. The graph page worked
 * until a node was clicked, at which point the properties panel rendered for
 * the first time and blanked the application. A type-check and a build both
 * pass, so this scan is the cheap guard that a bundler cannot provide.
 */
const HOOKS = [
  'useState',
  'useEffect',
  'useMemo',
  'useCallback',
  'useRef',
  'useContext',
  'useReducer',
  'useLayoutEffect',
  'useId',
] as const

const SRC = join(import.meta.dirname, '..', '..')

function sourceFiles(dir: string): string[] {
  const out: string[] = []
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry)
    if (statSync(path).isDirectory()) {
      out.push(...sourceFiles(path))
    } else if (path.endsWith('.tsx') || path.endsWith('.ts')) {
      out.push(path)
    }
  }
  return out
}

/** The names a module brings into scope from `react`, by any import form. */
function importedReactNames(text: string): Set<string> {
  const names = new Set<string>()
  // Match one import statement at a time: the clause may span lines, but it
  // must not run past its own `from`, or it swallows the next import too
  // (`import { useCamera } from '@react-sigma/core'` followed by
  // `import { useEffect } from 'react'` would merge into one clause).
  const statementRe = /\bimport\s+([^;]*?)\s+from\s+['"][^'"]+['"]/g
  for (const statement of text.matchAll(statementRe)) {
    if (!/from\s+['"]react['"]/.test(statement[0])) continue
    const clause = statement[1]
    const defaultOrNs = clause.match(/^\s*(?:type\s+)?\*?\s*as\s+([A-Za-z_$][\w$]*)/)
    if (defaultOrNs) names.add(defaultOrNs[1])
    const plainDefault = clause.match(/^\s*(?:type\s+)?([A-Za-z_$][\w$]*)\s*(?:,|$)/)
    if (plainDefault) names.add(plainDefault[1])
    // A side-effect import (`import 'react'`) brings no names.
    const braced = clause.match(/\{([\s\S]*)\}/)
    if (braced) {
      for (const part of braced[1].split(',')) {
        const name = part.trim().replace(/^type\s+/, '').split(/\s+as\s+/)[0].trim()
        if (name) names.add(name)
      }
    }
  }
  return names
}

describe('React hook imports', () => {
  it('every module that calls a React hook imports it', () => {
    const offenders: string[] = []
    for (const path of sourceFiles(SRC)) {
      // This guard itself names the hooks; it is not a React module.
      if (path.endsWith('react-hook-imports.test.ts')) continue
      // CRLF files would leave a stray carriage return on every parsed name.
      const text = readFileSync(path, 'utf-8').replace(/\r\n/g, '\n')
      const imported = importedReactNames(text)
      const usesNamespace = [...imported].some((name) => /^[A-Z]/.test(name))
      for (const hook of HOOKS) {
        // A bare call `useState(...)`, or a namespace call `React.useState(...)`
        // whose namespace import is present, both resolve at runtime.
        const bareCall = new RegExp(`(?<!\\w)(?<!\\.)${hook}\\s*\\(`, 'g')
        const nsCall = new RegExp(`\\b[A-Za-z_$][\\w$]*\\.${hook}\\s*\\(`, 'g')
        const bareUses = [...text.matchAll(bareCall)].some((call) => {
          const before = text.slice(0, call.index)
          const lineStart = before.lastIndexOf('\n') + 1
          const lineEnd = text.indexOf('\n', call.index)
          const line = text.slice(lineStart, lineEnd === -1 ? text.length : lineEnd)
          return !/^\s*import\b/.test(line)
        })
        if (bareUses && !imported.has(hook)) {
          offenders.push(`${relative(SRC, path)}: ${hook}`)
          break
        }
        const nsUses = [...text.matchAll(nsCall)].length > 0
        if (nsUses && !usesNamespace) {
          offenders.push(`${relative(SRC, path)}: namespace ${hook}`)
          break
        }
      }
    }
    expect(offenders).toEqual([])
  })
})
