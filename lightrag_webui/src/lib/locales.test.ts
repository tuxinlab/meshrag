import { describe, expect, test } from 'bun:test'

import ar from '../locales/ar.json'
import de from '../locales/de.json'
import en from '../locales/en.json'
import fr from '../locales/fr.json'
import ja from '../locales/ja.json'
import ko from '../locales/ko.json'
import ru from '../locales/ru.json'
import uk from '../locales/uk.json'
import vi from '../locales/vi.json'
import zh from '../locales/zh.json'
import zhTW from '../locales/zh_TW.json'

/**
 * A locale file that lacks a key silently falls back to English, so a missing
 * translation never fails a build: it just shows the wrong language to a user
 * who picked another one. Several keys had drifted this way (the retrieval
 * panel's "hit chunks" label was absent from every file, including English, so
 * Chinese users saw the raw fallback). Comparing against English keeps every
 * file in step.
 */
const locales: Record<string, unknown> = {
  ar,
  de,
  en,
  fr,
  ja,
  ko,
  ru,
  uk,
  vi,
  zh,
  zh_TW: zhTW
}

const flatten = (value: unknown, prefix = ''): string[] => {
  if (value === null || typeof value !== 'object') {
    return [prefix]
  }
  return Object.entries(value as Record<string, unknown>).flatMap(([key, child]) =>
    flatten(child, prefix ? `${prefix}.${key}` : key)
  )
}

describe('translation files', () => {
  const reference = new Set(flatten(en))

  test('the English file is non-empty', () => {
    // A broken import (empty object) would make every other file trivially
    // "complete", so pin a floor.
    expect(reference.size).toBeGreaterThan(300)
  })

  for (const [language, translations] of Object.entries(locales)) {
    test(`${language} defines every key English defines`, () => {
      const keys = new Set(flatten(translations))
      const missing = [...reference].filter((key) => !keys.has(key)).sort()
      expect(missing).toEqual([])
    })

    test(`${language} has no empty values`, () => {
      const walk = (value: unknown, path = ''): string[] => {
        if (typeof value === 'string') {
          return value.trim() === '' ? [path] : []
        }
        if (value === null || typeof value !== 'object') {
          return []
        }
        return Object.entries(value as Record<string, unknown>).flatMap(([key, child]) =>
          walk(child, path ? `${path}.${key}` : key)
        )
      }
      expect(walk(translations)).toEqual([])
    })
  }
})
