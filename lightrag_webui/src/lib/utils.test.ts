import { describe, expect, test } from 'bun:test'
import { queryWeight } from './utils'

/**
 * `queryWeight` mirrors `lightrag/query_validation.py`. If the two drift, the
 * UI either blocks a query the server would accept or lets one through only for
 * it to come back as a 400 — so these cases pin the shared contract.
 */
describe('queryWeight', () => {
  test('counts ASCII characters one each', () => {
    expect(queryWeight('abc')).toBe(3)
    // Whitespace carries no signal, so "what is rag" counts 9 letters.
    expect(queryWeight('what is rag')).toBe(9)
  })

  test('counts a CJK character as two', () => {
    // A two-character Chinese word is a complete query and must clear the
    // minimum of 3; a bare length check would reject it.
    expect(queryWeight('红烧')).toBe(4)
    expect(queryWeight('知识图谱')).toBe(8)
  })

  test('ignores whitespace', () => {
    expect(queryWeight('   ')).toBe(0)
    expect(queryWeight(' a ')).toBe(1)
    expect(queryWeight('a b')).toBe(2)
  })

  test('trims before measuring', () => {
    expect(queryWeight('  ab  ')).toBe(2)
  })

  test('rejects single ASCII character under the retrieval minimum', () => {
    expect(queryWeight('a')).toBeLessThan(3)
  })

  test('accepts two-character Chinese under the retrieval minimum', () => {
    expect(queryWeight('红烧')).toBeGreaterThanOrEqual(3)
  })

  test('covers CJK extensions beyond the BMP', () => {
    // U+20000 is CJK Extension B; a per-codepoint table would miss it.
    expect(queryWeight('\u{20000}\u{20001}')).toBe(4)
  })

  test('counts Japanese kana as wide', () => {
    expect(queryWeight('テスト')).toBe(6)
  })

  test('counts Hangul as wide', () => {
    expect(queryWeight('한글')).toBe(4)
  })

  test('handles an empty string', () => {
    expect(queryWeight('')).toBe(0)
  })
})
