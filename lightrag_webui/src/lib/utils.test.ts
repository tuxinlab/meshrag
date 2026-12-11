import { describe, expect, test } from 'bun:test'
import { canAutoGuestLogin, queryWeight } from './utils'

/**
 * `queryWeight` mirrors `lightrag/query_validation.py`. If the two drift, the
 * UI either blocks a query the server would accept or lets one through only for
 * it to come back as a 400 — so these cases pin the shared contract.
 *
 * `test_the_frontend_range_table_matches_this_one` in
 * `tests/test_query_validation.py` parses the WIDE_RANGES literal out of
 * `src/lib/utils.ts` and asserts it equals the Python table, so changing one
 * side alone fails a test instead of surfacing as a 400 in production.
 */
describe('queryWeight', () => {
  test('counts ASCII characters one each', () => {
    expect(queryWeight('abc')).toBe(3)
    // Internal whitespace counts one, matching the server: 9 letters + 2 spaces.
    expect(queryWeight('what is rag')).toBe(11)
  })

  test('counts a CJK character as two', () => {
    // A two-character Chinese word is a complete query and must clear the
    // minimum of 3; a bare length check would reject it.
    expect(queryWeight('红烧')).toBe(4)
    expect(queryWeight('知识图谱')).toBe(8)
  })

  test('counts internal whitespace as one, like the server', () => {
    expect(queryWeight('   ')).toBe(0) // trimmed away entirely
    expect(queryWeight(' a ')).toBe(1)
    expect(queryWeight('a b')).toBe(3)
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

  test('counts Hangul syllables as wide', () => {
    expect(queryWeight('한글')).toBe(4)
  })

  test('counts Hangul Jamo as wide', () => {
    // U+1100 starts Hangul Jamo. An earlier table ended the block early, so
    // Korean medial and final jamo weighed one instead of two.
    expect(queryWeight('\u1100\u1161')).toBe(4)
  })

  test('counts ideographic symbols and kana extensions as wide', () => {
    expect(queryWeight('\u{16FE0}\u{1B000}')).toBe(4)
  })

  test('handles an empty string', () => {
    expect(queryWeight('')).toBe(0)
  })
})

describe('canAutoGuestLogin', () => {
  test('a truly open server auto-signs in', () => {
    expect(canAutoGuestLogin({ auth_configured: false, access_token: 't' })).toBe(true)
  })

  test('an API-key server must not auto-sign in, even with a guest token', () => {
    // The guest token is issued but refused with 403 on every request, so
    // signing in silently would leave the UI unable to load anything.
    expect(
      canAutoGuestLogin({ auth_configured: false, access_token: 't', api_key_required: true })
    ).toBe(false)
  })

  test('a server with accounts never auto-signs in', () => {
    expect(canAutoGuestLogin({ auth_configured: true })).toBe(false)
  })

  test('a reply without a token cannot auto-sign in', () => {
    expect(canAutoGuestLogin({ auth_configured: false })).toBe(false)
  })
})
