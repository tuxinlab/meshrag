import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import { StoreApi, UseBoundStore } from 'zustand'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function randomColor() {
  const digits = '0123456789abcdef'
  let code = '#'
  for (let i = 0; i < 6; i++) {
    code += digits.charAt(Math.floor(Math.random() * 16))
  }
  return code
}

export function errorMessage(error: any) {
  return error instanceof Error ? error.message : `${error}`
}

/**
 * Creates a throttled function that limits how often the original function can be called
 * @param fn The function to throttle
 * @param delay The delay in milliseconds
 * @returns A throttled version of the function
 */
export function throttle<T extends (...args: any[]) => any>(fn: T, delay: number): (...args: Parameters<T>) => void {
  let lastCall = 0
  let timeoutId: ReturnType<typeof setTimeout> | null = null

  return function(this: any, ...args: Parameters<T>) {
    const now = Date.now()
    const remaining = delay - (now - lastCall)

    if (remaining <= 0) {
      // If enough time has passed, execute the function immediately
      if (timeoutId) {
        clearTimeout(timeoutId)
        timeoutId = null
      }
      lastCall = now
      fn.apply(this, args)
    } else if (!timeoutId) {
      // If not enough time has passed, set a timeout to execute after the remaining time
      timeoutId = setTimeout(() => {
        lastCall = Date.now()
        timeoutId = null
        fn.apply(this, args)
      }, remaining)
    }
  }
}

type WithSelectors<S> = S extends { getState: () => infer T }
  ? S & { use: { [K in keyof T]: () => T[K] } }
  : never

export const createSelectors = <S extends UseBoundStore<StoreApi<object>>>(_store: S) => {
  const store = _store as WithSelectors<typeof _store>
  store.use = {}
  for (const k of Object.keys(store.getState())) {
    ;(store.use as any)[k] = () => store((s) => s[k as keyof typeof s])
  }

  return store
}

/**
 * Retrieval-weight of a query, in English-equivalent characters.
 *
 * Must stay in sync with `lightrag/query_validation.py`: a query needs a weight
 * of at least 3 to be worth sending to retrieval, and CJK characters count as
 * two because a two-character Chinese word carries roughly the same signal as a
 * three-letter English one. Blocks end where Unicode ends them, so every CJK
 * extension is covered without a per-codepoint table.
 *
 * Internal whitespace counts one, exactly as the server counts it. Dropping it
 * here would let the UI accept a query the server rejects with a 400.
 */
const WIDE_RANGES: ReadonlyArray<readonly [number, number]> = [
  [0x1100, 0x11ff], // Hangul Jamo
  [0x2e80, 0x33ff], // CJK radicals, Kangxi, symbols, kana, bopomofo, Hangul
  [0x3400, 0x4dbf], // CJK Unified Ideographs Extension A
  [0x4e00, 0x9fff], // CJK Unified Ideographs
  [0xa960, 0xa97f], // Hangul Jamo Extended-A
  [0xac00, 0xd7ff], // Hangul Syllables and Jamo Extended-B
  [0xf900, 0xfaff], // CJK Compatibility Ideographs
  [0xfe30, 0xfe4f], // CJK Compatibility Forms
  [0xff00, 0xffee], // Halfwidth and Fullwidth Forms
  [0x16fe0, 0x16fff], // Ideographic Symbols and Punctuation
  [0x1aff0, 0x1b2ff], // Kana Extended-B/Supplement/Extended-A, Small Kana, Nushu
  [0x20000, 0x3fffd], // CJK planes 2 and 3 (extensions B-J and future)
]

export const queryWeight = (text: string): number => {
  let weight = 0
  for (const ch of text.trim()) {
    const code = ch.codePointAt(0) ?? 0
    const wide = WIDE_RANGES.some(([lo, hi]) => code >= lo && code <= hi)
    weight += wide ? 2 : 1
  }
  return weight
}

/**
 * Whether an /auth-status reply lets the UI sign in with the guest token.
 *
 * A guest token only proves anything on a server with no protection at all.
 * When an API key is configured the same token is refused with 403, so
 * auto-signing-in would drop the user into an app that fails every request;
 * the login page must collect the key instead.
 */
export interface AuthStatusLike {
  auth_configured: boolean
  access_token?: string
  api_key_required?: boolean
}

export const canAutoGuestLogin = <T extends AuthStatusLike>(
  status: T
): status is T & { access_token: string } =>
  !status.auth_configured && Boolean(status.access_token) && !status.api_key_required
