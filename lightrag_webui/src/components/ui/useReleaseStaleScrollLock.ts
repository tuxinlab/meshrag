import * as React from 'react'

/**
 * Keep a Radix dialog's scroll lock from outliving the dialog.
 *
 * While a dialog is open, Radix sets `pointer-events: none` on <body> (the
 * scroll lock) and clears it on close. When the close follows an action that
 * awaits the server -- creating or deleting a knowledge base -- the clear can
 * be missed, and <body> keeps `pointer-events: none`: the page looks normal
 * but every click lands on <html>, so the whole UI stops responding until a
 * reload. The library's cleanup is not something this app can fix, so the lock
 * is watched here instead.
 *
 * It only removes the exact value Radix set, and only when no dialog is open,
 * so it cannot fight a dialog that is still up.
 */
export function useReleaseStaleScrollLock(open: boolean | undefined): void {
  React.useEffect(() => {
    if (open) return
    let attempts = 0
    const timer = window.setInterval(() => {
      attempts += 1
      const stillOpen = document.querySelector(
        '[data-state="open"][role="dialog"], [data-state="open"][role="alertdialog"]'
      )
      const locked = document.body.style.pointerEvents === 'none'
      if (!stillOpen && locked) {
        document.body.style.pointerEvents = ''
        window.clearInterval(timer)
      } else if (attempts > 60) {
        window.clearInterval(timer)
      }
    }, 100)
    return () => window.clearInterval(timer)
  }, [open])
}
