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
  // Only an instance that has actually opened may release the lock. A dialog
  // that mounts closed would otherwise arm the watchdog immediately, and its
  // first tick can land while ANOTHER dialog is still animating in -- before
  // that dialog's own `data-state="open"` node exists -- and clear a lock that
  // is legitimately held.
  const hasOpened = React.useRef(false)

  React.useEffect(() => {
    if (open) {
      hasOpened.current = true
      return
    }
    if (!hasOpened.current) return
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
