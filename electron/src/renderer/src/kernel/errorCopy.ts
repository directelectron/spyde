/**
 * errorCopy.ts — the plain text an error's Copy button puts on the clipboard.
 *
 * A copied error carries what a maintainer asks for first: the message, the
 * traceback, and the versions. A backend error brings its traceback and the
 * Python-side versions in `details` (spyde/backend/error_details.py). An error
 * raised in the interface has no Python traceback, so it is given the versions
 * the backend sent with `ready` instead. Either way the interface's own line
 * (SpyDE app, Electron, Chrome) is appended, since only the renderer knows it.
 */

/** An error as the surfaces show it: the message, and optionally its details. */
export interface ErrorInfo {
  message: string
  details?: string | null
}

let backendVersions: string | null = null
let appVersion: string | null = null

/** Remember the backend's versions block (the `ready` message carries it). */
export function setBackendVersions(text: string | null | undefined): void {
  if (text) backendVersions = String(text)
}

/** Ask the main process for the app version once; a copy before the answer
 *  arrives simply goes without it. */
export function prefetchAppVersion(): void {
  if (appVersion != null) return
  appVersion = ''
  try {
    window.electron?.getUpdateInfo?.()
      .then((info) => { appVersion = info?.appVersion ?? '' })
      .catch(() => { /* the copy still carries everything else */ })
  } catch { /* no bridge (a bare test page) */ }
}

function interfaceLine(): string {
  const agent = typeof navigator === 'undefined' ? '' : navigator.userAgent
  const electron = /Electron\/(\S+)/.exec(agent)?.[1]
  const chrome = /Chrome\/(\S+)/.exec(agent)?.[1]
  const parts = [`SpyDE app ${appVersion || 'unknown'}`]
  if (electron) parts.push(`Electron ${electron}`)
  if (chrome) parts.push(`Chrome ${chrome}`)
  return `Interface: ${parts.join(', ')}`
}

/**
 * The clipboard text: message, then the details, then versions. Pure apart
 * from its defaults, so it is unit-tested with explicit versions.
 */
export function composeErrorText(
  error: ErrorInfo,
  versions: { backend?: string | null; interfaceLine?: string } = {},
): string {
  const backend = versions.backend === undefined ? backendVersions : versions.backend
  const details = (error.details ?? '').trim()
  const sections = [error.message.trim()]
  if (details) sections.push(details)
  // Backend details already end with the versions block; don't repeat it.
  if (!/^SpyDE: /m.test(details) && backend) sections.push(backend.trim())
  sections.push(versions.interfaceLine ?? interfaceLine())
  return sections.join('\n\n') + '\n'
}

/** The text shown behind "Details": everything but the message itself. */
export function detailsText(error: ErrorInfo): string {
  return composeErrorText(error).slice(error.message.trim().length).trim()
}

/** Copy `text`, falling back to a hidden textarea when the async clipboard
 *  refuses (an unfocused window). Resolves whether it worked. */
export async function copyText(text: string): Promise<boolean> {
  try {
    await navigator.clipboard.writeText(text)
    return true
  } catch {
    try {
      const area = document.createElement('textarea')
      area.value = text
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      const ok = document.execCommand('copy')
      area.remove()
      return ok
    } catch {
      return false
    }
  }
}
