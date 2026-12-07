/**
 * CopyableError.tsx — every error SpyDE shows, selectable and copyable.
 *
 * The message stays as the surface already showed it, but selectable. Beside
 * it, "Details" opens the traceback and versions in a pop-over (fixed, in a
 * portal, so the surface it sits in never grows), and "Copy" puts message +
 * traceback + versions on the clipboard as plain text, flashing "Copied".
 *
 * `inline` is the one-line form for the status bar and wizard footers: the
 * message ellipsizes and the two buttons stay small.
 */
import React from 'react'
import { createPortal } from 'react-dom'
import { AnchoredMenu } from './AnchoredMenu'
import {
  type ErrorInfo, composeErrorText, copyText, detailsText, prefetchAppVersion,
} from '../kernel/errorCopy'

const COPIED_FEEDBACK_MS = 1500

/** Copy an error's full text, with a moment of "Copied" feedback. */
function useCopyError(error: ErrorInfo): { copied: boolean; copy: () => Promise<void> } {
  const [copied, setCopied] = React.useState(false)
  const timer = React.useRef<ReturnType<typeof setTimeout> | null>(null)

  React.useEffect(() => {
    prefetchAppVersion()
    return () => { if (timer.current) clearTimeout(timer.current) }
  }, [])

  const copy = async () => {
    if (!(await copyText(composeErrorText(error)))) return
    setCopied(true)
    if (timer.current) clearTimeout(timer.current)
    timer.current = setTimeout(() => setCopied(false), COPIED_FEEDBACK_MS)
  }
  return { copied, copy }
}

/** The Copy button alone, for a surface that already shows the message and
 *  its traceback (the console's error strip). */
export function CopyErrorButton({ error, testid }: {
  error: ErrorInfo
  testid: string
}): React.JSX.Element {
  const { copied, copy } = useCopyError(error)
  return (
    <button type="button" data-testid={testid} style={S.button}
      title="Copy the message, traceback and versions" onClick={copy}>
      {copied ? 'Copied' : 'Copy'}
    </button>
  )
}

export function CopyableError({
  message, details, testid = 'copyable-error', inline = false, style, messageStyle,
  zIndex = 9600,
}: ErrorInfo & {
  testid?: string
  /** One line: the message ellipsizes (its full text is the tooltip). */
  inline?: boolean
  style?: React.CSSProperties
  messageStyle?: React.CSSProperties
  /** Above whatever the error sits in (the backend-stopped overlay is 99999). */
  zIndex?: number
}): React.JSX.Element {
  const error = { message, details }
  const { copied, copy } = useCopyError(error)
  const [detailsAnchor, setDetailsAnchor] = React.useState<HTMLElement | null>(null)

  return (
    <span data-testid={testid}
      style={{ ...(inline ? S.inline : S.block), ...style }}>
      <span data-testid={`${testid}-message`}
        title={inline ? message : undefined}
        style={{ ...S.message, ...(inline ? S.messageInline : S.messageBlock), ...messageStyle }}>
        {message}
      </span>
      <span style={inline ? S.buttons : { ...S.buttons, alignSelf: 'flex-start' }}>
        <button type="button" data-testid={`${testid}-details`} style={S.button}
          aria-expanded={detailsAnchor != null}
          title="Show the traceback and versions"
          onClick={(e) => {
            const anchor = e.currentTarget
            setDetailsAnchor((current) => (current ? null : anchor))
          }}>
          Details
        </button>
        <button type="button" data-testid={`${testid}-copy`} style={S.button}
          title="Copy the message, traceback and versions"
          onClick={copy}>
          {copied ? 'Copied' : 'Copy'}
        </button>
      </span>
      {detailsAnchor && createPortal(
        <AnchoredMenu anchorEl={detailsAnchor} testid={`${testid}-popover`}
          onClose={() => setDetailsAnchor(null)} prefer="up" align="right"
          minWidth={420} zIndex={zIndex}>
          <div style={S.popoverHead}>
            <span style={S.popoverTitle}>Error details</span>
            <button type="button" data-testid={`${testid}-popover-copy`} style={S.button}
              onClick={copy}>
              {copied ? 'Copied' : 'Copy all'}
            </button>
          </div>
          <pre data-testid={`${testid}-details-text`} style={S.pre}>{detailsText(error)}</pre>
        </AnchoredMenu>,
        document.body,
      )}
    </span>
  )
}

const S: Record<string, React.CSSProperties> = {
  inline: { display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 },
  block: { display: 'flex', flexDirection: 'column', gap: 6, minWidth: 0 },
  message: { userSelect: 'text', cursor: 'text' },
  messageInline: {
    flex: '0 1 auto', minWidth: 0, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
  },
  messageBlock: { whiteSpace: 'pre-wrap', wordBreak: 'break-word' },
  buttons: { display: 'inline-flex', gap: 4, flex: '0 0 auto' },
  button: {
    background: '#313244', color: '#cdd6f4', border: '1px solid #45475a', borderRadius: 4,
    padding: '0 6px', fontSize: 10, lineHeight: '16px', cursor: 'pointer', whiteSpace: 'nowrap',
    fontFamily: 'inherit',
  },
  popoverHead: {
    display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8,
    padding: '2px 4px 4px',
  },
  popoverTitle: { fontSize: 11, fontWeight: 600, color: '#f38ba8' },
  pre: {
    margin: 0, maxWidth: 'min(720px, 80vw)', overflow: 'auto',
    background: '#11111b', border: '1px solid #313244', borderRadius: 4,
    padding: '6px 8px', color: '#cdd6f4', userSelect: 'text',
    fontFamily: 'ui-monospace, SFMono-Regular, Menlo, monospace', fontSize: 10.5,
    lineHeight: 1.45, whiteSpace: 'pre-wrap', wordBreak: 'break-word',
  },
}
