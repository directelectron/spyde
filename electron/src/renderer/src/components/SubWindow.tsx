import React, { useCallback, useRef, useState } from 'react'
import type { ToolbarAction } from '../kernel/SpyDEContext'
import { ErrorBoundary, PartFailed } from './ErrorBoundary'
import { FloatingToolbar } from './FloatingToolbar'
import { WINDOW_DRAG_MIME } from '../kernel/dnd'
import { Pill, type PillSegment, type WindowPillPayload } from './Pill'

interface Props {
  id: string
  title: string
  /** Breadcrumb segments for the header pill: [Name]|[Signal|Navigator]|[Root|navName].
   *  The first segment (Name) is double-click editable via onRename. */
  breadcrumb?: PillSegment[]
  /** What the header pill drags (window + navigator + signal-ref payloads). */
  windowPayload?: WindowPillPayload
  /** Commit a rename of the dataset Name (double-click the first segment). */
  onRename?: (windowId: number, name: string) => void
  initialX: number
  initialY: number
  initialW: number
  initialH: number
  toolbarActions: ToolbarAction[]
  onClose: (id: string) => void
  onFocus: (id: string) => void
  onMinimize?: (id: string) => void
  onResize: (id: string, w: number, h: number) => void
  onAction: (action: string, windowId: number, params: Record<string, unknown>) => void
  zIndex: number
  windowId: number
  children: React.ReactNode
  /** Minimized: keep the window (and its figure iframe) mounted but invisible —
   *  it is listed in the MDI top bar and restored from there. */
  hidden?: boolean
  /** Navigator windows accept a dragged signal window on their titlebar —
   *  the dropped signal becomes a named navigator of this window's tree. */
  acceptSignalDrop?: boolean
  onSignalDrop?: (sourceWindowId: number) => void
  // Live layout coordination with MDIArea (all optional so older callers/tests
  // that don't pass them still work with sane defaults).
  areaSize?: { w: number; h: number }
  otherRects?: Rect[]
  onLiveRect?: (id: string, rect: Rect) => void
  // Bumped by MDIArea's Tile action: a new `gen` forces this rect to be
  // adopted even if the user had manually moved/resized the window.
  forced?: { gen: number; rect: Rect }
  /** Relayed from FloatingToolbar: where this window's open caret sits, so new
   *  windows are not PLACED on top of it. */
  onCaretRectChange?: (rect: Rect | null) => void
}

export interface Rect { x: number; y: number; w: number; h: number }

const TITLE_H = 32
// Exported so MDIArea's off-screen recovery shrinks a window to the same floor
// a manual resize would stop at, rather than to something this component would
// then refuse to honour.
export const MIN_W = 300
export const MIN_H = 200
// Distance (px) within which a dragged/resized edge snaps to another window's
// edge or to the area bounds.
const SNAP_DIST = 10
// However close to the edge the user drags, at least this many px of the
// titlebar must stay reachable within the visible area.
const MIN_VISIBLE_TITLEBAR = 40

// Snap a moving window's position against other windows' edges + the area
// bounds: for each axis, if any candidate target edge is within SNAP_DIST of
// the corresponding moving edge, pull the whole rect flush to it.
function snapPosition(
  x: number, y: number, w: number, h: number,
  others: Rect[], areaW: number, areaH: number,
): { x: number; y: number } {
  const xTargets: number[] = [0, areaW - w]
  const yTargets: number[] = [0, areaH - h]
  for (const o of others) {
    xTargets.push(o.x, o.x - w, o.x + o.w, o.x + o.w - w)
    yTargets.push(o.y, o.y - h, o.y + o.h, o.y + o.h - h)
  }
  let sx = x, sy = y, bestDx = SNAP_DIST, bestDy = SNAP_DIST
  for (const t of xTargets) {
    const d = Math.abs(x - t)
    if (d < bestDx) { bestDx = d; sx = t }
  }
  for (const t of yTargets) {
    const d = Math.abs(y - t)
    if (d < bestDy) { bestDy = d; sy = t }
  }
  return { x: sx, y: sy }
}

// Snap a resizing window's bottom-right corner against other windows' facing
// edges + the area bounds, independently per axis.
function snapSize(
  x: number, y: number, w: number, h: number,
  others: Rect[], areaW: number, areaH: number,
): { w: number; h: number } {
  const rightTargets: number[] = [areaW]
  const bottomTargets: number[] = [areaH]
  for (const o of others) {
    rightTargets.push(o.x, o.x + o.w)
    bottomTargets.push(o.y, o.y + o.h)
  }
  let sw = w, sh = h, bestDw = SNAP_DIST, bestDh = SNAP_DIST
  for (const t of rightTargets) {
    const d = Math.abs((x + w) - t)
    if (d < bestDw) { bestDw = d; sw = t - x }
  }
  for (const t of bottomTargets) {
    const d = Math.abs((y + h) - t)
    if (d < bestDh) { bestDh = d; sh = t - y }
  }
  return { w: Math.max(MIN_W, sw), h: Math.max(MIN_H, sh) }
}

// Clamp so the titlebar (the only drag handle) is always at least partly
// reachable within the visible area — a window can never be dragged fully off
// screen and become unrecoverable.
function clampToVisible(x: number, y: number, w: number, areaW: number, areaH: number): { x: number; y: number } {
  const minX = -w + MIN_VISIBLE_TITLEBAR
  const maxX = areaW - MIN_VISIBLE_TITLEBAR
  const minY = 0
  const maxY = Math.max(0, areaH - TITLE_H)
  return {
    x: Math.min(Math.max(x, minX), Math.max(minX, maxX)),
    y: Math.min(Math.max(y, minY), maxY),
  }
}

// Self-contained MDI subwindow. We do NOT use react-rnd: its
// getDerivedStateFromProps calls a dev `log()` that references `process`, which
// is undefined in the Electron renderer sandbox and crashes on controlled
// position/size updates. Drag AND resize are implemented manually with Pointer
// Capture so the gesture is delivered at the browser level even while the
// cursor is over the out-of-process figure iframe (whose canvas would otherwise
// steal the native pointer and freeze the interaction).
export function SubWindow({
  id, title, breadcrumb, windowPayload, onRename,
  initialX, initialY, initialW, initialH,
  toolbarActions, onClose, onFocus, onMinimize, onResize, onAction,
  zIndex, windowId, children, hidden = false,
  acceptSignalDrop = false, onSignalDrop,
  areaSize, otherRects, onLiveRect, forced, onCaretRectChange,
}: Props) {
  const [maximized, setMaximized] = useState(false)
  const [dropHover, setDropHover] = useState(false)
  // Inline rename of the dataset Name (first breadcrumb segment).
  const [renaming, setRenaming] = useState(false)
  const [renameText, setRenameText] = useState('')
  const [pos, setPos] = useState({ x: initialX, y: initialY })
  const [size, setSize] = useState({ width: initialW, height: initialH })
  const [busy, setBusy] = useState(false)   // dragging or resizing → shield on
  // Honour a manually-set size from now on (don't re-adopt the backend default).
  const userResized = useRef(false)

  // Adopt a new default size when the backend supplies it (e.g. the navigator's
  // image aspect arrives just after the window opens) — but never fight a size
  // the user has set by hand.
  React.useEffect(() => {
    if (!userResized.current) setSize({ width: initialW, height: initialH })
  }, [initialW, initialH])

  // Tile (or any other forced-layout action) bumps `forced.gen` — adopt its
  // rect unconditionally, overriding a manual move/resize.
  const lastForcedGen = useRef<number | null>(null)
  React.useEffect(() => {
    if (!forced || forced.gen === lastForcedGen.current) return
    lastForcedGen.current = forced.gen
    userResized.current = true
    setPos({ x: forced.rect.x, y: forced.rect.y })
    setSize({ width: forced.rect.w, height: forced.rect.h })
  }, [forced])

  // Report the live rect on every change so MDIArea can snap OTHER windows
  // against this one's current position/size (not just its rest position) and
  // so a freshly-opened window's free-slot search sees real sizes.
  React.useEffect(() => {
    onLiveRect?.(id, { x: pos.x, y: pos.y, w: size.width, h: size.height })
  }, [id, pos.x, pos.y, size.width, size.height, onLiveRect])

  // Inline rename: double-clicking the breadcrumb's Name segment swaps it for an
  // input; Enter (or blur) commits via onRename, Escape cancels.
  const startRename = useCallback((current: string) => {
    setRenameText(current)
    setRenaming(true)
  }, [])
  const commitRename = useCallback(() => {
    setRenaming(false)
    const name = renameText.trim()
    if (name && onRename) onRename(windowId, name)
  }, [renameText, onRename, windowId])

  // The floating toolbar sits BELOW the window and reveals on hover (over the
  // window or the toolbar itself). A short hide delay covers the gap between the
  // window's bottom edge and the toolbar so moving toward it doesn't hide it.
  const [tbVisible, setTbVisible] = useState(false)
  const hideTimer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const showToolbar = useCallback(() => {
    if (hideTimer.current) { clearTimeout(hideTimer.current); hideTimer.current = null }
    setTbVisible(true)
  }, [])
  const hideToolbar = useCallback((event?: React.MouseEvent) => {
    // The bar is inside the window's DOM, so leaving the bar INTO the window
    // is not leaving the window, and the window gets no mouseenter to bring
    // the bar back. A caret closing under the cursor does exactly that: the
    // bar hid while the pointer sat on the window, and stayed hidden.
    const into = event?.relatedTarget
    const windowRoot = (event?.currentTarget as HTMLElement | undefined)
      ?.closest('[data-testid="subwindow"]')
    if (into instanceof Node && windowRoot?.contains(into)) return
    if (hideTimer.current) clearTimeout(hideTimer.current)
    hideTimer.current = setTimeout(() => setTbVisible(false), 350)
  }, [])
  const gesture = useRef<
    | { kind: 'drag'; px: number; py: number; ox: number; oy: number }
    | { kind: 'resize'; px: number; py: number; w: number; h: number }
    | null
  >(null)

  const hasToolbar = toolbarActions.length > 0
  const headerH = TITLE_H
  const areaW = areaSize?.w ?? 4000   // generous fallback so clamping is a no-op
  const areaH = areaSize?.h ?? 4000   // if MDIArea hasn't measured yet
  const others = otherRects ?? []

  // ── Drag (title bar) ────────────────────────────────────────────────────────
  const onTitleDown = (e: React.PointerEvent) => {
    if (maximized) return
    if ((e.target as HTMLElement).closest('button')) return  // let buttons click
    // The breadcrumb pill starts an HTML5 drag (and stops pointer propagation
    // itself), so grabbing it never starts a window move — only empty titlebar
    // space does.
    onFocus(id)
    try { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId) } catch { /* */ }
    gesture.current = { kind: 'drag', px: e.clientX, py: e.clientY, ox: pos.x, oy: pos.y }
    setBusy(true)
  }
  const onTitleMove = (e: React.PointerEvent) => {
    const g = gesture.current
    if (!g || g.kind !== 'drag') return
    const rawX = g.ox + (e.clientX - g.px)
    const rawY = g.oy + (e.clientY - g.py)
    const snapped = snapPosition(rawX, rawY, size.width, size.height, others, areaW, areaH)
    const clamped = clampToVisible(snapped.x, snapped.y, size.width, areaW, areaH)
    setPos(clamped)
  }

  // ── Resize (corner handle) ──────────────────────────────────────────────────
  const onResizeDown = (e: React.PointerEvent) => {
    if (maximized) return
    e.stopPropagation()
    userResized.current = true   // honour manual size from now on
    onFocus(id)
    try { (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId) } catch { /* */ }
    gesture.current = { kind: 'resize', px: e.clientX, py: e.clientY, w: size.width, h: size.height }
    setBusy(true)
  }
  const onResizeMove = (e: React.PointerEvent) => {
    const g = gesture.current
    if (!g || g.kind !== 'resize') return
    const rawW = Math.max(MIN_W, g.w + (e.clientX - g.px))
    const rawH = Math.max(MIN_H, g.h + (e.clientY - g.py))
    const snapped = snapSize(pos.x, pos.y, rawW, rawH, others, areaW, areaH)
    setSize({ width: snapped.w, height: snapped.h })
  }

  const endGesture = (e: React.PointerEvent) => {
    const g = gesture.current
    if (!g) return
    try { (e.currentTarget as HTMLElement).releasePointerCapture(e.pointerId) } catch { /* */ }
    gesture.current = null
    setBusy(false)
    if (g.kind === 'resize') onResize(id, size.width, size.height)
  }

  const frame: React.CSSProperties = maximized
    ? { left: 0, top: 0, width: '100%', height: '100%' }
    : { left: pos.x, top: pos.y, width: size.width, height: size.height }

  // The toolbar (and its caret) render inside this window's stacking context,
  // so they share the window's z-level — clicking the window/toolbar focuses
  // it, which raises it via the managed focus z-order. (An always-on hover
  // raise was tried and rejected: windows jumping above siblings on mere
  // hover made the stacking feel random.)
  const rect = maximized
    ? { x: 0, y: 0, w: areaW, h: areaH }
    : { x: pos.x, y: pos.y, w: size.width, h: size.height }
  // The bar hangs below the window; fall back to inside the bottom edge only
  // when there is no room below (maximized / dragged to the area bottom).
  const barInside = maximized || rect.y + rect.h + 46 > areaH

  return (
    <div
      data-testid="subwindow"
      data-window-id={windowId}
      style={{ ...styles.window, ...frame, zIndex, ...(hidden ? { display: 'none' } : {}) }}
      onMouseDown={() => onFocus(id)}
      onMouseEnter={showToolbar}
      onMouseLeave={hideToolbar}
    >
      {/* Title bar (drag handle) */}
      <div
        className="spyde-titlebar"
        data-testid="subwindow-titlebar"
        style={{ ...styles.titleBar, ...(dropHover ? styles.titleBarDrop : {}) }}
        onPointerDown={onTitleDown}
        onPointerMove={onTitleMove}
        onPointerUp={endGesture}
        onPointerCancel={endGesture}
        onDragOver={(e) => {
          if (!acceptSignalDrop || !e.dataTransfer.types.includes(WINDOW_DRAG_MIME)) return
          e.preventDefault()
          e.dataTransfer.dropEffect = 'copy'
          setDropHover(true)
        }}
        onDragLeave={() => setDropHover(false)}
        onDrop={(e) => {
          setDropHover(false)
          if (!acceptSignalDrop) return
          const raw = e.dataTransfer.getData(WINDOW_DRAG_MIME)
          if (!raw) return
          e.preventDefault()
          const src = parseInt(raw, 10)
          if (Number.isFinite(src) && src !== windowId) onSignalDrop?.(src)
        }}
      >
        {/* The breadcrumb pill IS the window's drag source (window / navigator /
            signal-ref payloads) and the rename affordance (double-click Name).
            The wrapper is content-width (NOT flex:1) and does NOT swallow pointer
            events — so the empty titlebar space to its RIGHT still starts a window
            move. The pill itself stops propagation (via onPointerDown) so grabbing
            it starts an HTML5 drag, not a window move. */}
        {/* data-testid=subwindow-title lives on THIS wrapper (not the fallback
            span) so it resolves in every branch — pill, rename, or plain title.
            A click here lands on the pill, whose stopPropagation only blocks
            pointerdown; the root's onMouseDown focus/raise still fires. Specs
            rely on it as the click-to-raise + title-text handle. */}
        <span data-testid="subwindow-title"
          style={{ display: 'flex', alignItems: 'center', minWidth: 0 }}>
          {renaming ? (
            <input
              data-testid="rename-input"
              autoFocus
              value={renameText}
              onChange={(e) => setRenameText(e.target.value)}
              onBlur={() => { commitRename() }}
              onKeyDown={(e) => {
                if (e.key === 'Enter') { commitRename() }
                else if (e.key === 'Escape') { setRenaming(false) }
              }}
              onPointerDown={(e) => e.stopPropagation()}
              style={styles.renameInput}
            />
          ) : breadcrumb && breadcrumb.length ? (
            <Pill
              testid="window-breadcrumb"
              onPointerDown={(e) => e.stopPropagation()}
              segments={breadcrumb.map((s) =>
                s.testid === 'breadcrumb-name' && onRename && windowPayload
                  ? { ...s, onDoubleClick: () => startRename(s.text) }
                  : s)}
              window={windowPayload}
              title="Drag to add a navigator, into the console to bind, or onto a navigator. Double-click the name to rename."
            />
          ) : (
            <span style={styles.title}>{title}</span>
          )}
        </span>
        <div style={styles.controls}>
          {onMinimize && (
            <button
              data-testid="minimize-btn"
              style={styles.btn}
              title="Minimize"
              onClick={() => onMinimize(id)}
            >
              –
            </button>
          )}
          <button style={styles.btn} onClick={() => setMaximized(m => !m)}>
            {maximized ? '❐' : '□'}
          </button>
          <button
            data-testid="close-btn"
            style={{ ...styles.btn, color: '#f38ba8' }}
            onClick={() => onClose(id)}
          >
            ✕
          </button>
        </div>
      </div>

      {/* Figure body (clipped). The figure fills it; the toolbar floats over. */}
      <div style={{ ...styles.body, height: `calc(100% - ${headerH}px)` }}>
        <ErrorBoundary scope={`window ${windowId}`}
          fallback={(error, retry) => <PartFailed what="This window" error={error} retry={retry} />}>
          {children}
        </ErrorBoundary>
        {busy && <div data-testid="drag-shield" style={styles.dragShield} />}
      </div>

      {/* Floating toolbar is parented to the window root (overflow:visible), so
          it tracks move/resize live and its popouts can extend past the edges. */}
      {hasToolbar && (
        <ErrorBoundary scope={`toolbar ${windowId}`} fallback={() => null}>
        <FloatingToolbar
          actions={toolbarActions}
          windowId={windowId}
          onAction={onAction}
          visible={tbVisible}
          onHoverShow={showToolbar}
          onHoverHide={hideToolbar}
          winRect={rect}
          areaSize={{ w: areaW, h: areaH }}
          inside={barInside}
          onCaretRectChange={onCaretRectChange}
        />
        </ErrorBoundary>
      )}

      {/* Resize handle (bottom-right) */}
      {!maximized && (
        <div
          data-testid="resize-handle"
          style={styles.resizeHandle}
          onPointerDown={onResizeDown}
          onPointerMove={onResizeMove}
          onPointerUp={endGesture}
          onPointerCancel={endGesture}
        />
      )}
    </div>
  )
}

const styles: Record<string, React.CSSProperties> = {
  window: {
    position: 'absolute',
    display: 'flex', flexDirection: 'column',
    background: '#1e1e2e',
    border: '1px solid #313244',
    borderRadius: 8,
    boxShadow: '0 8px 32px rgba(0,0,0,0.5)',
    // visible (not hidden) so the action rail's param drawer can pop OUT the
    // right edge. The figure body does its own clipping + corner rounding.
    overflow: 'visible',
  },
  titleBar: {
    display: 'flex', alignItems: 'center', justifyContent: 'space-between',
    padding: '0 10px',
    height: TITLE_H,
    borderTopLeftRadius: 8, borderTopRightRadius: 8,
    background: '#181825',
    cursor: 'move', userSelect: 'none', touchAction: 'none',
    borderBottom: '1px solid #313244',
    flexShrink: 0,
  },
  title: { fontSize: 12, color: '#cdd6f4', fontWeight: 500, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
  renameInput: {
    background: '#11111b', border: '1px solid #89b4fa', borderRadius: 6,
    color: '#cdd6f4', fontSize: 12, fontWeight: 600, padding: '2px 8px',
    outline: 'none', maxWidth: 220,
  },
  titleBarDrop: { background: '#2a2a44', borderBottom: '1px solid #89b4fa' },
  controls: { display: 'flex', gap: 4 },
  btn: {
    background: 'none', border: 'none', color: '#6c7086',
    cursor: 'pointer', fontSize: 13, padding: '2px 6px', borderRadius: 4,
  },
  body: {
    flex: 1, overflow: 'hidden', position: 'relative',
    borderBottomLeftRadius: 8, borderBottomRightRadius: 8,
  },
  dragShield: {
    position: 'absolute', inset: 0, zIndex: 10, cursor: 'grabbing',
  },
  resizeHandle: {
    position: 'absolute', right: 0, bottom: 0, width: 16, height: 16,
    cursor: 'nwse-resize', touchAction: 'none', zIndex: 11,
    // subtle corner grip
    background:
      'linear-gradient(135deg, transparent 50%, #45475a 50%, #45475a 60%, transparent 60%, transparent 70%, #45475a 70%, #45475a 80%, transparent 80%)',
  },
}
