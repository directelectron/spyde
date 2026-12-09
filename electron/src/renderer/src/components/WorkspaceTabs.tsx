/**
 * WorkspaceTabs.tsx — the workspace strip, its own bar under the app bar.
 *
 * A workspace is a tab of the MDI: its own datasets, windows and console. The
 * strip is full width and a fixed height, so the window area below is exactly
 * that much shorter and nothing moves when tabs come and go. It shows even with
 * one workspace — one tab and the + — so there is always somewhere visible to
 * make another. Tabs shrink (ellipsis) rather than wrap or scroll. Double-click renames, ✕ closes (with a
 * confirm when the tab holds windows), + makes a new one. Ctrl+Tab /
 * Ctrl+Shift+Tab / Ctrl+T are wired in SpyDEContext.
 */
import React, { useEffect, useRef, useState } from 'react'
import { useSpyDE, workspaceOf, type Workspace } from '../kernel/SpyDEContext'
import { WORKSPACE_STRIP_HEIGHT } from './layoutMetrics'

export function WorkspaceTabs() {
  const { state, newWorkspace, switchWorkspace, renameWorkspace, closeWorkspace } = useSpyDE()
  const [editing, setEditing] = useState<number | null>(null)
  const [confirming, setConfirming] = useState<Workspace | null>(null)

  const windowCount = (workspaceId: number) =>
    Array.from(state.windows.values()).filter(w =>
      w.visible && workspaceOf(state, w.windowId) === workspaceId).length

  const requestClose = (workspace: Workspace) => {
    if (windowCount(workspace.id) > 0) setConfirming(workspace)
    else closeWorkspace(workspace.id)
  }
  const closable = state.workspaces.length > 1

  return (
    <div data-testid="workspace-tabs" role="tablist" style={styles.strip}>
      <div style={styles.rule} />
      {state.workspaces.map((workspace, index) => {
        const active = workspace.id === state.activeWorkspaceId
        const count = windowCount(workspace.id)
        return (
          <div
            key={workspace.id}
            data-testid={`workspace-tab-${workspace.id}`}
            data-active={active ? 'true' : 'false'}
            role="tab"
            aria-selected={active}
            title={`${workspace.name} — double-click to rename`}
            style={{
              ...styles.tab,
              // Earlier tabs in front of later ones, the active one before all.
              zIndex: state.workspaces.length - index,
              ...(index === 0 ? styles.tabFirst : {}),
              ...(active ? styles.tabActive : {}),
            }}
            onClick={() => switchWorkspace(workspace.id)}
            onDoubleClick={() => setEditing(workspace.id)}
          >
            {editing === workspace.id ? (
              <RenameInput
                initial={workspace.name}
                onDone={(name) => {
                  setEditing(null)
                  if (name && name !== workspace.name) renameWorkspace(workspace.id, name)
                }}
              />
            ) : (
              <span data-testid={`workspace-name-${workspace.id}`} style={styles.name}>
                {workspace.name}
              </span>
            )}
            {count > 0 && (
              <span style={{ ...styles.count, ...(active ? styles.countActive : {}) }}
                    title={`${count} window${count === 1 ? '' : 's'}`}>
                {count}
              </span>
            )}
            {closable && (
              <button
                data-testid={`workspace-close-${workspace.id}`}
                aria-label={`Close ${workspace.name}`}
                title={`Close ${workspace.name}`}
                style={styles.close}
                onClick={(e) => { e.stopPropagation(); requestClose(workspace) }}
              >
                ×
              </button>
            )}
          </div>
        )
      })}
      <button
        data-testid="workspace-new"
        aria-label="New workspace"
        title="New workspace (Ctrl+T)"
        style={styles.add}
        onClick={newWorkspace}
      >
        +
      </button>
      {confirming && (
        <CloseConfirm
          workspace={confirming}
          windows={windowCount(confirming.id)}
          onCancel={() => setConfirming(null)}
          onConfirm={() => { closeWorkspace(confirming.id); setConfirming(null) }}
        />
      )}
    </div>
  )
}

function RenameInput({ initial, onDone }: { initial: string; onDone: (name: string) => void }) {
  const [value, setValue] = useState(initial)
  const ref = useRef<HTMLInputElement>(null)
  useEffect(() => { ref.current?.select() }, [])
  return (
    <input
      ref={ref}
      data-testid="workspace-rename-input"
      autoFocus
      value={value}
      style={styles.input}
      onClick={(e) => e.stopPropagation()}
      onChange={(e) => setValue(e.target.value)}
      onBlur={() => onDone(value.trim())}
      onKeyDown={(e) => {
        if (e.key === 'Enter') onDone(value.trim())
        else if (e.key === 'Escape') onDone(initial)
      }}
    />
  )
}

function CloseConfirm({ workspace, windows, onCancel, onConfirm }: {
  workspace: Workspace
  windows: number
  onCancel: () => void
  onConfirm: () => void
}) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onCancel() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onCancel])
  return (
    <div style={styles.backdrop} onClick={onCancel}>
      <div data-testid="workspace-close-confirm" role="dialog" style={styles.dialog}
           onClick={(e) => e.stopPropagation()}>
        <div style={styles.dialogTitle}>Close {workspace.name}?</div>
        <div style={styles.dialogBody}>
          Its {windows} window{windows === 1 ? '' : 's'} and the data behind them will
          close. Files on disk are not touched.
        </div>
        <div style={styles.dialogButtons}>
          <button data-testid="workspace-close-cancel" style={styles.cancel} onClick={onCancel}>
            Cancel
          </button>
          <button data-testid="workspace-close-confirm-button" style={styles.confirm}
                  autoFocus onClick={onConfirm}>
            Close workspace
          </button>
        </div>
      </div>
    </div>
  )
}

// Folder tabs. The tab in front is the color of the window area it opens onto
// (#11111b) and has no bottom edge, so it joins the area; it stands out by
// being taller, in front, and carrying the brightest label, with no accent
// stripe. Tabs behind sit lower, on the strip's own color, with the strip's
// bottom rule running under them, and overlap a little — later tabs tuck behind
// earlier ones. Flat fills only: no gradient or shadow, so nothing shades the
// strip unevenly.
const styles: Record<string, React.CSSProperties> = {
  strip: {
    position: 'relative',
    height: WORKSPACE_STRIP_HEIGHT, flexShrink: 0, boxSizing: 'border-box',
    width: '100%', overflow: 'hidden',
    display: 'flex', alignItems: 'flex-end', padding: '0 8px',
    background: '#181825',
  },
  rule: {
    position: 'absolute', left: 0, right: 0, bottom: 0, height: 1,
    background: '#313244', pointerEvents: 'none',
  },
  tab: {
    position: 'relative', boxSizing: 'border-box',
    display: 'flex', alignItems: 'center', gap: 5,
    height: 18, minWidth: 64, maxWidth: 176, flex: '0 1 auto',
    marginLeft: -6, padding: '0 5px 0 10px',
    borderRadius: '6px 6px 0 0',
    // Longhands only: React clears a whole side when a longhand set in one
    // state is dropped in the next, which left inactive tabs with no edges.
    borderStyle: 'solid', borderWidth: '1px 1px 1px 1px',
    borderColor: '#2a2a3c #2a2a3c #313244 #2a2a3c',
    background: '#181825', color: '#6c7086',
    fontSize: 11, cursor: 'pointer', userSelect: 'none',
  },
  tabFirst: { marginLeft: 0 },
  tabActive: {
    height: 21, zIndex: 50,
    borderWidth: '1px 1px 0 1px',
    borderColor: '#313244 #313244 transparent #313244',
    background: '#11111b', color: '#cdd6f4',
  },
  name: { overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', minWidth: 0 },
  count: {
    fontSize: 10, lineHeight: '11px', padding: '0 4px', borderRadius: 6,
    background: '#2a2a3c', color: '#7f849c', flexShrink: 0,
  },
  countActive: { background: '#313244', color: '#cdd6f4' },
  // The ✕ and + draw small but click big: transparent padding grows each hit
  // area, and an equal negative margin keeps the layout at the drawn size, so
  // the strip does not grow. The ✕ is 14 px drawn, 20 px to click; the + is
  // 20x18 drawn, 26x22 (the strip's full height) to click.
  close: {
    boxSizing: 'content-box', width: 14, height: 14, padding: 3, margin: -3,
    border: 'none', borderRadius: 4,
    background: 'transparent', color: 'inherit', cursor: 'pointer',
    fontSize: 12, lineHeight: '12px', flexShrink: 0, opacity: 0.7,
  },
  add: {
    alignSelf: 'center', zIndex: 60,
    boxSizing: 'content-box', width: 20, height: 18, padding: '2px 3px',
    margin: '-2px -3px -2px 3px',
    border: 'none', borderRadius: 5,
    background: 'transparent', color: '#7f849c', cursor: 'pointer',
    fontSize: 14, lineHeight: '16px', flexShrink: 0,
  },
  input: {
    width: 110, height: 15, fontSize: 11, color: '#cdd6f4',
    background: '#11111b', border: '1px solid #585b70', borderRadius: 4,
    padding: '0 4px', outline: 'none',
  },
  backdrop: {
    position: 'fixed', inset: 0, zIndex: 9500,
    background: 'rgba(17,17,27,0.6)',
    display: 'flex', alignItems: 'flex-start', justifyContent: 'center',
  },
  dialog: {
    marginTop: 90, width: 320, padding: 16, borderRadius: 10,
    background: '#1e1e2e', border: '1px solid #313244',
    boxShadow: '0 10px 28px rgba(0,0,0,0.5)', color: '#cdd6f4',
  },
  dialogTitle: { fontSize: 14, fontWeight: 600, marginBottom: 8 },
  dialogBody: { fontSize: 12, color: '#a6adc8', lineHeight: 1.45 },
  dialogButtons: { display: 'flex', justifyContent: 'flex-end', gap: 8, marginTop: 14 },
  cancel: {
    background: 'transparent', border: '1px solid #313244', color: '#bac2de',
    borderRadius: 6, padding: '5px 12px', cursor: 'pointer', fontSize: 12,
  },
  confirm: {
    background: 'rgba(243,139,168,0.16)', border: '1px solid rgba(243,139,168,0.5)',
    color: '#f38ba8', borderRadius: 6, padding: '5px 12px', cursor: 'pointer',
    fontSize: 12, fontWeight: 600,
  },
}
