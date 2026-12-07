/**
 * EditableCell.tsx — a value shown as text that turns into an input on click,
 * for tables whose every value can be edited: Plot Control's axes and
 * metadata, and the pattern center wherever it is shown.
 */
import React from 'react'

// Click-to-edit cell (Qt-like): shows the value as text; click turns it into an
// input that commits on blur/Enter and reverts on Escape. Avoids the "wall of
// always-on input boxes" look. ``display`` is the (possibly rounded, possibly
// LaTeX-rendered) content shown when not editing; editing always exposes the
// raw, full-precision ``value``. A non-editable cell falls back to showing
// ``value`` itself (real read-only content, e.g. a derived metadata field)
// UNLESS the caller has no value at all (the axes table's null scale/offset),
// signalled by passing "" — that still renders as "—" via the placeholder
// branch below.
//
// Not `NumInput`, which sends every keystroke: typing a scale of 0.05 would
// send 0 first, and the backend rescales the offset with the scale, so the
// offset would be lost.
export function EditableCell({ value, display, editable, onCommit, testid }:
  { value: string; display?: React.ReactNode; editable: boolean
    onCommit: (v: string) => void; testid: string }) {
  const [editing, setEditing] = React.useState(false)
  const [draft, setDraft] = React.useState(value)
  React.useEffect(() => { if (!editing) setDraft(value) }, [value, editing])
  const shown = display ?? value

  if (!editable) {
    return (
      <span style={styles.axCellRO} data-testid={testid}>
        {shown === '' ? '—' : shown}
      </span>
    )
  }
  if (!editing) {
    return (
      <span data-testid={testid} style={styles.axText} title="click to edit"
        onClick={() => { setDraft(value); setEditing(true) }}>
        {shown === '' ? <span style={styles.axPlaceholder}>—</span> : shown}
      </span>
    )
  }
  return (
    <input
      data-testid={`${testid}-input`} autoFocus style={styles.axInput}
      value={draft}
      onChange={(e) => setDraft(e.target.value)}
      onBlur={() => { setEditing(false); if (draft !== value) onCommit(draft) }}
      onKeyDown={(e) => {
        if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
        else if (e.key === 'Escape') { setDraft(value); setEditing(false) }
      }}
    />
  )
}

const styles: Record<string, React.CSSProperties> = {
  axInput: {
    width: '100%', minWidth: 0, boxSizing: 'border-box',
    background: '#1e1e2e', color: '#cdd6f4',
    border: '1px solid #313244', borderRadius: 3, padding: '2px 3px',
    fontSize: 10,
  },
  // Read-only twin of `axText`. It carried no fontSize, so every non-editable
  // cell (Dtype, Shape, the axes units) inherited the 16px document default and
  // rendered LARGER than its own key — the single biggest space waster in the
  // dock, and enough to wrap "nav 6 × 6 · sig 128 × 128" onto a second line.
  axCellRO: { color: '#6c7086', fontSize: 10 },
  axText: {
    display: 'block', minWidth: 0, padding: '2px 4px', borderRadius: 3,
    color: '#cdd6f4', fontSize: 10, cursor: 'text',
    overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap',
  },
  axPlaceholder: { color: '#45475a' },
}
