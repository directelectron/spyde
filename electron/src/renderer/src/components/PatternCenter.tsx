/**
 * PatternCenter.tsx — an EBSD scan's one pattern center, as Plot Control's
 * row and the EBSD Indexing caret both show it: X, Y, Z in Bruker's shares of
 * the screen, editable in place, and a dot saying where the value came from
 * (spyde/actions/pattern_center.py).
 */
import React from 'react'
import { useSpyDE } from '../kernel/SpyDEContext'
import type { PatternCenter, PatternCenterSource } from '../kernel/SpyDEContext'
import { EditableCell } from './EditableCell'

/** The cross's purple (pattern_center.COLOR) marks a center fitted to the
 *  patterns; amber a default, which is a guess to check. */
export const SOURCE_COLOR: Record<PatternCenterSource, string> = {
  file: '#94e2d5',
  edited: '#89b4fa',
  found: '#c678dd',
  default: '#f9e2af',
}
const SOURCE_TITLE: Record<PatternCenterSource, string> = {
  file: 'recorded with the scan',
  edited: 'edited in SpyDE',
  found: 'found from the patterns',
  default: 'a default, not measured: check it',
}
export const CONVENTION = 'Bruker: x, y from the screen\'s left and top as shares of its width '
  + 'and height; z, the screen\'s distance, as a share of its height'

/** The scan's pattern center, as the dock last heard it for *windowId*. */
export function usePatternCenter(windowId: number): PatternCenter | null {
  const { state } = useSpyDE()
  return state.patternCenter.get(windowId) ?? null
}

/** A dot in the source's color, its name in the tooltip (and beside it when
 *  `label`). */
export function SourceDot({ source, label, testid }:
  { source: PatternCenterSource; label?: boolean; testid?: string }) {
  return (
    <span data-testid={testid} data-source={source} title={`Pattern center ${SOURCE_TITLE[source]}`}
      style={styles.source}>
      <span style={{ ...styles.dot, background: SOURCE_COLOR[source] }} />
      {label && <span style={{ color: SOURCE_COLOR[source] }}>{source}</span>}
    </span>
  )
}

/** X, Y and Z, each click-to-edit; *onEdit* gets the field (`pc_x`…) and the
 *  typed text, as Plot Control's row sends it. */
export function PatternCenterFields({ center, onEdit, testidPrefix }:
  { center: PatternCenter; onEdit: (field: string, value: string) => void; testidPrefix: string }) {
  const fields = [['x', 'pc_x', center.x], ['y', 'pc_y', center.y], ['z', 'pc_z', center.z]] as const
  return (
    <span style={styles.fields} title={CONVENTION}>
      {fields.map(([label, field, value]) => (
        <span key={field} style={styles.cell}>
          <span style={styles.label}>{label.toUpperCase()}</span>
          <EditableCell testid={`${testidPrefix}-${label}`} value={String(value)}
            display={Number.isFinite(value) ? value.toFixed(3) : '—'} editable
            onCommit={(text) => onEdit(field, text)} />
        </span>
      ))}
    </span>
  )
}

const styles: Record<string, React.CSSProperties> = {
  fields: { display: 'flex', gap: 4, flex: '1 1 auto', minWidth: 0 },
  cell: { display: 'flex', alignItems: 'center', gap: 2, minWidth: 0, flex: '1 1 0' },
  label: { color: '#6c7086', fontSize: 9 },
  source: { display: 'inline-flex', alignItems: 'center', gap: 3, fontSize: 9, flex: '0 0 auto' },
  dot: { width: 7, height: 7, borderRadius: 4, display: 'inline-block' },
}
