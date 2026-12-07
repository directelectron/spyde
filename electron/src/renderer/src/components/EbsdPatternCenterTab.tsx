/**
 * EbsdPatternCenterTab.tsx — the EBSD Indexing caret's PC tab: the scan's one
 * pattern center (the value Plot Control's row and the strain caret show),
 * and Find, which fits it to the scan's own patterns
 * (spyde/actions/ebsd_pattern_center.py).
 *
 * The scan map shows which patterns the fit uses: the ones picked at the
 * navigator's crosshair (blue), or, with none picked, the clearest of a grid
 * chosen when Find runs (purple, once it has). The fit bar shows how well the
 * found center fits, against the level below which it is not trusted.
 */
import React from 'react'
import type { PatternCenter } from '../kernel/SpyDEContext'
import { S } from './WizardShell'
import { useWizardEvent } from './wizardHooks'
import { PatternCenterFields, SOURCE_COLOR, SourceDot } from './PatternCenter'

/** A find's answer, kept so the tab shows it again after a switch away. */
export interface FoundCenter {
  trusted: boolean
  pc: number[]
  previous: number[]
  fit: number
  fitBefore: number
  minFit: number
  positions: number[][]
}

export interface PcTabState {
  points: number[][]
  navShape: number[] | null
  found: FoundCenter | null
  /** False once the found center has been reverted. */
  revertable: boolean
}
export const PC_TAB_START: PcTabState = { points: [], navShape: null, found: null, revertable: false }

const STAGES: Record<string, string> = {
  master: 'Simulating master…',
  choosing: 'Choosing patterns…',
  reading: 'Reading patterns…',
  fitting: 'Fitting…',
  searching: 'Searching…',
}
const PICKED = '#89b4fa'
const MIN_PICKED = 4

export type FindProgress = null | { stage: string; done: number; total: number }

/** The caret's side of a find: the picked patterns, the progress and the
 *  answer, heard whichever tab is showing, so an answer that lands while
 *  another tab is open is not lost. */
export function usePatternCenterFind(windowId: number, saved: PcTabState,
                                     onSave: (next: PcTabState) => void) {
  const [progress, setProgress] = React.useState<FindProgress>(null)
  const state = React.useRef(saved)
  state.current = saved
  const update = (next: Partial<PcTabState>) => onSave({ ...state.current, ...next })
  useWizardEvent('spyde:ebsd_pc_points', windowId, (d) => {
    update({ points: (d.points as number[][]) ?? [], navShape: (d.nav_shape as number[]) ?? null })
  })
  useWizardEvent('spyde:ebsd_pc_progress', windowId, (d) => {
    setProgress({ stage: String(d.stage), done: Number(d.done), total: Number(d.total) })
  })
  useWizardEvent('spyde:ebsd_pc_found', windowId, (d) => {
    setProgress(null)
    if (!d.ok) return
    update({
      found: {
        trusted: !!d.trusted, pc: d.pc as number[], previous: d.previous as number[],
        fit: Number(d.fit), fitBefore: Number(d.fit_before), minFit: Number(d.min_fit),
        positions: (d.positions as number[][]) ?? [],
      },
      revertable: !!d.trusted,
    })
  })
  useWizardEvent('spyde:ebsd_pc_reverted', windowId, () => update({ revertable: false }))
  return { progress, setProgress }
}

interface Props {
  windowId: number
  center: PatternCenter | null
  cif: string
  voltage: number
  saved: PcTabState
  progress: FindProgress
  onStart: () => void
  sendAction: (action: string, payload?: Record<string, unknown>, windowId?: number) => void
}

export function EbsdPatternCenterTab({ windowId, center, cif, voltage, saved, progress, onStart,
                                      sendAction }: Props) {
  React.useEffect(() => {
    sendAction('ebsd_pc_points', { op: 'get' }, windowId)
  }, [sendAction, windowId])

  const busy = progress !== null
  const tooFewPicked = saved.points.length > 0 && saved.points.length < MIN_PICKED
  const blocked = !cif ? 'Give a phase a structure (.cif) to find it.'
    : tooFewPicked ? `Pick at least ${MIN_PICKED}, or clear for automatic.` : ''
  const find = () => {
    onStart()
    sendAction('ebsd_find_pattern_center', { cif_path: cif, accelerating_voltage: voltage }, windowId)
  }
  const edit = (field: string, value: string) =>
    sendAction('set_pattern_center', { field, value }, windowId)

  const shownPoints = saved.points.length ? saved.points : (saved.found?.positions ?? [])
  const pointColor = saved.points.length ? PICKED : SOURCE_COLOR.found

  return (
    <div style={S.page}>
      {center ? (
        <div style={row}>
          <PatternCenterFields center={center} onEdit={edit} testidPrefix="ebsd-pc" />
          <SourceDot source={center.source} label testid="ebsd-pc-source" />
        </div>
      ) : <span style={S.hint}>No pattern center on this scan.</span>}

      <div style={row}>
        <ScanMap navShape={saved.navShape} points={shownPoints} color={pointColor} />
        <div style={column}>
          <span data-testid="ebsd-pc-count" style={S.lbl}>
            {saved.points.length ? `${saved.points.length} picked` : 'automatic'}
          </span>
          <button data-testid="ebsd-pc-pick" style={small} disabled={busy}
            title="Add the pattern under the navigator's crosshair"
            onClick={() => sendAction('ebsd_pc_points', { op: 'add' }, windowId)}>+ crosshair</button>
          <button data-testid="ebsd-pc-clear" style={small} disabled={busy || !saved.points.length}
            title="Forget the picked patterns: the clearest are chosen"
            onClick={() => sendAction('ebsd_pc_points', { op: 'clear' }, windowId)}>clear</button>
        </div>
      </div>

      <button data-testid="ebsd-pc-find" disabled={busy || !!blocked} onClick={find}
        style={{ ...S.primary, ...(busy || blocked ? S.primaryBusy : null) }}>
        {progress ? (STAGES[progress.stage] ?? 'Finding…') : 'Find pattern center'}
      </button>
      {progress && <Bar testid="ebsd-pc-progress" share={progress.total ? progress.done / progress.total : null} />}
      {blocked && <span style={S.hint}>{blocked}</span>}

      {saved.found && !busy && (
        <div data-testid="ebsd-pc-result" data-trusted={saved.found.trusted ? 'true' : 'false'} style={column}>
          <FitBar fit={saved.found.fit} before={saved.found.fitBefore} minFit={saved.found.minFit} />
          <div style={row}>
            <span style={S.lbl}>
              {saved.found.trusted
                ? `fit ${saved.found.fit.toFixed(2)} ← ${saved.found.fitBefore.toFixed(2)} · ${saved.found.positions.length} patterns`
                : `fit ${saved.found.fit.toFixed(2)}: too weak, kept`}
            </span>
            {saved.revertable && (
              <button data-testid="ebsd-pc-revert" style={small}
                title={`Put back ${saved.found.previous.map(v => v.toFixed(3)).join(', ')}`}
                onClick={() => sendAction('ebsd_revert_pattern_center', {}, windowId)}>↶ revert</button>
            )}
          </div>
        </div>
      )}
    </div>
  )
}

/** The scan as a small grid, the fit's patterns as dots on it. */
function ScanMap({ navShape, points, color }:
  { navShape: number[] | null; points: number[][]; color: string }) {
  const [columns, rows] = navShape && navShape.length === 2 ? navShape : [1, 1]
  // The scan's own shape, as large as fits beside the pick buttons.
  const pixel = Math.min(120 / Math.max(columns, 1), 80 / Math.max(rows, 1))
  const width = Math.max(24, columns * pixel)
  const height = Math.max(24, rows * pixel)
  const x = (column: number) => ((column + 0.5) / columns) * width
  const y = (row: number) => ((row + 0.5) / rows) * height
  return (
    <svg data-testid="ebsd-pc-map" data-points={points.length} width={width} height={height}
      style={{ background: '#11111b', border: '1px solid #313244', borderRadius: 3, flex: '0 0 auto' }}>
      {points.map(([column, row], i) => (
        <circle key={i} cx={x(column)} cy={y(row)} r={2.6} fill={color} />
      ))}
    </svg>
  )
}

function Bar({ share, testid }: { share: number | null; testid: string }) {
  return (
    <div data-testid={testid} style={track}>
      <div style={{ ...fill, width: share === null ? '30%' : `${Math.round(100 * share)}%`,
                    opacity: share === null ? 0.5 : 1 }} />
    </div>
  )
}

/** The fit from 0 to 1: where it started (faint), where it ended, and the
 *  level a fit must reach to be trusted (the tick). */
function FitBar({ fit, before, minFit }: { fit: number; before: number; minFit: number }) {
  const share = (v: number) => `${Math.round(100 * Math.min(Math.max(v, 0), 1))}%`
  return (
    <div style={track} title={`fit ${fit.toFixed(2)}, from ${before.toFixed(2)}; trusted above ${minFit}`}>
      <div style={{ ...fill, width: share(before), background: '#45475a' }} />
      <div style={{ ...fill, width: share(fit), background: fit >= minFit ? SOURCE_COLOR.found : '#f38ba8',
                    opacity: 0.85 }} />
      <div style={{ position: 'absolute', left: share(minFit), top: -2, bottom: -2, width: 1, background: '#cdd6f4' }} />
    </div>
  )
}

const row: React.CSSProperties = { display: 'flex', alignItems: 'center', gap: 6, justifyContent: 'space-between' }
const column: React.CSSProperties = { display: 'flex', flexDirection: 'column', gap: 4, alignItems: 'stretch' }
const small: React.CSSProperties = {
  background: '#313244', color: '#cdd6f4', border: '1px solid #45475a', borderRadius: 4,
  padding: '2px 6px', fontSize: 10, cursor: 'pointer',
}
const track: React.CSSProperties = {
  position: 'relative', height: 5, background: '#313244', borderRadius: 3, overflow: 'visible',
}
const fill: React.CSSProperties = {
  position: 'absolute', left: 0, top: 0, bottom: 0, borderRadius: 3, background: '#89b4fa',
}
