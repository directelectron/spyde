/**
 * PhaseViewerCard.tsx — one phase's viewer: [master pattern] [unit cell]
 * [detector], and under them the microscope set-up it is simulated in.
 *
 * The card knows nothing about where it is mounted. The host passes the
 * phase's figure and set-up (both from the backend's phase viewer) and an
 * `onChange` that forwards one change back; SpyDE pops a stack of these out
 * of the sidebar, and the same card fits any host that can do those two.
 *
 * Numbers commit on Enter or blur rather than per keystroke: each commit
 * moves the detector, and a half-typed value is not a set-up anyone means.
 *
 * The card shows its three panes the moment it opens, as outlines, and the
 * figure lands over them once the first, coarse simulation is done; a bar
 * along the bottom of the panes follows the finer ones filling in.
 */
import React from 'react'
import { CopyableError } from './CopyableError'
import type { PhaseSetupMessage, PhaseSetupField } from '../kernel/protocol'
import { SeamlessFigureFrame } from './ReportFigureCell'
import { Toggle } from './WizardShell'

/** The figure's size; matches phase_viewer.FIGURE_SIZE. */
const FIGURE_W = 744
const FIGURE_H = 248

export type PhaseSetupChange =
  | { field: string, value: number }
  | { master: 'bands' | 'full' }
  | { spots: boolean }
  | { labels: boolean }
  | { solve_pc: true }

interface Props {
  phaseId: string
  setup?: PhaseSetupMessage
  figure?: { figId: string, filePath: string | null, title: string }
  iframeRefs: React.MutableRefObject<Map<string, HTMLIFrameElement>>
  replayState: (figId: string, target?: HTMLIFrameElement) => void
  onChange: (change: PhaseSetupChange) => void
  onClose: () => void
}

export function PhaseViewerCard({ phaseId, setup, figure, iframeRefs, replayState,
  onChange, onClose }: Props) {
  return (
    <section style={S.card} data-testid={`phase-viewer-${phaseId}`}
      aria-label={`Phase viewer: ${setup?.title ?? ''}`}>
      <header style={S.header}>
        <span style={S.title}>{setup?.title ?? 'Phase'}</span>
        {setup?.subtitle && <span style={S.subtitle}>{setup.subtitle}</span>}
        <span style={{ flex: 1 }} />
        <button style={S.close} onClick={onClose} aria-label="Close phase viewer"
          data-testid={`phase-viewer-close-${phaseId}`}>✕</button>
      </header>

      <div style={S.figure}>
        <PaneOutlines phaseId={phaseId} />
        {figure && (
          <div style={S.figureLayer}>
            <SeamlessFigureFrame figId={figure.figId} filePath={figure.filePath}
              title={figure.title} iframeRefs={iframeRefs} replayState={replayState} />
          </div>
        )}
        <FillBar phaseId={phaseId} fill={figure ? setup?.fill : undefined} />
      </div>

      {setup && <SetupForm setup={setup} phaseId={phaseId} onChange={onChange} />}
    </section>
  )
}

function SetupForm({ setup, phaseId, onChange }: {
  setup: PhaseSetupMessage, phaseId: string, onChange: (change: PhaseSetupChange) => void
}) {
  const full = setup.full
  const fullHint = !full.available ? 'Needs de_ebsd installed'
    : !full.applies ? 'A backscatter master pattern: SEM only'
      : full.state === 'computing' ? 'Simulating — about a second on a GPU'
        : full.state === 'error' ? full.note : ''
  const [geometryOpen, setGeometryOpen] = React.useState(false)
  const guesses = setup.fields.filter(field => field.source === 'default').length
  return (
    <div style={S.form}>
      <div style={S.row}>
        <span style={S.label}>Master pattern</span>
        <Segmented testid={`phase-master-${phaseId}`} value={setup.master}
          options={[['bands', 'Kinematic bands'], ['full', 'Full simulation']]}
          disabled={{ full: !full.available || !full.applies || full.state === 'computing' }}
          onPick={(master) => onChange({ master: master as 'bands' | 'full' })} />
        {fullHint && (full.state === 'error'
          ? <span style={S.muted} data-testid={`phase-full-note-${phaseId}`}>
              <CopyableError inline testid={`phase-full-error-${phaseId}`} message={fullHint} />
            </span>
          : <span style={S.muted} data-testid={`phase-full-note-${phaseId}`}>{fullHint}</span>)}
      </div>

      {/* Spots form in transmission; an EBSD screen sees only the bands. */}
      {setup.spots_apply && (
        <div style={S.row}>
          <Toggle testid={`phase-spots-${phaseId}`} checked={setup.spots}
            label="Diffraction spots" onChange={(spots) => onChange({ spots })} />
          {setup.spots && (
            <Toggle testid={`phase-labels-${phaseId}`} checked={setup.labels}
              label={`${setup.label_indices ?? 'hkl'} labels`}
              title="Label the strongest spots with their Miller indices"
              onChange={(labels) => onChange({ labels })} />
          )}
        </div>
      )}

      {/* The geometry is only needed to match real data, so it stays folded
          away; its summary line says what it is set to. */}
      <button style={S.disclosure} aria-expanded={geometryOpen}
        onClick={() => setGeometryOpen(open => !open)}
        data-testid={`phase-geometry-${phaseId}`}>
        <span>{geometryOpen ? '▾' : '▸'} {setup.microscope} geometry</span>
        <span style={S.summary}>{summarise(setup)}</span>
        {guesses > 0 && (
          <span style={SOURCE_TONE.default}
            title="Not in the metadata — defaults; check them before matching data">
            {guesses} default{guesses > 1 ? 's' : ''}
          </span>
        )}
      </button>
      {geometryOpen && (
        <>
          <div style={S.fields}>
            {setup.fields.filter(field => !isPc(field)).map(field => (
              <FieldInput key={field.key} field={field} phaseId={phaseId}
                onCommit={(value) => onChange({ field: field.key, value })} />
            ))}
          </div>
          {/* The pattern centre is one point; its three coordinates read as one row. */}
          {setup.fields.some(isPc) && (
            <div style={S.pcRow} data-testid={`phase-pc-${phaseId}`}>
              <span style={S.pcLabel}>Pattern centre</span>
              {setup.fields.filter(isPc).map(field => (
                <FieldInput key={field.key} field={field} phaseId={phaseId}
                  label={field.key.slice(3)}
                  onCommit={(value) => onChange({ field: field.key, value })} />
              ))}
              {setup.solve?.available && (
                <button style={S.solve} disabled={setup.solve.state === 'solving'}
                  onClick={() => onChange({ solve_pc: true })}
                  title="Fit the pattern centre to patterns read across the scan"
                  data-testid={`phase-solve-pc-${phaseId}`}>
                  {setup.solve.state === 'solving' ? 'Solving…' : 'Solve from data'}
                </button>
              )}
            </div>
          )}
          {setup.solve?.note && (setup.solve.state === 'error'
            ? <span style={S.solveWarn} data-testid={`phase-solve-note-${phaseId}`}>
                <CopyableError testid={`phase-solve-error-${phaseId}`} message={setup.solve.note} />
              </span>
            : <span style={S.muted} data-testid={`phase-solve-note-${phaseId}`}>{setup.solve.note}</span>
          )}
        </>
      )}
    </div>
  )
}

/** The three panes as outlines, so the card has its shape the moment it
 *  opens; the figure covers them once it has painted. */
function PaneOutlines({ phaseId }: { phaseId: string }) {
  return (
    <div style={S.outlines} data-testid={`phase-skeleton-${phaseId}`} aria-hidden>
      {[['Master pattern', S.sphereGlyph], ['Unit cell', S.cellGlyph],
        ['Detector', S.detectorGlyph]].map(([title, glyph]) => (
        <div key={title as string} style={S.pane}>
          <span style={S.paneTitle}>{title as string}</span>
          <span style={glyph as React.CSSProperties} />
        </div>
      ))}
    </div>
  )
}

/** How far the simulation has filled in: indeterminate until the figure
 *  arrives, then one step per finer master pattern. Stays mounted with
 *  `data-state` so a test can wait for "complete". */
function FillBar({ phaseId, fill }: {
  phaseId: string, fill?: { done: number, total: number }
}) {
  const complete = !!fill && fill.done >= fill.total
  const fraction = fill && fill.total > 0 ? fill.done / fill.total : 0
  return (
    <div style={{ ...S.fillTrack, opacity: complete ? 0 : 1 }}
      data-testid={`phase-fill-${phaseId}`} data-state={complete ? 'complete' : 'filling'}
      role="progressbar" aria-label="Simulating"
      aria-valuemin={0} aria-valuemax={fill?.total ?? 1} aria-valuenow={fill?.done ?? 0}>
      <style>{'@keyframes spyde-phase-fill { from { margin-left: -30% } to { margin-left: 100% } }'}</style>
      <div style={fill ? { ...S.fillBar, width: `${fraction * 100}%` } : S.fillPulse} />
    </div>
  )
}

/** One line saying what the geometry is set to, for the folded header. */
function summarise(setup: PhaseSetupMessage): string {
  const v = Object.fromEntries(setup.fields.map(f => [f.key, f.value]))
  const n = (x: number, digits = 0) => x.toFixed(digits)
  if (setup.microscope === 'SEM') {
    return `${n(v.beam_energy, 1)} kV · tilt ${n(v.sample_tilt, 1)}° · `
      + `PC ${n(v.pc_x, 3)} ${n(v.pc_y, 3)} ${n(v.pc_z, 3)}`
  }
  return `${n(v.beam_energy)} kV · ${n(v.camera_length)} mm`
}

const isPc = (field: PhaseSetupField) => field.key.startsWith('pc_')

function FieldInput({ field, phaseId, onCommit, label }: {
  field: PhaseSetupField, phaseId: string, onCommit: (value: number) => void,
  label?: string
}) {
  const [text, setText] = React.useState(format(field.value))
  React.useEffect(() => { setText(format(field.value)) }, [field.value])
  const commit = () => {
    const value = Number(text)
    if (Number.isFinite(value) && value !== field.value) onCommit(value)
    else setText(format(field.value))
  }
  return (
    <label style={S.field} title={SOURCE_TITLE[field.source]}>
      <span style={label ? S.pcAxis : S.fieldLabel}>{label ?? field.label}</span>
      <span style={S.fieldValue}>
        <input type="number" value={text} step={field.step} style={S.input}
          onChange={(e) => setText(e.currentTarget.value)}
          onBlur={commit}
          onKeyDown={(e) => { if (e.key === 'Enter') e.currentTarget.blur() }}
          data-testid={`phase-field-${phaseId}-${field.key}`} />
        <span style={S.unit}>{field.unit}</span>
      </span>
      <span style={{ ...S.source, ...SOURCE_TONE[field.source] }}>{field.source}</span>
    </label>
  )
}

function Segmented({ value, options, onPick, disabled = {}, testid }: {
  value: string, options: [string, string][], onPick: (value: string) => void,
  disabled?: Record<string, boolean>, testid: string
}) {
  return (
    <div role="radiogroup" style={S.segmented} data-testid={testid}>
      {options.map(([key, label]) => (
        <button key={key} role="radio" aria-checked={value === key}
          disabled={!!disabled[key]} onClick={() => value !== key && onPick(key)}
          style={value === key ? S.segmentOn : S.segment}
          data-testid={`${testid}-${key}`}>{label}</button>
      ))}
    </div>
  )
}

const format = (value: number) => String(Number(value.toPrecision(6)))

const SOURCE_TITLE: Record<string, string> = {
  metadata: 'Read from the signal’s metadata',
  data: 'Recorded on the data when it was made',
  default: 'Not in the metadata — a default; check it',
}
const SOURCE_TONE: Record<string, React.CSSProperties> = {
  metadata: { color: '#a6e3a1' },
  data: { color: '#89b4fa' },
  default: { color: '#f9e2af' },
}

const S: Record<string, React.CSSProperties> = {
  card: {
    width: FIGURE_W + 16, boxSizing: 'border-box', padding: 8,
    background: '#181825', border: '1px solid #313244', borderRadius: 8,
    boxShadow: '0 8px 24px rgba(0,0,0,0.45)', display: 'flex',
    flexDirection: 'column', gap: 8, color: '#cdd6f4',
  },
  header: { display: 'flex', alignItems: 'baseline', gap: 8 },
  title: { fontSize: 12, fontWeight: 700 },
  subtitle: { fontSize: 10, color: '#a6adc8' },
  close: {
    background: 'none', border: 'none', color: '#6c7086', cursor: 'pointer',
    fontSize: 13, width: 28, height: 24,
  },
  figure: {
    position: 'relative', width: FIGURE_W, height: FIGURE_H, background: '#11111b',
    borderRadius: 4, overflow: 'hidden',
  },
  figureLayer: { position: 'absolute', inset: 0, display: 'flex' },
  outlines: { position: 'absolute', inset: 0, display: 'flex' },
  pane: {
    flex: 1, display: 'flex', flexDirection: 'column', alignItems: 'center',
    justifyContent: 'center', gap: 10, position: 'relative',
  },
  paneTitle: { position: 'absolute', top: 6, fontSize: 10, color: '#6c7086' },
  sphereGlyph: {
    width: 150, height: 150, borderRadius: '50%', border: '1px solid #313244',
    background: 'radial-gradient(circle at 40% 35%, #1e1e2e, #11111b 70%)',
  },
  cellGlyph: { width: 80, height: 80, border: '1px solid #313244' },
  detectorGlyph: {
    width: 190, height: 190, border: '1px solid #313244',
    backgroundImage: 'radial-gradient(circle, #313244 2px, transparent 2.5px)',
    backgroundSize: '38px 38px', backgroundPosition: 'center',
  },
  fillTrack: {
    position: 'absolute', left: 0, right: 0, bottom: 0, height: 3, background: '#1e1e2e',
    transition: 'opacity 0.4s', pointerEvents: 'none', overflow: 'hidden',
  },
  fillBar: { height: '100%', background: '#89b4fa', transition: 'width 0.3s' },
  fillPulse: {
    height: '100%', width: '30%', background: '#89b4fa',
    animation: 'spyde-phase-fill 1.2s ease-in-out infinite',
  },
  form: { display: 'flex', flexDirection: 'column', gap: 6 },
  row: { display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' },
  label: { fontSize: 10, color: '#a6adc8' },
  muted: { fontSize: 10, color: '#6c7086' },
  fields: {
    display: 'grid', gridTemplateColumns: 'repeat(3, minmax(0, 1fr))', gap: '4px 12px',
  },
  field: { display: 'flex', alignItems: 'center', gap: 6, minWidth: 0 },
  pcRow: {
    display: 'grid', gridTemplateColumns: 'auto repeat(3, minmax(0, 1fr)) auto',
    alignItems: 'center', gap: '4px 12px',
  },
  solve: {
    background: '#1e1e2e', color: '#89b4fa', border: '1px solid #313244', borderRadius: 4,
    fontSize: 10, padding: '3px 8px', cursor: 'pointer', whiteSpace: 'nowrap',
  },
  solveWarn: { fontSize: 10, color: '#f9e2af' },
  pcLabel: { fontSize: 10, color: '#a6adc8', whiteSpace: 'nowrap' },
  pcAxis: { fontSize: 10, color: '#a6adc8' },
  fieldLabel: { fontSize: 10, color: '#a6adc8', flex: 1, whiteSpace: 'nowrap' },
  fieldValue: { display: 'flex', alignItems: 'center', gap: 3 },
  input: {
    width: 64, background: '#1e1e2e', border: '1px solid #313244', borderRadius: 4,
    color: '#cdd6f4', fontSize: 11, padding: '2px 4px', fontFamily: 'ui-monospace, Consolas, monospace',
  },
  unit: { fontSize: 10, color: '#6c7086', width: 18 },
  source: { fontSize: 9, width: 46 },
  segmented: {
    display: 'flex', border: '1px solid #313244', borderRadius: 6, overflow: 'hidden',
  },
  segment: {
    background: '#1e1e2e', color: '#a6adc8', border: 'none', fontSize: 10,
    padding: '3px 10px', cursor: 'pointer',
  },
  segmentOn: {
    background: '#89b4fa', color: '#11111b', border: 'none', fontSize: 10,
    padding: '3px 10px', fontWeight: 700, cursor: 'pointer',
  },
  disclosure: {
    display: 'flex', alignItems: 'center', gap: 10, background: 'none', border: 'none',
    borderTop: '1px solid #313244', padding: '6px 0 0', color: '#a6adc8', fontSize: 10,
    cursor: 'pointer', textAlign: 'left',
  },
  summary: { color: '#6c7086', fontFamily: 'ui-monospace, Consolas, monospace', flex: 1 },
}
