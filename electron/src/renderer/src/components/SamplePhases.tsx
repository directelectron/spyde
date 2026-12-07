/**
 * SamplePhases.tsx — the sample's phases as the indexing wizards (Orientation
 * Mapping, Vector Orientation Mapping, EBSD) show them on their Load tab.
 *
 * The phases belong to the SAMPLE, not to a wizard: this lists them and opens
 * the same popout the dock opens, so a structure chosen here is the one the
 * dock shows and every other wizard indexes with.
 */
import React from 'react'
import { useSpyDE } from '../kernel/SpyDEContext'
import type { SamplePhase } from '../kernel/SpyDEContext'
import {
  PeriodicTable, PhaseMark, colorOf, majorElements, newPhaseId, structureName, structureTone,
} from './PeriodicTable'
import { S } from './WizardShell'

type SendAction = (action: string, payload?: Record<string, unknown>, windowId?: number) => void

// One empty list for every window without a composition, so a caller's effect
// that depends on the phases does not run on every render.
const NO_PHASES: SamplePhase[] = []

export function useSamplePhases(windowId: number): SamplePhase[] {
  const { state } = useSpyDE()
  return state.composition.get(windowId)?.phases ?? NO_PHASES
}

/** The structure files of the phases that have one, in phase order. */
export const structuresOf = (phases: SamplePhase[]) =>
  phases.map(phase => phase.cifPath).filter((path): path is string => !!path)

/** A phase as a wizard names it: what its structure is made of. */
const phaseName = (phase: SamplePhase, index: number) =>
  majorElements(phase).join('-') || `phase ${index + 1}`

/** The names of the phases that have no structure yet, in phase order. */
const undefinedNames = (phases: SamplePhase[]) =>
  phases.flatMap((phase, index) => (phase.cifPath ? [] : [phaseName(phase, index)]))

/** "Generating without Zr-O — no structure set." for the phases a library
 *  will leave out, or null when none are. */
export function missingStructures(phases: SamplePhase[]): string | null {
  const names = undefinedNames(phases)
  return names.length ? `Generating without ${names.join(', ')} — no structure set.` : null
}

/** What a wizard's status says before anything has been run: the next step,
 *  given the sample's phases as they stand. */
export function phasesStatus(phases: SamplePhase[]): string {
  if (phases.length === 0) return 'Add a phase to begin.'
  if (structuresOf(phases).length === 0) return 'Give a phase a structure to begin.'
  const names = undefinedNames(phases)
  return names.length
    ? `No structure yet for ${names.join(', ')}: the library leaves it out.`
    : 'Phases ready: generate the library.'
}

/**
 * The phases as a list that is also the way in: each row says at a glance
 * whether its phase has a structure, and opens the popout on that phase; an
 * amber "＋ Structure" on a row is the one click from an undefined phase to
 * defining it. The "＋ Phase" tile under the list is always there, and with no
 * phases it is the whole field.
 */
export function SamplePhasesField({ windowId, sendAction, testidPrefix }: {
  windowId: number
  sendAction: SendAction
  /** `om` → `om-add-phase`, `om-cif-list`, `om-phase-0`, `om-define-0`, and so on. */
  testidPrefix: string
}) {
  const phases = useSamplePhases(windowId)
  // The phase the popout opens on, or null while it is closed.
  const [editing, setEditing] = React.useState<string | null>(null)
  return (
    <>
      <label style={S.lbl}>Sample phases</label>
      <div data-testid={`${testidPrefix}-cif-list`} style={F.list}>
        {phases.map((phase, index) => {
          const defined = !!phase.cifPath
          return (
            <button key={phase.id} data-testid={`${testidPrefix}-phase-${index}`}
              data-defined={defined ? 'true' : 'false'}
              style={defined ? F.row : F.rowNeeded}
              title={phase.cifPath ?? 'Needs a structure: click to set one'}
              onClick={() => setEditing(phase.id)}>
              <PhaseMark defined={defined} />
              <span style={F.elements}>
                {phase.elements.length === 0
                  ? <span style={F.none}>{phaseName(phase, index)}</span>
                  : phase.elements.map(symbol => (
                    <span key={symbol} style={{ color: colorOf(symbol),
                      opacity: phase.trace.includes(symbol) ? 0.55 : 1 }}>{symbol}</span>
                  ))}
              </span>
              {defined
                ? <span style={{ ...F.structure, ...structureTone(phase) }}>{structureName(phase)}</span>
                : <span data-testid={`${testidPrefix}-define-${index}`} style={F.define}>＋ Structure</span>}
            </button>
          )
        })}
        <button data-testid={`${testidPrefix}-add-phase`}
          style={phases.length ? F.add : F.addEmpty}
          onClick={() => setEditing(newPhaseId())}>
          {phases.length ? '＋ Phase' : '＋ No phases yet: add one'}
        </button>
      </div>
      {editing && (
        <PeriodicTable windowId={windowId} phases={phases} sendAction={sendAction}
          initialPhaseId={editing} onClose={() => setEditing(null)} />
      )}
    </>
  )
}

const F: Record<string, React.CSSProperties> = {
  list: { display: 'flex', flexDirection: 'column', gap: 3 },
  row: {
    display: 'flex', alignItems: 'center', gap: 6, width: '100%', textAlign: 'left',
    background: '#11111b', border: '1px solid #313244', borderRadius: 4,
    padding: '3px 6px', cursor: 'pointer',
  },
  rowNeeded: {
    display: 'flex', alignItems: 'center', gap: 6, width: '100%', textAlign: 'left',
    background: 'rgba(250,179,135,0.06)', border: '1px dashed #fab387', borderRadius: 4,
    padding: '3px 6px', cursor: 'pointer',
  },
  elements: { display: 'flex', gap: 4, fontSize: 11, fontWeight: 700, flex: 1, minWidth: 0 },
  none: { color: '#6c7086', fontWeight: 400, fontStyle: 'italic' },
  structure: { fontSize: 10, maxWidth: '55%' },
  define: {
    fontSize: 10, fontWeight: 600, color: '#11111b', background: '#fab387',
    borderRadius: 8, padding: '1px 7px', whiteSpace: 'nowrap',
  },
  add: {
    background: 'none', border: '1px dashed #585b70', color: '#89b4fa', borderRadius: 4,
    padding: '3px 6px', fontSize: 10, fontWeight: 600, cursor: 'pointer',
  },
  addEmpty: {
    background: 'rgba(137,180,250,0.08)', border: '1px dashed #89b4fa', color: '#89b4fa',
    borderRadius: 6, padding: '10px 6px', fontSize: 11, fontWeight: 600, cursor: 'pointer',
  },
}
