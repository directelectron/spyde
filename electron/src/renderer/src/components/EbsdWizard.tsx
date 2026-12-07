/**
 * EbsdWizard.tsx — the staged EBSD-Indexing caret.
 *
 * Deliberately the same four stages as OrientationWizard.tsx, because it is the
 * same job on a different signal — pick a crystal, build a library, check the
 * match under the crosshair, run the field:
 *
 *   1 Load     — the sample phase to index against (or a space group) + voltage.
 *   PC         — the scan's one pattern center (Plot Control's row shows the
 *                same value), and Find, which fits it to the scan's patterns
 *                (`ebsd_find_pattern_center`, EbsdPatternCenterTab.tsx).
 *   2 Library  — angle step + background correction → "Build Dictionary"
 *                (`ebsd_build_dictionary`; also switches the band overlay on).
 *   3 Refine   — how many bands to draw, zone axes, and PC nudges →
 *                `ebsd_refine` (debounced). The matched orientation's Kikuchi
 *                BANDS redraw on the pattern under the crosshair, and the live
 *                NCC + Euler readout streams back on `ebsd_match`.
 *   4 Run      — N best / refinement → "Index Map" (`ebsd_run`).
 *
 * Where the 4D-STEM caret draws matched SPOTS, this one draws matched LINES.
 */
import React from 'react'
import { WizardShell, TabRow, Field, NumInput, Slider, Check, Select, S } from './WizardShell'
import { useDebouncedAction, useWizardEvent } from './wizardHooks'
import { SamplePhasesField, useSamplePhases, structuresOf } from './SamplePhases'
import { structureName } from './PeriodicTable'
import { usePatternCenter } from './PatternCenter'
import {
  EbsdPatternCenterTab, PC_TAB_START, usePatternCenterFind,
} from './EbsdPatternCenterTab'
import type { PcTabState } from './EbsdPatternCenterTab'

/** A dictionary simulated at a center further than this (in shares of the
 *  screen) from the scan's no longer matches it. */
const PC_TOLERANCE = 5e-4

const TABS = ['Load', 'PC', 'Library', 'Refine', 'Run'] as const
type Tab = typeof TABS[number]

type BgMethod = 'dynamic' | 'static' | 'both' | 'none'
const BG_METHODS: readonly { value: BgMethod; label: string }[] = [
  { value: 'dynamic', label: 'Dynamic (per pattern)' },
  { value: 'static', label: 'Static (scan mean)' },
  { value: 'both', label: 'Both' },
  { value: 'none', label: 'None' },
]

interface Props {
  caretPos: React.CSSProperties
  windowId: number
  sendAction: (action: string, payload?: Record<string, unknown>, windowId?: number) => void
  onClose: () => void
}

// Per-window state kept OUTSIDE the component so stepping away and back doesn't
// discard a dictionary that took a minute to build (same reason OrientationWizard
// keeps an _omStore).
interface EbsdSaved {
  tab: Tab; cif: string; spaceGroup: number; voltage: number
  pcx: number; pcy: number; pcz: number
  step: number; minD: number; background: string; bgSigma: number
  nBands: number; zoneAxes: boolean
  keep: number; refine: boolean; refineSteps: number
  /** The structure the dictionary was built from, or null before any build. */
  builtFor: string | null
  /** The pattern center the dictionary was simulated at. */
  builtPc: number[] | null
  pcTab: PcTabState
}
const _ebsdStore = new Map<number, EbsdSaved>()

export function EbsdWizard({ caretPos, windowId, sendAction, onClose }: Props) {
  const saved = _ebsdStore.get(windowId)
  const [tab, setTab] = React.useState<Tab>(saved?.tab ?? 'Load')
  // EBSD indexes against ONE structure: the chosen phase's, or the first phase
  // that has one when the choice is gone (removed, or never made).
  const phases = useSamplePhases(windowId)
  const structures = structuresOf(phases)
  const [chosenCif, setChosenCif] = React.useState(saved?.cif ?? '')
  const cif = structures.includes(chosenCif) ? chosenCif : (structures[0] ?? '')
  const [spaceGroup, setSpaceGroup] = React.useState(saved?.spaceGroup ?? 225)
  const [voltage, setVoltage] = React.useState(saved?.voltage ?? 20)
  // The scan's one pattern center, which Plot Control and the strain caret
  // show too. The Refine sliders keep their own copy while they are dragged.
  const center = usePatternCenter(windowId)
  const [pcx, setPcx] = React.useState(saved?.pcx ?? center?.x ?? 0.5)
  const [pcy, setPcy] = React.useState(saved?.pcy ?? center?.y ?? 0.5)
  const [pcz, setPcz] = React.useState(saved?.pcz ?? center?.z ?? 0.55)
  React.useEffect(() => {
    if (!center) return
    setPcx(center.x); setPcy(center.y); setPcz(center.z)
  }, [center?.x, center?.y, center?.z])  // eslint-disable-line react-hooks/exhaustive-deps
  const [pcTab, setPcTab] = React.useState<PcTabState>(saved?.pcTab ?? PC_TAB_START)
  const { progress, setProgress } = usePatternCenterFind(windowId, pcTab, setPcTab)
  const [step, setStep] = React.useState(saved?.step ?? 4.0)
  const [minD, setMinD] = React.useState(saved?.minD ?? 0.7)
  const [background, setBackground] = React.useState<BgMethod>(
    (saved?.background as BgMethod) ?? 'dynamic')
  const [bgSigma, setBgSigma] = React.useState(saved?.bgSigma ?? 8.0)
  const [nBands, setNBands] = React.useState(saved?.nBands ?? 12)
  const [zoneAxes, setZoneAxes] = React.useState(saved?.zoneAxes ?? false)
  const [keep, setKeep] = React.useState(saved?.keep ?? 4)
  const [refine, setRefine] = React.useState(saved?.refine ?? true)
  const [refineSteps, setRefineSteps] = React.useState(saved?.refineSteps ?? 120)
  // A dictionary only serves the structure it was built from; the phases can
  // change under it from the dock or another wizard.
  const structureKey = cif || `space group ${spaceGroup}`
  const [builtFor, setBuiltFor] = React.useState<string | null>(saved?.builtFor ?? null)
  const [builtPc, setBuiltPc] = React.useState<number[] | null>(saved?.builtPc ?? null)
  const dictionaryReady = builtFor === structureKey
  const dictionaryStale = builtFor !== null && !dictionaryReady
  // Not a lock: nudging the center on the Refine tab is how the bands are
  // lined up. But the dictionary was simulated at the old one.
  const centerMoved = dictionaryReady && builtPc !== null && center !== null
    && [center.x, center.y, center.z].some((v, i) => Math.abs(v - builtPc[i]) > PC_TOLERANCE)
  const [match, setMatch] = React.useState<null | { phi1: number; Phi: number; phi2: number; score: number }>(null)
  const [status, setStatus] = React.useState(
    saved?.builtFor ? 'Dictionary ready — move the crosshair to check the bands.'
                     : 'Give a phase a structure (or keep the default cubic), then build the dictionary.')

  React.useEffect(() => {
    _ebsdStore.set(windowId, {
      tab, cif, spaceGroup, voltage, pcx, pcy, pcz, step, minD, background,
      bgSigma, nBands, zoneAxes, keep, refine, refineSteps, builtFor, builtPc, pcTab,
    })
  }, [windowId, tab, cif, spaceGroup, voltage, pcx, pcy, pcz, step, minD,
      background, bgSigma, nBands, zoneAxes, keep, refine, refineSteps, builtFor, builtPc, pcTab])

  React.useEffect(() => {
    if (dictionaryStale && (tab === 'Refine' || tab === 'Run')) setTab('Library')
  }, [dictionaryStale, tab])

  // The backend knows the PC the data was recorded with; adopt it so the very
  // first overlay is drawn with the right geometry instead of a guessed centre.
  useWizardEvent('spyde:ebsd_dictionary_ready', windowId, (d) => {
    const n = Number(d.n_orientations ?? 0)
    const pc = d.pc as number[] | undefined
    if (pc && pc.length === 3) { setPcx(pc[0]); setPcy(pc[1]); setPcz(pc[2]); setBuiltPc(pc) }
    setStatus(`Dictionary ready (${n.toLocaleString()} orientations) — move the crosshair.`)
  })
  useWizardEvent('spyde:ebsd_match', windowId, (d) => {
    if (!d.ok) return
    setMatch({
      phi1: Number(d.phi1), Phi: Number(d.Phi), phi2: Number(d.phi2),
      score: Number(d.score),
    })
  })

  const sendRefine = useDebouncedAction(sendAction, 'ebsd_refine', windowId)
  const build = () => {
    setStatus('Building dictionary…')
    sendAction('ebsd_build_dictionary', {
      cif_path: cif, space_group: spaceGroup, accelerating_voltage: voltage,
      // The scan's own center; with none heard yet the backend reads it.
      ...(center ? { pc_x: center.x, pc_y: center.y, pc_z: center.z } : {}),
      step_deg: step, min_dspacing: minD,
      background, background_sigma: bgSigma,
      n_bands: nBands, show_zone_axes: zoneAxes,
    }, windowId)
    setBuiltFor(structureKey)   // backend acks with ebsd_dictionary_ready
    setTab('Refine')
  }
  // Debounced so dragging a PC slider doesn't fire a match per pixel.
  const tune = (next: Partial<{ nBands: number; zoneAxes: boolean; pcx: number; pcy: number; pcz: number }>) => {
    const p = {
      n_bands: next.nBands ?? nBands,
      show_zone_axes: next.zoneAxes ?? zoneAxes,
      pc_x: next.pcx ?? pcx, pc_y: next.pcy ?? pcy, pc_z: next.pcz ?? pcz,
    }
    sendRefine(() => p)
  }
  const run = () => {
    setStatus('Indexing the scan…')
    sendAction('ebsd_run', { keep, refine, refine_steps: refineSteps }, windowId)
  }

  return (
    <WizardShell testid="ebsd-wizard" title="EBSD Indexing" posStyle={caretPos}
      onClose={onClose} closeTestid="ebsd-close" statusTestid="ebsd-status"
      status={dictionaryStale ? 'The structure changed — build the dictionary again.'
        : centerMoved ? 'The pattern center changed — build the dictionary again.' : status}>
      <TabRow tabs={TABS} active={tab} onSelect={setTab} testid={(t) => `ebsd-tab-${t}`}
        locked={(t) => (t === 'Refine' || t === 'Run') && !dictionaryReady} />

      {tab === 'Load' && (
        <div style={S.page}>
          <SamplePhasesField windowId={windowId} sendAction={sendAction} testidPrefix="ebsd" />
          {structures.length > 1 && (
            <Field label="Index against">
              <Select value={cif} testid="ebsd-phase" onChange={setChosenCif}
                options={phases.flatMap(phase => phase.cifPath
                  ? [{ value: phase.cifPath, label: structureName(phase) }] : [])} />
            </Field>
          )}
          {!cif && (
            <>
              <span style={S.hint}>No phase has a structure — a generic cubic band set is used.</span>
              <Field label="Space group">
                <NumInput value={spaceGroup} onChange={setSpaceGroup} step="1" width={60} testid="ebsd-spacegroup" />
              </Field>
            </>
          )}
          <Field label="Voltage (kV)">
            <NumInput value={voltage} onChange={setVoltage} step="1" width={60} testid="ebsd-voltage" />
          </Field>
        </div>
      )}

      {tab === 'PC' && (
        <EbsdPatternCenterTab windowId={windowId} center={center} cif={cif} voltage={voltage}
          saved={pcTab} progress={progress} sendAction={sendAction}
          onStart={() => setProgress({ stage: 'starting', done: 0, total: 0 })} />
      )}

      {tab === 'Library' && (
        <div style={S.page}>
          <Field label="Angle step (°)">
            <NumInput value={step} onChange={setStep} step="0.5" width={60} testid="ebsd-step" />
          </Field>
          <Field label="Min d (Å)">
            <NumInput value={minD} onChange={setMinD} step="0.05" width={60} testid="ebsd-mind" />
          </Field>
          <Field label="Background">
            <Select value={background} options={BG_METHODS}
              onChange={setBackground} testid="ebsd-background" />
          </Field>
          <Field label="σ (px)">
            <NumInput value={bgSigma} onChange={setBgSigma} step="0.5" width={60} testid="ebsd-bgsigma" />
          </Field>
          <div style={S.hint}>
            A finer step indexes closer but costs simulation time and slows the
            live preview.
          </div>
          <button data-testid="ebsd-build" style={S.primary} onClick={build}>
            {centerMoved ? 'Rebuild Dictionary' : 'Build Dictionary'}
          </button>
        </div>
      )}

      {tab === 'Refine' && (
        <div style={S.page}>
          <div style={S.hint}>
            Move the crosshair on the navigator: the matched orientation&apos;s
            Kikuchi bands are drawn on the pattern. Nudge the PC until the lines
            sit on the bands.
          </div>
          <div data-testid="ebsd-match" style={S.hint}>
            {match
              ? `NCC ${match.score.toFixed(3)} — φ1 ${match.phi1.toFixed(1)}° Φ ${match.Phi.toFixed(1)}° φ2 ${match.phi2.toFixed(1)}°`
              : 'No match yet — move the crosshair.'}
          </div>
          <Field label="Bands">
            <Slider testid="ebsd-nbands" value={nBands} min={1} max={40} step={1}
              onChange={(n) => { setNBands(n); tune({ nBands: n }) }} />
          </Field>
          <Check testid="ebsd-zone-axes" checked={zoneAxes} label="Mark zone axes"
            onChange={(b) => { setZoneAxes(b); tune({ zoneAxes: b }) }} />
          <Field label="PC x">
            <Slider testid="ebsd-refine-pcx" value={pcx} min={0.2} max={0.8} step={0.005}
              onChange={(n) => { setPcx(n); tune({ pcx: n }) }} />
          </Field>
          <Field label="PC y">
            <Slider testid="ebsd-refine-pcy" value={pcy} min={0.2} max={0.8} step={0.005}
              onChange={(n) => { setPcy(n); tune({ pcy: n }) }} />
          </Field>
          <Field label="Distance">
            <Slider testid="ebsd-refine-pcz" value={pcz} min={0.2} max={1.2} step={0.005}
              onChange={(n) => { setPcz(n); tune({ pcz: n }) }} />
          </Field>
        </div>
      )}

      {tab === 'Run' && (
        <div style={S.page}>
          <Field label="N best">
            <NumInput value={keep} onChange={setKeep} step="1" width={56} testid="ebsd-keep" />
          </Field>
          <div style={S.hint}>
            More than one match per pattern is what the orientation-similarity
            quality map needs.
          </div>
          <Check testid="ebsd-do-refine" checked={refine} label="Refine orientations"
            onChange={setRefine} />
          {refine && (
            <Field label="Steps">
              <NumInput value={refineSteps} onChange={setRefineSteps} step="10" width={64} testid="ebsd-refine-steps" />
            </Field>
          )}
          <button data-testid="ebsd-run" style={S.primary} onClick={run}>Index Map</button>
        </div>
      )}
    </WizardShell>
  )
}
