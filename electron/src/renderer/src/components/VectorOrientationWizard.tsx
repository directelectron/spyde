/**
 * VectorOrientationWizard.tsx — staged Vector-Orientation-Mapping caret.
 *
 * Fits orientation + STRAIN from the tree's diffraction vectors (sparse matcher):
 *   1 Load    — the SAMPLE's phases (composition + structure, shared with the
 *               dock) + accelerating voltage.
 *   2 Library — angle resolution + min intensity → `vom_generate_library`.
 *   3 Refine  — the matcher's pairing distance + excitation width re-fit the
 *               pattern under the crosshair live (`vom_refine`); the matched
 *               pattern (green) tracks the measured vectors (red) and the
 *               recovered strain/residual is shown. Both are Å⁻¹ on the slider
 *               and Å⁻¹ on the wire, as the schema declares them.
 *   4 Run     — fit every position with Refine's settings → `vom_run` (IPF-Z +
 *               εxx/εyy/εxy windows). No strain cap: the matcher solves the
 *               deformation in closed form and has nothing to bound. With
 *               "Solve detector scale" the run corrects the detector's scale
 *               from every paired peak and refits; when it had to, a prompt
 *               offers to write the corrected scale to the dataset
 *               (`vom_apply_scale`).
 */
import React from 'react'
import { WizardShell, TabRow, Field, NumInput, Slider, Check, S } from './WizardShell'
import { useDebouncedAction, useWizardEvent } from './wizardHooks'
import type { ErrorInfo } from '../kernel/errorCopy'
import { SamplePhasesField, useSamplePhases, structuresOf, missingStructures, phasesStatus } from './SamplePhases'

const TABS = ['Load', 'Library', 'Refine', 'Run'] as const
type Tab = typeof TABS[number]

interface Props {
  caretPos: React.CSSProperties
  windowId: number
  sendAction: (action: string, payload?: Record<string, unknown>, windowId?: number) => void
  onClose: () => void
}

interface VomFit {
  ok: boolean; exx?: number | null; eyy?: number | null; exy?: number | null
  residual?: number | null; friedel?: number | null; matched?: number
  // The same distance over the matched peaks alone; null with none matched.
  matched_residual?: number | null
  // Over the strong diffracted peaks only: the number that says whether the
  // bright spots sit on the template (faint disks the simulation leaves out
  // inflate `residual` on a fit that is right).
  strong_residual?: number | null
  correlation?: number | null; reliability?: number | null
  phase?: string
}

// The detector-scale solve's offer, as `vom_scale` sends it.
interface VomScale {
  found: boolean
  x_percent?: number; y_percent?: number
  scale_x?: number; scale_y?: number; units?: string
  phases?: string[]; phases_agree?: boolean | null
  dataset?: string
}

// Per-window wizard state, kept OUTSIDE the component so it survives the
// caret unmounting when you "step away" from the plot — the backend keeps the
// built template library on the tree, so we must NOT make the user regenerate it
// (a ~1 min rebuild) just because the React caret was torn down and remounted.
interface VomSaved {
  tab: Tab; voltage: number; resolution: number; inPlaneResolution: number; minInt: number
  pairDistance: number; sigmaExcitation: number
  smooth: boolean; rescuePasses: number
  smoothOrientations: boolean; grainThreshold: number; libReady: boolean
  solveScale: boolean
}
const _vomStore = new Map<number, VomSaved>()

export function VectorOrientationWizard({ caretPos, windowId, sendAction, onClose }: Props) {
  const saved = _vomStore.get(windowId)
  const [tab, setTab] = React.useState<Tab>(saved?.tab ?? 'Load')
  const phases = useSamplePhases(windowId)
  const [voltage, setVoltage] = React.useState(saved?.voltage ?? 200)
  const [resolution, setResolution] = React.useState(saved?.resolution ?? 1.0)
  const [inPlaneResolution, setInPlaneResolution] = React.useState(saved?.inPlaneResolution ?? 5.0)
  const [minInt, setMinInt] = React.useState(saved?.minInt ?? 0.0001)
  const [pairDistance, setPairDistance] = React.useState(saved?.pairDistance ?? 0.05)        // Å⁻¹
  const [sigmaExcitation, setSigmaExcitation] = React.useState(saved?.sigmaExcitation ?? 0.04)  // Å⁻¹
  const [smooth, setSmooth] = React.useState(saved?.smooth ?? true)
  const [rescuePasses, setRescuePasses] = React.useState(saved?.rescuePasses ?? 3)
  const [smoothOrientations, setSmoothOrientations] = React.useState(saved?.smoothOrientations ?? false)
  const [grainThreshold, setGrainThreshold] = React.useState(saved?.grainThreshold ?? 5.0)
  const [libReady, setLibReady] = React.useState(saved?.libReady ?? false)
  const [solveScale, setSolveScale] = React.useState(saved?.solveScale ?? true)
  const [scalePrompt, setScalePrompt] = React.useState<VomScale | null>(null)
  const [fit, setFit] = React.useState<VomFit | null>(null)
  // Null until something has been run: the phases' own state says what is next.
  const [status, setStatus] = React.useState<string | null>(
    saved?.libReady ? 'Library ready — move the crosshair to refine, or Compute Maps.' : null)
  // A failed library build, kept for the footer's Copy (it shows while the status
  // still says so).
  const [statusError, setStatusError] = React.useState<ErrorInfo | null>(null)

  // Persist the state for this window on every change so reopening restores it.
  React.useEffect(() => {
    _vomStore.set(windowId, { tab, voltage, resolution, inPlaneResolution, minInt,
      pairDistance, sigmaExcitation, smooth, rescuePasses,
      smoothOrientations, grainThreshold, libReady, solveScale })
  }, [windowId, tab, voltage, resolution, inPlaneResolution, minInt, pairDistance,
      sigmaExcitation, smooth, rescuePasses, smoothOrientations, grainThreshold, libReady,
      solveScale])

  // Debounced live refine — a pending refine is cancelled on unmount so
  // vom_refine can't fire at a torn-down preview mid-debounce.
  const sendRefine = useDebouncedAction(sendAction, 'vom_refine', windowId)

  // The library builds off-thread; its reply is what ends "Generating library…".
  useWizardEvent('spyde:vom_library_ready', windowId, (detail) => {
    if (detail.ok) {
      // A note says the library was built coarser than asked, to fit in memory,
      // or that a phase's symmetry was found from its atoms.
      setStatus(`Library ready (${Number(detail.n_templates ?? 0).toLocaleString()} templates) — `
        + 'move the crosshair to refine, or Compute Maps.'
        + (detail.note ? ` ${String(detail.note)}.` : ''))
    } else {
      setLibReady(false)
      setTab('Library')
      const failure = `Library failed: ${String(detail.error ?? 'unknown error')}`
      setStatus(failure)
      setStatusError({ message: failure, details: detail.details == null ? null : String(detail.details) })
    }
  })

  // Live single-pattern fit readout streamed from the backend overlay.
  useWizardEvent('spyde:vom_fit', windowId, (d) => {
    setFit(d as unknown as VomFit)
  })

  // Sent at the end of every run; one that corrected the detector scale
  // offers to keep it.
  useWizardEvent('spyde:vom_scale', windowId, (d) => {
    const offer = d as unknown as VomScale
    setScalePrompt(offer.found ? offer : null)
    setStatus(offer.found ? 'Maps ready: detector scale solved and refitted.' : 'Maps ready.')
  })
  useWizardEvent('spyde:vom_scale_applied', windowId, () => {
    setScalePrompt(null)
    setStatus('Detector scale applied to the dataset.')
  })

  const generate = () => {
    const paths = structuresOf(phases)
    if (!paths.length) { setStatus('Give at least one phase a structure first.'); return }
    // A phase with no structure contributes no templates; say which.
    setStatus(missingStructures(phases)
      ?? 'Generating library… (this can take ~1 min for a full library)')
    sendAction('vom_generate_library', {
      cif_paths: paths, accelerating_voltage: voltage, resolution,
      in_plane_resolution: inPlaneResolution, minimum_intensity: minInt,
    }, windowId)
    setLibReady(true)
    setTab('Refine')
  }

  // Debounced live refine. Both knobs are Å⁻¹ on the slider and Å⁻¹ on the
  // wire — the schema declares those units, so any host reading it sends the
  // same number. (The sliders this replaced showed percentages and dispatched
  // fractions, which only agreed because this caret did the division itself.)
  const refine = (next: Partial<{ pairDistance: number; sigmaExcitation: number }>) => {
    sendRefine(() => ({
      pair_distance: next.pairDistance ?? pairDistance,
      sigma_excitation: next.sigmaExcitation ?? sigmaExcitation,
    }))
  }
  const compute = () => {
    setStatus('Computing orientation + strain maps…')
    sendAction('vom_run', { pair_distance: pairDistance, sigma_excitation: sigmaExcitation, smooth,
      rescue_passes: rescuePasses, smooth_orientations: smoothOrientations,
      grain_threshold_deg: grainThreshold, solve_scale: solveScale }, windowId)
    setScalePrompt(null)
  }

  // A strain the fit could not solve (one row of spots) arrives as null.
  const pct = (v?: number | null) => (v == null ? '—' : `${(v * 100).toFixed(2)}%`)
  const num = (v?: number | null, digits = 2) => (v == null ? '—' : v.toFixed(digits))

  return (
    <WizardShell testid="vector-orientation-wizard" title="Vector Orientation Mapping" posStyle={caretPos}
      onClose={onClose} closeTestid="vom-close" status={status ?? phasesStatus(phases)} statusTestid="vom-status"
      statusError={statusError}>
      <TabRow tabs={TABS} active={tab} onSelect={setTab} testid={(t) => `vom-tab-${t}`}
        locked={(t) => (t === 'Refine' || t === 'Run') && !libReady} />

      {scalePrompt && (
        <ScalePrompt offer={scalePrompt}
          onApply={() => sendAction('vom_apply_scale', {}, windowId)}
          onDismiss={() => setScalePrompt(null)} />
      )}

      {tab === 'Load' && (
        <div style={S.page}>
          <SamplePhasesField windowId={windowId} sendAction={sendAction} testidPrefix="vom" />
          <Field label="Voltage (kV)"><NumInput value={voltage} onChange={setVoltage} step="1" width={60} /></Field>
        </div>
      )}

      {tab === 'Library' && (
        <div style={S.page}>
          <Field label="Angle res (°)"><NumInput value={resolution} onChange={setResolution} step="0.1" width={60} /></Field>
          <Field label="In-plane res (°)">
            <NumInput testid="vom-in-plane-resolution" value={inPlaneResolution}
              onChange={setInPlaneResolution} step="0.5" width={60} />
          </Field>
          <Field label="Min intensity"><NumInput value={minInt} onChange={setMinInt} step="0.0001" width={74} /></Field>
          <button data-testid="vom-generate" style={S.primary} onClick={generate}>Generate Library</button>
        </div>
      )}

      {tab === 'Refine' && (
        <div style={S.page}>
          <div style={S.hint}>Move the crosshair on the navigator; the green
            matched pattern fits the red vectors.</div>
          <Field label="Pair distance (Å⁻¹)">
            <Slider testid="vom-pair-distance" value={pairDistance}
              min={0.01} max={0.15} step={0.005}
              onChange={(n) => { setPairDistance(n); refine({ pairDistance: n }) }} />
          </Field>
          <Field label="Excitation σ (Å⁻¹)">
            <Slider testid="vom-sigma-excitation" value={sigmaExcitation}
              min={0.01} max={0.12} step={0.005}
              onChange={(n) => { setSigmaExcitation(n); refine({ sigmaExcitation: n }) }} />
          </Field>
          <div style={S.hint}>Pair distance is how near a simulated reflection
            has to be to count as the same peak; too small and real peaks go
            unpaired, too large and one spot claims its neighbours. Excitation σ
            is how far off the Ewald sphere a reflection may sit and still be
            treated as excited. Defaults 0.05 and 0.04 Å⁻¹.</div>
          {fit && fit.ok ? (
            <div data-testid="vom-strain-readout" style={S.hint}>
              <div data-testid="vom-fit-quality">
                <b>{fit.phase ?? '—'}</b>{`  ·  correlation ${num(fit.correlation)}  ·  reliability ${num(fit.reliability)}`}
              </div>
              <div>{`strong spots off by ${num(fit.strong_residual, 3)} Å⁻¹  ·  ${fit.matched ?? 0} matched`}</div>
              <div>{fit.exx == null
                ? 'Strain: — (one row of spots; strain needs two directions)'
                : `εxx ${pct(fit.exx)}  εyy ${pct(fit.eyy)}  εxy ${pct(fit.exy)}`}</div>
            </div>
          ) : (
            <div data-testid="vom-strain-readout" style={S.hint}>
              No fit yet — move the crosshair to a pattern with ≥5 vectors.
            </div>
          )}
        </div>
      )}

      {tab === 'Run' && (
        <div style={S.page}>
          <div style={S.hint}>Fits every position with the settings from Refine,
            then opens the orientation map and the strain maps.</div>
          <Check testid="vom-smooth" checked={smooth} onChange={setSmooth} label="Smooth strain (TV)" />
          <Check testid="vom-solve-scale" checked={solveScale} onChange={setSolveScale}
            label="Solve detector scale" />
          <div style={S.hint}>Corrects the detector scale from every matched spot,
            all phases together, and refits. Assumes the average lattice is
            unstrained.</div>
          <Check testid="vom-smooth-orientations" checked={smoothOrientations}
            onChange={setSmoothOrientations} label="Smooth orientations" />
          {smoothOrientations && (
            <Field label="Grain threshold (°)">
              <NumInput testid="vom-grain-threshold" value={grainThreshold}
                onChange={setGrainThreshold} step="0.5" width={60} />
            </Field>
          )}
          <div style={S.hint}>Smoothing averages each position with the neighbours
            within the grain threshold of it, so tilt noise inside a grain
            settles and a boundary stays put. The raw field is kept.</div>
          <Field label="Rescue passes">
            <NumInput testid="vom-rescue-passes" value={rescuePasses} min={1} step="1" width={60}
              onChange={(n) => setRescuePasses(Math.max(1, Math.round(n)))} />
          </Field>
          <div style={S.hint}>A position whose orientation disagrees with all its
            neighbours is re-fitted from theirs; a mis-indexed patch two
            positions wide needs two passes. More passes clean grains up, at
            the cost of a refinement per pass.</div>
          <button data-testid="vom-compute" style={S.primary} onClick={compute}>Compute Maps</button>
        </div>
      )}
    </WizardShell>
  )
}


const signedPercent = (v?: number) => `${(v ?? 0) >= 0 ? '+' : '−'}${Math.abs(v ?? 0).toFixed(1)}%`

/** The detector-scale offer: how far off, whether the phases agree, and the
 *  corrected scale Apply would write. Non-modal — the maps are already
 *  corrected either way; this only decides whether the dataset keeps it. */
function ScalePrompt({ offer, onApply, onDismiss }: {
  offer: VomScale; onApply: () => void; onDismiss: () => void
}) {
  const x = offer.x_percent ?? 0
  const y = offer.y_percent ?? 0
  const units = offer.units || 'Å⁻¹'
  const phases = offer.phases ?? []
  const agreement = phases.length > 1 && offer.phases_agree != null
    ? (offer.phases_agree ? `${phases.join(' and ')} agree` : `${phases.join(' and ')} disagree`)
    : null
  const sameBothWays = Math.abs(x - y) < 0.3
  const off = sameBothWays
    ? `${signedPercent((x + y) / 2)}`
    : `x ${signedPercent(x)}, y ${signedPercent(y)}`
  const scale = (v?: number) => (v == null ? '—' : v.toPrecision(4))
  return (
    <div data-testid="vom-scale-prompt" style={{
      margin: '6px 0', padding: '6px 8px', borderRadius: 4,
      border: '1px solid var(--accent, #89b4fa)', background: 'rgba(137,180,250,0.10)',
      fontSize: 11, lineHeight: 1.4,
    }}>
      <div>
        Detector scale looks {off} off{agreement ? ` (${agreement})` : ''}.
        {' '}Apply {sameBothWays ? scale(offer.scale_x) : `${scale(offer.scale_x)} × ${scale(offer.scale_y)}`} {units}/px
        {offer.dataset ? ` to ${offer.dataset}` : ' to the dataset'}?
      </div>
      <div style={{ opacity: 0.7 }}>Assumes the average lattice is unstrained.</div>
      <div style={{ display: 'flex', gap: 6, marginTop: 4 }}>
        <button data-testid="vom-scale-apply" style={S.primary} onClick={onApply}>Apply</button>
        <button data-testid="vom-scale-dismiss" onClick={onDismiss}>Dismiss</button>
      </div>
    </div>
  )
}
