/**
 * EbsdStrainWizard.tsx — the EBSD Strain caret (HR-EBSD against a reference area).
 *
 * Opening it (`ebsd_strain_open`) puts a purple rectangle on the navigator: the
 * reference area, whose summed pattern every point is fitted against. Its
 * linked "EBSD Strain Reference" window shows the area's mean pattern, and a
 * purple cross on it and on the live pattern marks the pattern center each is
 * fitted at; with "Pattern center follows the beam" on, the live cross moves as
 * the navigator does.
 *
 *   Reference area — the rectangle's side in scan points (5 x 5 by default:
 *                    de-ebsd found ~25 points' electrons keep outliers away).
 *   Fixed pattern  — divide out the camera's fixed pixel pattern, estimated
 *                    from frames across the scan.
 *   Center drift   — each point at its own pattern center; needs the screen's
 *                    pixel pitch and a calibrated scan step.
 *   Fit size       — the patterns are binned to at most this many rows.
 *   Grain tol.     — with an EBSD orientation map, only points this close to
 *                    the reference's orientation are fitted.
 *   Run            — fit the scan (`ebsd_strain_run`) into a new EBSD Strain
 *                    tree, like Find Vectors' Compute: its εxx map fills in
 *                    as the fit goes and the other components arrive at the
 *                    end. There is no live preview and nothing to commit.
 */
import React from 'react'
import { WizardShell, NumInput, Slider, Select, Toggle, Info, S } from './WizardShell'
import { useWizardLifecycle, useDebouncedAction, useWizardEvent } from './wizardHooks'
import type { ErrorInfo } from '../kernel/errorCopy'

interface Props {
  caretPos: React.CSSProperties
  windowId: number
  sendAction: (action: string, payload?: Record<string, unknown>, windowId?: number) => void
  onClose: () => void
}

/** The backend's DEFAULTS (spyde/actions/ebsd_strain_action.py). */
const DEFAULTS = {
  reference_size: 5,
  fixed_pattern: true,
  center_drift: true,
  screen_pixel_um: 0,
  fit_side: 1024,
  grain_deg: 1.5,
}
const FIT_SIDES = [
  { value: '256', label: '256 px' },
  { value: '512', label: '512 px' },
  { value: '1024', label: '1024 px' },
] as const

/** One line of the caret: a label and its controls side by side. */
const ROW: React.CSSProperties = { display: 'flex', alignItems: 'center', gap: 4 }

export function EbsdStrainWizard({ caretPos, windowId, sendAction, onClose }: Props) {
  const [referenceSize, setReferenceSize] = React.useState(DEFAULTS.reference_size)
  const [fixedPattern, setFixedPattern] = React.useState(DEFAULTS.fixed_pattern)
  const [centerDrift, setCenterDrift] = React.useState(DEFAULTS.center_drift)
  const [screenPixel, setScreenPixel] = React.useState(DEFAULTS.screen_pixel_um)
  const [fitSide, setFitSide] = React.useState(DEFAULTS.fit_side)
  const [grainDeg, setGrainDeg] = React.useState(DEFAULTS.grain_deg)
  // The geometry the scan records, filled in by the backend on open and after
  // every write, from here or from Plot Control's pattern-center row.
  const [geometry, setGeometry] = React.useState<Record<string, number>>({})
  // The fields edited here and not yet recorded. Only these are sent, so a
  // value changed elsewhere since the caret opened is never put back.
  const edited = React.useRef<Record<string, number>>({})
  const [status, setStatus] = React.useState('Drag the purple rectangle onto a strain-free area, then Run.')
  // A failed fit, kept for the footer's Copy while the status still says so.
  const [statusError, setStatusError] = React.useState<ErrorInfo | null>(null)

  // Live values for the debounced tune, which may fire after a re-render.
  const values = React.useRef({ referenceSize, fixedPattern, centerDrift, screenPixel, fitSide, grainDeg })
  values.current = { referenceSize, fixedPattern, centerDrift, screenPixel, fitSide, grainDeg }
  const params = () => {
    const v = values.current
    return {
      reference_size: v.referenceSize, fixed_pattern: v.fixedPattern,
      center_drift: v.centerDrift, screen_pixel_um: v.screenPixel,
      fit_side: v.fitSide, grain_deg: v.grainDeg, ...edited.current,
    }
  }

  useWizardLifecycle({
    windowId, sendAction,
    openAction: 'ebsd_strain_open', openPayload: params, closeAction: 'ebsd_strain_close',
  })
  const sendTune = useDebouncedAction(sendAction, 'ebsd_strain_tune', windowId)
  /** Set a value AND push it: every control on this caret is live. */
  const live = <T,>(set: (v: T) => void) => (v: T) => { set(v); setTimeout(() => sendTune(params), 0) }

  useWizardEvent('spyde:ebsd_strain_setup', windowId, (d) => {
    const recorded: Record<string, number> = {
      pc_x: Number(d.pc_x), pc_y: Number(d.pc_y), pc_z: Number(d.pc_z),
      sample_tilt: Number(d.sample_tilt),
    }
    // An edit is done once it is recorded, or refused; one still on its way
    // keeps showing what was typed.
    const refused = new Set((d.refused as string[] | undefined) ?? [])
    for (const [key, value] of Object.entries(edited.current)) {
      if (refused.has(key) || Math.abs(recorded[key] - value) < 1e-9) delete edited.current[key]
    }
    setGeometry({ ...recorded, ...edited.current })
  })
  const setField = (key: string) => live((v: number) => {
    edited.current[key] = v
    setGeometry((g) => ({ ...g, [key]: v }))
  })

  useWizardEvent('spyde:ebsd_strain_done', windowId, (d) => {
    setStatus(`${Number(d.fitted)} points fitted — the maps are in the new EBSD Strain tree.`)
  })
  useWizardEvent('spyde:ebsd_strain_stopped', windowId, (d) => {
    const failure = d.error ? `The fit failed: ${String(d.error)}` : null
    setStatus(failure ?? 'The fit stopped.')
    setStatusError(failure ? { message: failure, details: d.details == null ? null : String(d.details) } : null)
  })

  const run = () => {
    sendAction('ebsd_strain_run', params(), windowId)
    setStatus('Fitting the scan…')
  }

  return (
    <WizardShell testid="ebsd-strain-wizard" title="EBSD Strain" posStyle={caretPos} width={260}
      onClose={onClose} closeTestid="ebsd-strain-close" status={status}
      statusTestid="ebsd-strain-status" statusError={statusError}>
      <div style={S.page}>
        <div style={ROW}>
          <span style={S.lbl}>Reference</span>
          <div style={{ flex: 1 }}>
            <Slider testid="ebsd-strain-reference-size" value={referenceSize} min={1} max={16} step={1}
              onChange={live(setReferenceSize)} fmt={(v: number) => `${v} × ${v}`} />
          </div>
        </div>
        <div style={ROW}>
          <span style={S.lbl}>PC</span>
          {(['pc_x', 'pc_y', 'pc_z'] as const).map((key) => (
            <NumInput key={key} testid={`ebsd-strain-${key.replace('_', '-')}`} width={64}
              value={geometry[key] ?? null} step="0.001" onChange={setField(key)} />
          ))}
        </div>
        <div style={ROW}>
          <span style={S.lbl}>Tilt</span>
          <NumInput testid="ebsd-strain-sample-tilt" width={44} value={geometry.sample_tilt ?? null}
            step="0.5" onChange={setField('sample_tilt')} suffix="°" />
          <span style={{ ...S.lbl, marginLeft: 'auto' }}>Fit</span>
          <Select testid="ebsd-strain-fit-side" value={String(fitSide) as '256' | '512' | '1024'}
            options={FIT_SIDES} onChange={live((v: string) => setFitSide(Number(v)))} />
        </div>
        <div style={ROW}>
          <Toggle testid="ebsd-strain-fixed-pattern" checked={fixedPattern}
            onChange={live(setFixedPattern)} label="Fixed pattern"
            title="Divide out the camera's fixed pixel pattern, estimated from frames across the scan." />
          <span style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: 4 }}>
            <Toggle testid="ebsd-strain-center-drift" checked={centerDrift}
              onChange={live(setCenterDrift)} label="PC follows beam" />
            <Info testid="ebsd-strain-center-info"
              text="The purple cross is the pattern center each pattern is fitted at. With this on it moves with the beam as the geometry predicts, the way Autopilot moves it. That needs the screen's pixel pitch and a calibrated scan step." />
          </span>
        </div>
        <div style={ROW}>
          <span style={S.lbl}>Screen px</span>
          <NumInput testid="ebsd-strain-screen-pixel" width={44} value={screenPixel} step="0.5" min={0}
            onChange={live(setScreenPixel)} suffix="µm" />
          <span style={{ ...S.lbl, marginLeft: 'auto' }}>Grain ±</span>
          <NumInput testid="ebsd-strain-grain" width={48} value={grainDeg} step="0.1" min={0.1} max={5}
            onChange={live(setGrainDeg)} suffix="°" />
        </div>
        <button data-testid="ebsd-strain-run" style={S.primary} onClick={run}>Run</button>
      </div>
    </WizardShell>
  )
}
