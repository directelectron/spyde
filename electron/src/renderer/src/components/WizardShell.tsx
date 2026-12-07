/**
 * WizardShell.tsx — shared chrome + field primitives for the staged action
 * carets (Orientation / Vector-Orientation / Find-Vectors / Center-Zero-Beam).
 *
 * Every wizard is the same box: a header (title + ✕), an optional tab row, the
 * step content, and a status footer — only the steps differ. This module owns
 * that chrome and the common form controls so each wizard is just its content.
 * It also owns the centred modal (`ModalDialog`) the app's dialogs share.
 */
import React from 'react'
import { Dropdown } from './Dropdown'
import { CopyableError } from './CopyableError'
import type { ErrorInfo } from '../kernel/errorCopy'

interface ShellProps {
  testid: string
  title: string
  /** Placement style computed by FloatingToolbar (below the window, or floated
   *  to the window's right/left when below would run off the MDI area). */
  posStyle: React.CSSProperties
  onClose: () => void
  closeTestid: string
  status: string
  statusTestid: string
  /** When the status IS this error, the footer shows it copyable. */
  statusError?: ErrorInfo | null
  children: React.ReactNode
  width?: number          // override the default box width (e.g. 2-column wizards)
}

/** Whether the caret currently open belongs to a `beta:` action.
 *
 *  FloatingToolbar provides this for whichever action it opened, so a wizard
 *  never declares its own beta status — that would be a second copy of a fact
 *  the toolbar schema already states, free to drift from it. Every caret built
 *  on WizardShell therefore gets the ribbon with no change of its own.
 */
export const BetaContext = React.createContext(false)

export function WizardShell({
  testid, title, posStyle, onClose, closeTestid, status, statusTestid, statusError, children,
  width,
}: ShellProps) {
  const beta = React.useContext(BetaContext)
  return (
    <div data-testid={testid}
      style={{ ...posStyle, ...S.box, ...(width ? { width } : {}) }}>
      <div style={S.head}>
        <span style={S.title}>{title}</span>
        <button data-testid={closeTestid} style={S.close} onClick={onClose}>✕</button>
      </div>
      {beta && (
        <div data-testid={`${testid}-beta`} style={S.betaRibbon}>
          BETA · still under development, may change
        </div>
      )}
      {children}
      {status && (
        <div data-testid={statusTestid} style={S.status}>
          {statusError && statusError.message === status
            ? <CopyableError testid={`${statusTestid}-error`} message={statusError.message}
                details={statusError.details} messageStyle={{ color: '#f38ba8' }} />
            : status}
        </div>
      )}
    </div>
  )
}

/**
 * A centred dialog over a dimmed backdrop: a title (with a ✕ when
 * `closeTestid` is given), a body that scrolls once it outgrows `maxHeight`,
 * and a right-aligned footer that stays in view. Footer buttons use
 * `S.dialogCancel` / `S.dialogConfirm`.
 *
 * A backdrop click closes only with `dismissOnBackdrop`: a dialog holding
 * something the user typed or picked must not vanish on a stray click.
 */
export function ModalDialog({
  testid, title, onClose, closeTestid, dismissOnBackdrop = false,
  width, maxHeight = '80vh', footer, children,
}: {
  testid: string
  title: React.ReactNode
  onClose: () => void
  closeTestid?: string
  dismissOnBackdrop?: boolean
  width: number
  maxHeight?: string
  footer: React.ReactNode
  children: React.ReactNode
}) {
  return (
    <div data-testid={testid} style={S.modalBackdrop}
      onClick={dismissOnBackdrop ? onClose : undefined}>
      <div style={{ ...S.modal, width, maxHeight }} onClick={(e) => e.stopPropagation()}>
        <div style={S.modalHead}>
          <h3 style={S.modalTitle}>{title}</h3>
          {closeTestid && (
            <button data-testid={closeTestid} style={S.modalClose} title="Close"
              aria-label="Close" onClick={onClose}>✕</button>
          )}
        </div>
        <div style={S.modalBody}>{children}</div>
        <div style={S.modalFooter}>{footer}</div>
      </div>
    </div>
  )
}

export function TabRow<T extends string>({ tabs, active, onSelect, locked, testid }: {
  tabs: readonly T[]
  active: T
  onSelect: (t: T) => void
  locked?: (t: T) => boolean
  testid: (t: T) => string
}) {
  return (
    <div style={S.tabRow}>
      {tabs.map(t => {
        const isLocked = locked?.(t) ?? false
        return (
          <button key={t} data-testid={testid(t)} disabled={isLocked}
            style={t === active ? S.tabActive : (isLocked ? S.tabLocked : S.tab)}
            onClick={() => !isLocked && onSelect(t)}>{t}</button>
        )
      })}
    </div>
  )
}

/** A label + control field row.
 *
 *  `label` takes a node, not just a string, so a caret can hang an affordance
 *  off it — an ⓘ disclosure, a unit badge — without a second row. The row wraps
 *  so an expanded disclosure flows underneath instead of squeezing the control.
 */
export function Field({ label, children }: {
  label: React.ReactNode; children: React.ReactNode
}) {
  return (
    <div style={S.fieldRow}>
      <span style={{ ...S.lbl, display: 'flex', alignItems: 'center', gap: 4 }}>
        {label}
      </span>
      {children}
    </div>
  )
}

export function NumInput({
  value, onChange, onClear, step = 'any', width = 64, testid,
  min, max, placeholder, accept, label, suffix, style,
}: {
  /** null is "no number yet" — the box shows `placeholder` instead. */
  value: number | null
  onChange: (n: number) => void
  /** Told that the box was EMPTIED, for a value that has a meaningful "none"
   *  (a cleared scan grid). Without it an empty box simply waits. */
  onClear?: () => void
  step?: string
  /** Pixels, or any CSS width — '100%' for a box that fills its cell. */
  width?: number | string
  testid?: string
  min?: number
  max?: number
  placeholder?: string
  /** A further condition a typed number must meet before it is sent upward
   *  (e.g. a positive integer). Finiteness is always required. */
  accept?: (n: number) => boolean
  /** Text either side of the box: a name for the number, and its unit. */
  label?: React.ReactNode
  suffix?: React.ReactNode
  style?: React.CSSProperties
}) {
  // A bare `Number(e.target.value)` propagates NaN upward for a mid-edit or
  // malformed string (empty, "-", "1.", "e", …), which then flows into every
  // consumer's state (and often straight into a backend payload) as NaN. Keep
  // typing responsive by tracking the raw text locally, but only ever call
  // `onChange` with a finite number — an invalid/incomplete value is ignored
  // (the last valid `value` from the parent stays authoritative) rather than
  // clobbering state with NaN. Valid input's behavior is unchanged.
  const [draft, setDraft] = React.useState<string | null>(null)
  const box = (
    <input
      data-testid={testid} type="number" step={step} min={min} max={max}
      placeholder={placeholder}
      value={draft ?? (value == null ? '' : String(value))}
      style={{ ...S.num, width, ...style }}
      onChange={(e) => {
        const text = e.target.value
        setDraft(text)
        if (text === '') { onClear?.(); return }
        const n = Number(text)
        if (Number.isFinite(n) && (accept ? accept(n) : true)) onChange(n)
      }}
      onBlur={() => setDraft(null)}
    />
  )
  if (label == null && suffix == null) return box
  return (
    <label style={S.numField}>
      {label != null && <span style={S.numLabel}>{label}</span>}
      {box}
      {suffix != null && <span style={S.numLabel}>{suffix}</span>}
    </label>
  )
}

export function Slider({ value, min, max, step, onChange, fmt, testid }: {
  value: number; min: number; max: number; step: number
  onChange: (n: number) => void; fmt?: (n: number) => string; testid: string
}) {
  return (
    <div style={S.sliderRow}>
      <input data-testid={testid} type="range" min={min} max={max} step={step} value={value}
        style={{ flex: 1, minWidth: 40 }} onChange={(e) => onChange(Number(e.target.value))} />
      <span style={S.sliderVal}>{fmt ? fmt(value) : value}</span>
    </div>
  )
}

/** Themed dropdown (menubar look) — NOT a native <select>; see Dropdown.tsx
 *  for the Playwright interaction pattern (`selectOption` does not apply). */
export function Select<T extends string>({ value, options, onChange, testid }: {
  value: T
  options: readonly { value: T; label: string }[]
  onChange: (v: T) => void
  testid: string
}) {
  return <Dropdown value={value} options={options} onChange={onChange} testid={testid} />
}

export function Check({ checked, onChange, label, testid }: {
  checked: boolean; onChange: (b: boolean) => void; label: string; testid: string
}) {
  return (
    <label style={S.check}>
      <input data-testid={testid} type="checkbox" checked={checked}
        onChange={(e) => onChange(e.target.checked)} />
      {label}
    </label>
  )
}

/** An on/off switch small enough to sit beside another control on its row,
 *  where a checkbox with its label would cost a line of its own. It is a
 *  `role="switch"`, so it reads as checked/unchecked like a checkbox does. */
export function Toggle({ checked, onChange, label, testid, title }: {
  checked: boolean; onChange: (b: boolean) => void; label: string; testid: string; title?: string
}) {
  return (
    <button type="button" role="switch" aria-checked={checked} data-testid={testid} title={title}
      style={S.toggle} onClick={() => onChange(!checked)}>
      <span style={{ ...S.toggleTrack, ...(checked ? S.toggleTrackOn : null) }}>
        <span style={{ ...S.toggleKnob, ...(checked ? S.toggleKnobOn : null) }} />
      </span>
      {label}
    </button>
  )
}

/** A collapsed section under a `›` that turns down when it opens. The caller
 *  owns `open`, so a wizard can remember it with the rest of its settings.
 *  The button is `${testid}-toggle`; the opened content is `testid`. */
export function Disclosure({ label, open, onToggle, testid, children }: {
  label: string; open: boolean; onToggle: () => void; testid: string; children: React.ReactNode
}) {
  return (
    <div style={S.disclosure}>
      <button type="button" data-testid={`${testid}-toggle`} aria-expanded={open}
        style={S.disclosureButton} onClick={onToggle}>
        <span style={{ ...S.chevron, ...(open ? S.chevronOpen : null) }}>›</span>
        {label}
      </button>
      {open && <div data-testid={testid} style={S.page}>{children}</div>}
    </div>
  )
}

const POP_BG = '#1e1e2e'
export const S: Record<string, React.CSSProperties> = {
  box: {
    background: POP_BG, border: '1px solid #313244', borderRadius: 8, padding: 8,
    width: 240, zIndex: 14, color: '#cdd6f4', boxShadow: '0 8px 24px rgba(0,0,0,0.55)',
    display: 'flex', flexDirection: 'column', gap: 6,
  },
  head: { display: 'flex', justifyContent: 'space-between', alignItems: 'center' },
  betaRibbon: {
    background: '#fab387', color: '#11111b', textAlign: 'center' as const,
    fontSize: 9, fontWeight: 700, letterSpacing: 0.3,
    padding: '2px 6px', borderRadius: 4,
  },
  title: { fontSize: 11, fontWeight: 600, color: '#cdd6f4' },
  close: { background: 'none', border: 'none', color: '#6c7086', cursor: 'pointer', fontSize: 12 },
  tabRow: { display: 'flex', gap: 2, borderBottom: '1px solid #313244', paddingBottom: 4 },
  tab: { background: 'none', border: 'none', color: '#a6adc8', cursor: 'pointer', fontSize: 11, padding: '2px 7px', borderRadius: 4 },
  tabActive: { background: '#313244', border: 'none', color: '#cdd6f4', cursor: 'pointer', fontSize: 11, padding: '2px 7px', borderRadius: 4, fontWeight: 600 },
  tabLocked: { background: 'none', border: 'none', color: '#494d64', cursor: 'not-allowed', fontSize: 11, padding: '2px 7px', borderRadius: 4 },
  page: { display: 'flex', flexDirection: 'column', gap: 6, paddingTop: 2 },
  groupLabel: { fontSize: 10.5, color: '#6c7086', marginTop: 4, borderTop: '1px solid #313244', paddingTop: 5 },
  // `flexWrap` so an expanded ⓘ disclosure (width:100%) drops to its own line
  // rather than crushing the control beside it.
  fieldRow: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, flexWrap: 'wrap' },
  lbl: { fontSize: 10, color: '#a6adc8', whiteSpace: 'nowrap' },
  num: { background: '#11111b', color: '#cdd6f4', border: '1px solid #313244', borderRadius: 4, padding: '3px 5px', fontSize: 11 },
  numField: { display: 'flex', alignItems: 'center', gap: 3 },
  numLabel: { fontSize: 10, color: '#6c7086' },
  sel: { background: '#11111b', color: '#cdd6f4', border: '1px solid #313244', borderRadius: 4, padding: '3px 5px', fontSize: 11 },
  sliderRow: { display: 'flex', alignItems: 'center', gap: 4 },
  sliderVal: { fontSize: 10, color: '#cdd6f4', minWidth: 28, textAlign: 'right' },
  check: { fontSize: 11, color: '#cdd6f4', display: 'flex', alignItems: 'center', gap: 6 },
  toggle: {
    display: 'flex', alignItems: 'center', gap: 5, flex: '0 0 auto', background: 'none', border: 'none',
    padding: 0, color: '#a6adc8', fontSize: 10, cursor: 'pointer', whiteSpace: 'nowrap',
  },
  toggleTrack: {
    position: 'relative', width: 22, height: 12, borderRadius: 6, background: '#313244',
    border: '1px solid #45475a', boxSizing: 'border-box', flex: '0 0 auto', transition: 'background 0.12s',
  },
  toggleTrackOn: { background: '#89b4fa', border: '1px solid #89b4fa' },
  toggleKnob: {
    position: 'absolute', top: 1, left: 1, width: 8, height: 8, borderRadius: 4,
    background: '#a6adc8', transition: 'left 0.12s',
  },
  toggleKnobOn: { left: 11, background: '#11111b' },
  disclosure: {
    borderTop: '1px solid #313244', paddingTop: 4, display: 'flex', flexDirection: 'column', gap: 6,
  },
  disclosureButton: {
    display: 'flex', alignItems: 'center', gap: 4, background: 'none', border: 'none', color: '#a6adc8',
    cursor: 'pointer', fontSize: 10, padding: 0, textAlign: 'left', alignSelf: 'flex-start',
  },
  chevron: {
    display: 'inline-block', width: 8, textAlign: 'center', fontSize: 12, lineHeight: 1,
    transition: 'transform 0.12s',
  },
  chevronOpen: { transform: 'rotate(90deg)' },
  hint: { fontSize: 10, color: '#6c7086', fontStyle: 'italic' },
  fileBtn: { background: '#313244', color: '#cdd6f4', border: '1px solid #45475a', borderRadius: 4, padding: '4px 8px', fontSize: 11, cursor: 'pointer', maxWidth: '100%', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', alignSelf: 'flex-start' },
  primary: { background: '#89b4fa', color: '#11111b', border: 'none', borderRadius: 5, padding: '6px 10px', fontSize: 12, fontWeight: 600, cursor: 'pointer', alignSelf: 'flex-start' },
  primaryBusy: { background: '#45475a', color: '#a6adc8', cursor: 'progress' },
  status: { fontSize: 10, color: '#a6adc8', borderTop: '1px solid #313244', paddingTop: 4 },
  cifList: { display: 'flex', flexDirection: 'column', gap: 2 },
  cifRow: { display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6, background: '#11111b', borderRadius: 4, padding: '2px 6px' },
  cifName: { fontSize: 10, color: '#cdd6f4', overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' },
  modalBackdrop: {
    position: 'fixed', inset: 0, zIndex: 9500, padding: 24,
    background: 'rgba(17,17,27,0.6)',
    display: 'flex', alignItems: 'center', justifyContent: 'center',
  },
  modal: {
    maxWidth: '100%', display: 'flex', flexDirection: 'column',
    background: POP_BG, border: '1px solid #313244', borderRadius: 10,
    padding: 18, color: '#cdd6f4', boxShadow: '0 16px 40px rgba(0,0,0,0.55)',
    fontSize: 13,
  },
  modalHead: {
    display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start',
    gap: 12, marginBottom: 4, flexShrink: 0,
  },
  modalTitle: { margin: 0, fontSize: 16, fontWeight: 600 },
  modalClose: { background: 'none', border: 'none', color: '#6c7086', cursor: 'pointer', fontSize: 14, padding: 2 },
  modalBody: { flex: '1 1 auto', minHeight: 0, overflowY: 'auto', display: 'flex', flexDirection: 'column' },
  modalFooter: { display: 'flex', justifyContent: 'flex-end', gap: 8, flexShrink: 0 },
  dialogCancel: {
    background: 'transparent', border: '1px solid #313244', color: '#cdd6f4',
    borderRadius: 6, padding: '6px 14px', cursor: 'pointer', fontSize: 12,
  },
  dialogConfirm: {
    background: '#89b4fa', border: 'none', color: '#11111b', fontWeight: 600,
    borderRadius: 6, padding: '6px 18px', cursor: 'pointer', fontSize: 12,
  },
}

/** The primary action with a busy state: disabled and saying so while the
 *  backend works, so a second click cannot queue a second run. */
export function PrimaryButton({ busy, label, onClick, testid }: {
  busy: boolean; label: string; onClick: () => void; testid: string
}) {
  return (
    <button data-testid={testid} disabled={busy} onClick={onClick}
      style={{ ...S.primary, ...(busy ? S.primaryBusy : null) }}>
      {busy ? 'Running…' : label}
    </button>
  )
}

/**
 * ⓘ that opens a short paragraph of help under a control's label. A popover
 * rather than inline text because labels are `white-space: nowrap` so a
 * control label never breaks mid-word; inline help inherited that and ran off
 * the edge of the caret. Escape or a click on the text closes it.
 */
export function Info({ text, testid, width = 216 }: {
  text: string; testid: string; width?: number
}) {
  const [open, setOpen] = React.useState(false)
  React.useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])
  return (
    <span style={{ position: 'relative', display: 'inline-flex' }}>
      <button data-testid={testid} aria-expanded={open} title="More information"
        style={infoBtn} onClick={() => setOpen(v => !v)}>ⓘ</button>
      {open && (
        <div data-testid={`${testid}-text`} style={{ ...infoText, width }}
          onClick={() => setOpen(false)}>{text}</div>
      )}
    </span>
  )
}

const infoBtn: React.CSSProperties = {
  background: 'none', border: 'none', color: '#6c7086', cursor: 'pointer',
  fontSize: 11, padding: 0, lineHeight: 1, flex: '0 0 auto',
}
const infoText: React.CSSProperties = {
  position: 'absolute', top: 'calc(100% + 4px)', left: -8, zIndex: 20,
  fontSize: 10.5, color: '#cdd6f4', background: '#1e1e2e',
  border: '1px solid #45475a', borderRadius: 5, padding: '6px 8px',
  lineHeight: 1.45, boxShadow: '0 8px 20px rgba(0,0,0,0.55)',
  // `S.lbl` is nowrap so control labels never break mid-word; this is a
  // paragraph and must opt back out of that.
  whiteSpace: 'normal', cursor: 'pointer',
}
