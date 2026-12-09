/**
 * format.ts — the one place a number becomes text for a label.
 *
 * Three byte formatters grew in three panels, each spelling the units and the
 * rounding differently; a size should read the same wherever it is shown.
 */

/** "1.5 MB" — SI units, one decimal below ten, none above. *empty* is what
 *  an absent or nonsensical size renders as (a blank, or a dash). */
export function formatBytes(value: number | null | undefined, empty = ''): string {
  if (value == null || !Number.isFinite(value) || value <= 0) return empty
  const units = ['B', 'kB', 'MB', 'GB', 'TB']
  let scaled = value
  let unit = 0
  while (scaled >= 1000 && unit < units.length - 1) { scaled /= 1000; unit += 1 }
  return `${scaled < 10 && unit > 0 ? scaled.toFixed(1) : Math.round(scaled)} ${units[unit]}`
}

/** Meter prefixes, largest first: a length reads "0 – 310 nm", not "0.0000 m". */
const METER_PREFIXES: Array<[number, string]> = [
  [1, 'm'], [1e-3, 'mm'], [1e-6, 'µm'], [1e-9, 'nm'], [1e-12, 'pm'],
]

/** "45.0 – 99.9 eV": a calibrated range, rounded to the step between values.
 *  Lengths in meters take the prefix that keeps the numbers readable; any
 *  other unit is shown as given. */
export function formatAxisRange(first: number, last: number, step: number, units: string): string {
  let factor = 1
  let unit = units
  if (units === 'm') {
    const size = Math.max(Math.abs(first), Math.abs(last), Math.abs(step))
    const found = METER_PREFIXES.find(([p]) => size >= p) ?? METER_PREFIXES[METER_PREFIXES.length - 1]
    ;[factor, unit] = found
  }
  const scaledStep = Math.abs(step / factor) || 1
  const digits = Math.max(0, Math.min(6, -Math.floor(Math.log10(scaledStep)) + 1))
  const text = (n: number) => (n / factor).toFixed(digits)
  return `${text(first)} – ${text(last)}${unit ? ` ${unit}` : ''}`
}
