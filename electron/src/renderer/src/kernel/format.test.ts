/**
 * format.test.ts — a calibrated range reads in a size a person can use.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { formatAxisRange } from './format.ts'

test('a nanometer scan reads in nm, not "0.0000 m"', () => {
  assert.equal(formatAxisRange(0, 63 * 4.9e-9, 4.9e-9, 'm'), '0.0 – 308.7 nm')
})

test('micrometers and meters take their own prefix', () => {
  assert.equal(formatAxisRange(0, 1.2e-5, 2e-7, 'm'), '0.00 – 12.00 µm')
  assert.equal(formatAxisRange(0, 3, 0.5, 'm'), '0.00 – 3.00 m')
})

test('other units are shown as given, rounded to the step', () => {
  assert.equal(formatAxisRange(44.998, 99.936, 0.0624, 'eV'), '44.998 – 99.936 eV')
  assert.equal(formatAxisRange(0, 63, 1, ''), '0.0 – 63.0')
})
