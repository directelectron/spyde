/**
 * errorCopy.test.ts — what an error's Copy button puts on the clipboard.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { composeErrorText } from './errorCopy.ts'

const BACKEND = 'SpyDE: 1.2.3\nnumpy: 2.1.0\nPython: 3.13.1 (CPython)'
const INTERFACE = 'Interface: SpyDE app 1.2.3, Electron 44.0.0'

test('a backend error: message, then its traceback and versions, once', () => {
  const details = 'Traceback (most recent call last):\n  File "x.py", line 1\nValueError: no\n' + BACKEND
  const text = composeErrorText(
    { message: 'Generate Library failed: no', details },
    { backend: BACKEND, interfaceLine: INTERFACE },
  )
  assert.ok(text.startsWith('Generate Library failed: no\n\nTraceback'))
  assert.equal(text.split('SpyDE: 1.2.3').length - 1, 1, 'versions appear once')
  assert.ok(text.trimEnd().endsWith(INTERFACE))
})

test('an interface error gets the versions the backend sent with ready', () => {
  const text = composeErrorText(
    { message: 'Could not save the PNG: disk full' },
    { backend: BACKEND, interfaceLine: INTERFACE },
  )
  assert.equal(text, `Could not save the PNG: disk full\n\n${BACKEND}\n\n${INTERFACE}\n`)
})

test('before the backend is ready there is still the interface line', () => {
  const text = composeErrorText(
    { message: 'Python environment setup failed', details: 'Error: uv exited 2' },
    { backend: null, interfaceLine: INTERFACE },
  )
  assert.equal(text, `Python environment setup failed\n\nError: uv exited 2\n\n${INTERFACE}\n`)
})
