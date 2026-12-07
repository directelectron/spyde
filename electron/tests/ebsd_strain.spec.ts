/**
 * ebsd_strain.spec.ts — EBSD Strain, end to end, driven through the caret on
 * the bundled synthetic EBSD scan.
 *
 * What only pixels show: the purple reference rectangle on the navigator, its
 * linked reference window, the purple pattern-center crosses on both patterns,
 * and the εxx map filling in. Each stage screenshots to ebsd_strain_shots/.
 * The fit needs a CUDA GPU with CuPy; without one the backend refuses it and
 * the spec skips.
 */
import { test, expect } from '@playwright/test'
const {
  launchApp, backendAction, waitForSubwindowCount, sigWindow,
} = require('./_harness.cjs')

const SHOTS = 'ebsd_strain_shots'
let ctx: Awaited<ReturnType<typeof launchApp>>

test.beforeAll(async () => {
  // UV_NO_SYNC: run against the venv as it is, so a locally installed de-ebsd
  // ahead of its release is what the backend imports.
  ctx = await launchApp({ dask: true, env: { SPYDE_LOG_LEVEL: 'INFO', UV_NO_SYNC: '1' } })
  await backendAction(ctx.page, 'load_test_data_ebsd', { nav: [16, 16], detector: [60, 60] })
  await waitForSubwindowCount(ctx.page, 2, 120_000)
})

test.afterAll(async () => {
  await ctx?.app?.close()
})

test.setTimeout(300_000)

test('reference area, pattern-center crosses, and Run making the strain tree', async () => {
  const { page } = ctx
  await page.screenshot({ path: `${SHOTS}/01-loaded.png` })

  const sig = sigWindow(page)
  await sig.getByTestId('subwindow-title').click()
  await sig.getByTestId('subwindow-titlebar').hover()
  const button = sig.getByTestId('action-btn-EBSD Strain')
  await expect(button, 'the EBSD Strain button never appeared on the pattern window')
    .toBeVisible({ timeout: 30_000 })
  await button.click()
  await expect(page.getByTestId('ebsd-strain-wizard')).toBeVisible({ timeout: 10_000 })

  // The caret opens before the backend answers, so it is no sign of a GPU: the
  // backend's refusal in the status bar is. Otherwise the reference rectangle
  // opens a third window, the area's mean pattern.
  const refusal = page.getByTestId('status-text').filter({ hasText: 'needs a CUDA GPU' })
  const outcome = await Promise.race([
    waitForSubwindowCount(page, 3, 30_000).then(() => 'reference', () => 'timeout'),
    refusal.waitFor({ timeout: 30_000 }).then(() => 'refused', () => 'timeout'),
  ])
  test.skip(outcome === 'refused', 'the backend refused EBSD Strain: no CUDA GPU with CuPy here')
  expect(outcome, 'the reference window never opened').toBe('reference')
  await page.waitForTimeout(1500)
  await page.screenshot({ path: `${SHOTS}/02-caret-open-reference-and-crosses.png` })

  // Plot Control's pattern-center row and the caret show one value: an edit
  // in either reaches the other.
  await page.getByTestId('pc-z').click()
  await page.getByTestId('pc-z-input').fill('0.65')
  await page.getByTestId('pc-z-input').press('Enter')
  await expect(page.getByTestId('ebsd-strain-pc-z')).toHaveValue('0.65', { timeout: 10_000 })
  const caretX = page.getByTestId('ebsd-strain-pc-x')
  await caretX.fill('0.45')
  await caretX.blur()
  await expect(page.getByTestId('pc-x')).toHaveText('0.450', { timeout: 10_000 })
  await expect(page.getByTestId('pc-z')).toHaveText('0.650')
  await page.screenshot({ path: `${SHOTS}/02b-pattern-center-shared.png` })

  const size = page.getByTestId('ebsd-strain-reference-size')
  await size.fill('3')
  await size.dispatchEvent('change')
  await page.waitForTimeout(800)
  await page.screenshot({ path: `${SHOTS}/03-reference-3x3.png` })
  // A caret change that did not touch the pattern center leaves it as set.
  await expect(page.getByTestId('pc-z')).toHaveText('0.650')
  await expect(page.getByTestId('pc-x')).toHaveText('0.450')

  // Run is the result, as Compute is in Find Vectors: one new window, the
  // EBSD Strain tree, with every component as a chip once the fit is done.
  await page.getByTestId('ebsd-strain-run').click()
  await waitForSubwindowCount(page, 4, 30_000)
  await expect(page.getByTestId('ebsd-strain-status'))
    .toContainText(/points fitted/i, { timeout: 240_000 })
  await expect(page.getByTestId('ebsd_strain-commit')).toHaveCount(0)
  await page.waitForTimeout(1500)
  await page.screenshot({ path: `${SHOTS}/04-run-made-the-tree.png` })
  ctx.assertNoJsErrors()
})
