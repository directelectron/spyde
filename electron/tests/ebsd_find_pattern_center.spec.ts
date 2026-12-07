/**
 * ebsd_find_pattern_center.spec.ts — finding the pattern center from the EBSD
 * Indexing caret's PC tab.
 *
 * The scan is silver, projected from its dynamical master pattern at the
 * center (0.47, 0.33, 0.62) and recording (0.49, 0.36, 0.60), with the silver
 * phase's structure on the sample:
 *
 *  1  the PC tab shows the recorded center, "file", as Plot Control's row does;
 *  2  after a dictionary is built, Find fits the center from the patterns: the
 *     caret and Plot Control both show it, "found", and the caret says the
 *     dictionary needs building again;
 *  3  revert puts the recorded center back in both.
 *
 * Screenshots go to SPYDE_SHOTS (default ebsd_find_pc_shots/).
 */
import { test, expect, Page } from '@playwright/test'
import { join } from 'path'
// eslint-disable-next-line @typescript-eslint/no-var-requires
const { launchApp, backendAction, waitForSubwindowCount, sigWindow, raiseWindow } = require('./_harness.cjs')

const SHOTS = process.env.SPYDE_SHOTS ?? join(__dirname, '..', 'ebsd_find_pc_shots')
const TRUE_CENTER = { x: 0.47, y: 0.33, z: 0.62 }
const TOLERANCE = 0.005

let ctx: Awaited<ReturnType<typeof launchApp>>
let page: Page

test.setTimeout(300_000)

test.beforeAll(async () => {
  ctx = await launchApp({ dask: false })
  page = ctx.page
  await backendAction(page, 'load_test_data_ebsd', { dynamical: true, nav: [8, 8] })
  await waitForSubwindowCount(page, 2, 120_000)
  const pattern = sigWindow(page)
  await pattern.getByTestId('subwindow-title').click()
  await raiseWindow(pattern)
})

test.afterAll(async () => { await ctx?.app?.close() })

const shot = (name: string) => page.screenshot({ path: join(SHOTS, name) })

async function value(testid: string): Promise<number> {
  return Number(await page.getByTestId(testid).first().textContent())
}

async function openCaret() {
  const sig = sigWindow(page)
  await sig.getByTestId('subwindow-title').click()
  await sig.getByTestId('subwindow-titlebar').hover()
  await sig.getByTestId('action-btn-EBSD Indexing').click()
  await expect(page.getByTestId('ebsd-wizard')).toBeVisible({ timeout: 10_000 })
}

test('1: the PC tab shows the recorded center, as Plot Control does', async () => {
  await expect(page.getByTestId('pc-row')).toBeVisible({ timeout: 15_000 })
  await expect(page.getByTestId('pc-x')).toHaveText('0.490')
  await expect(page.getByTestId('pc-source')).toHaveAttribute('data-source', 'file')

  await openCaret()
  await page.getByTestId('ebsd-tab-PC').click()
  await expect(page.getByTestId('ebsd-pc-x')).toHaveText('0.490')
  await expect(page.getByTestId('ebsd-pc-y')).toHaveText('0.360')
  await expect(page.getByTestId('ebsd-pc-z')).toHaveText('0.600')
  await expect(page.getByTestId('ebsd-pc-source')).toHaveAttribute('data-source', 'file')
  await expect(page.getByTestId('ebsd-pc-count')).toHaveText('automatic')
  await shot('01-pc-tab-recorded.png')
  ctx.assertNoJsErrors()
})

test('2: Find fits the center, and the caret and Plot Control both show it', async () => {
  await page.getByTestId('ebsd-tab-Library').click()
  await page.getByTestId('ebsd-step').fill('8')
  await page.getByTestId('ebsd-build').click()
  await expect(page.getByTestId('ebsd-status')).toContainText(/Dictionary ready/i, { timeout: 180_000 })

  await page.getByTestId('ebsd-tab-PC').click()
  await page.getByTestId('ebsd-pc-find').click()
  await expect(page.getByTestId('ebsd-pc-progress')).toBeVisible({ timeout: 10_000 })
  await shot('02-finding.png')
  await expect(page.getByTestId('ebsd-pc-result'))
    .toHaveAttribute('data-trusted', 'true', { timeout: 240_000 })

  for (const axis of ['x', 'y', 'z'] as const) {
    await expect.poll(async () => Math.abs(await value(`ebsd-pc-${axis}`) - TRUE_CENTER[axis]), {
      timeout: 10_000, message: `the caret's ${axis}` }).toBeLessThan(TOLERANCE)
    await expect.poll(async () => Math.abs(await value(`pc-${axis}`) - TRUE_CENTER[axis]), {
      timeout: 10_000, message: `Plot Control's ${axis}` }).toBeLessThan(TOLERANCE)
  }
  await expect(page.getByTestId('ebsd-pc-source')).toHaveAttribute('data-source', 'found')
  await expect(page.getByTestId('pc-source')).toHaveAttribute('data-source', 'found')
  await expect(page.getByTestId('ebsd-pc-map')).toHaveAttribute('data-points', '16')
  await expect(page.getByTestId('ebsd-status')).toContainText('build the dictionary again')
  await shot('03-found.png')
  ctx.assertNoJsErrors()
})

test('3: revert puts the recorded center back in both', async () => {
  await page.getByTestId('ebsd-pc-revert').click()
  await expect(page.getByTestId('ebsd-pc-x')).toHaveText('0.490', { timeout: 10_000 })
  await expect(page.getByTestId('pc-x')).toHaveText('0.490')
  await expect(page.getByTestId('pc-source')).toHaveAttribute('data-source', 'file')
  await expect(page.getByTestId('ebsd-pc-revert')).toHaveCount(0)
  await shot('04-reverted.png')
  ctx.assertNoJsErrors()
})
