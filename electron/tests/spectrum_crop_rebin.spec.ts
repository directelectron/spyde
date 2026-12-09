/**
 * spectrum_crop_rebin.spec.ts — Rebin Spectrum and Crop on an EELS spectrum image.
 *
 *  1  Rebin Spectrum by 4 in energy: the spectrum window switches to a
 *     "Binned" node of 256 channels (1024 / 4), and the workflow tree shows it;
 *  2  Crop on that node: the panel has the energy axis and the scan, a span
 *     sits on the spectrum and a rectangle on the navigator, and Crop opens
 *     a new dataset of the cut, binned spectrum.
 *
 * `load_test_data_eels` is the bundled synthetic 16 x 16 x 1024 EELS map
 * (200–800 eV). Screenshots land in electron/spectrum_crop_shots/.
 */
import { test, expect, Page } from '@playwright/test'
import { mkdirSync } from 'fs'
import { join } from 'path'
// eslint-disable-next-line @typescript-eslint/no-var-requires
const { launchApp, raiseWindow, backendAction, waitForSubwindowCount, sigWindow } = require('./_harness.cjs')

const SHOTS = join(__dirname, '..', 'spectrum_crop_shots')
mkdirSync(SHOTS, { recursive: true })
test.setTimeout(180_000)

let ctx: Awaited<ReturnType<typeof launchApp>>
let page: Page

test.beforeAll(async () => {
  ctx = await launchApp({ dask: false, env: { SPYDE_LOG_LEVEL: 'WARNING' } })
  page = ctx.page
  await backendAction(page, 'load_test_data_eels')
  await waitForSubwindowCount(page, 2, 60_000)
  await page.getByTestId('tile-windows').click()
  await page.waitForTimeout(1500)
})

test.afterAll(async () => { await ctx?.app?.close() })

const shot = (name: string) => page.screenshot({ path: join(SHOTS, name) })

test('1: Rebin Spectrum sums the energy axis into a Binned node', async () => {
  const win = sigWindow(page)
  await win.getByTestId('subwindow-titlebar').hover()
  await raiseWindow(win)
  await expect(win.getByTestId('action-btn-Rebin')).toHaveCount(0)
  await win.getByTestId('action-btn-Rebin Spectrum').click()
  const flyout = page.getByTestId('action-flyout')
  await expect(flyout).toBeVisible()
  await flyout.getByTestId('param-energy').fill('4')
  await shot('01-rebin-caret.png')
  await page.getByTestId('action-run').click()
  await expect(flyout).toBeHidden()

  await win.getByTestId('subwindow-titlebar').click({ position: { x: 8, y: 8 } })
  await expect(page.getByTestId('dataset-strip')).toContainText('256', { timeout: 30_000 })
  await expect(page.getByText('Binned').first()).toBeVisible()
  await page.waitForTimeout(800)
  await shot('02-binned.png')
})

test('2: Crop cuts the binned spectrum and the scan into a new dataset', async () => {
  const win = sigWindow(page)
  await win.getByTestId('subwindow-titlebar').hover()
  await raiseWindow(win)
  await win.getByTestId('action-btn-Crop').click()
  const panel = page.getByTestId('crop-wizard')
  await expect(panel).toBeVisible()
  await expect(page.getByTestId('crop-axis-sig0')).toHaveText(/Energy loss/)
  await expect(panel.locator('[data-testid^="crop-axis-"]')).toHaveCount(3)

  const set = async (key: string, first: number, last: number) => {
    const to = page.getByTestId(`crop-${key}-to`)
    const from = page.getByTestId(`crop-${key}-from`)
    await to.fill(String(last)); await to.blur()
    await from.fill(String(first)); await from.blur()
    await expect(from).toHaveValue(String(first))
    await expect(to).toHaveValue(String(last))
  }
  await set('sig0', 40, 199)
  await set('nav0', 2, 13)
  await expect(page.getByTestId('crop-sig0-value')).toContainText('eV')
  await expect(page.getByTestId('crop-summary')).toContainText('sig 160')
  await page.waitForTimeout(800)
  await shot('03-crop-panel.png')

  await page.getByTestId('crop-run').click()
  await waitForSubwindowCount(page, 4, 60_000)
  await page.getByTestId('tile-windows').click()
  await page.waitForTimeout(1500)
  const result = page.getByTestId('subwindow').filter({ hasText: '(cropped)' }).first()
  await expect(result).toBeVisible()
  await result.getByTestId('subwindow-titlebar').click({ position: { x: 8, y: 8 } })
  await expect(page.getByTestId('dataset-strip')).toContainText('160')
  await shot('04-cropped.png')
  ctx.assertNoJsErrors()
})
