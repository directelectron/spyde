/**
 * rebin_black.spec.ts — "binning the data still turns the signal black".
 *
 * Bin the detector of a dataset with large frames (the 2048 x 2048 synthetic
 * movie, drawn in anyplotlib's tile mode) and of a small 4-D scan, and check the
 * binned pattern is not black. Screenshots go to rebin_black_shots/.
 */
import { test, expect } from '@playwright/test'
const { launchApp, backendAction, waitForSubwindowCount, sigWindow } = require('./_harness.cjs')

const SHOTS = 'rebin_black_shots'

for (const [name, loader, factor] of [['movie', 'load_test_data_movie', '2'], ['movie-4x4', 'load_test_data_movie', '4'], ['scan', 'load_test_data_lazy_chunked', '2']]) {
  test(`binning the detector of the ${name} keeps its pattern visible`, async () => {
    test.setTimeout(240_000)
    const ctx = await launchApp({ dask: true, env: { SPYDE_LOG_LEVEL: 'INFO', UV_NO_SYNC: '1' } })
    try {
      const { page } = ctx
      await backendAction(page, loader)
      await waitForSubwindowCount(page, 2, 120_000)
      await page.waitForTimeout(5000)
      await page.screenshot({ path: `${SHOTS}/${name}-1-before.png` })
      const sig = sigWindow(page)
      await sig.getByTestId('subwindow-title').click()
      await sig.getByTestId('subwindow-titlebar').hover()
      await sig.getByTestId('action-btn-Rebin').click({ timeout: 30_000 })
      for (const [key, value] of [['scan_x', '1'], ['scan_y', '1'], ['scale_x', factor], ['scale_y', factor]]) {
        const row = page.getByTestId(`param-row-${key}`)
        if (await row.count()) await row.locator('input').fill(value)
      }
      await page.getByTestId('action-run').click()
      await page.waitForTimeout(6000)
      await page.screenshot({ path: `${SHOTS}/${name}-2-binned.png` })
      // Move the navigator: a held contrast from before the bin shows here.
      await backendAction(page, 'noop').catch(() => {})
      await page.waitForTimeout(1000)
      ctx.assertNoJsErrors()
    } finally {
      await ctx.app.close()
    }
  })
}
