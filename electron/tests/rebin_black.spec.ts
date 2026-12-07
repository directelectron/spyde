/**
 * rebin_black.spec.ts — "binning the data still turns the signal black".
 *
 * Bin the detector of a dataset with large frames (the 2048 x 2048 synthetic
 * movie, drawn in anyplotlib's tile mode) and of a small 4-D scan, and check the
 * binned pattern is not black. Screenshots go to rebin_black_shots/.
 */
import { test, expect } from '@playwright/test'
const { launchApp, backendAction, waitForSubwindowCount, sigWindow } = require('./_harness.cjs')

/** The brightest pixel (0-255) in the middle of *window*'s screenshot, clear
 * of its frame and scale bar: a pattern drawn black has none. Read from the
 * screenshot, not a canvas: the pattern is the tiled image, which a page
 * cannot read back from every renderer. */
async function patternBrightness(page, window) {
  const png = (await window.screenshot()).toString('base64')
  return page.evaluate(async (data) => {
    const image = new Image()
    image.src = `data:image/png;base64,${data}`
    await image.decode()
    const canvas = document.createElement('canvas')
    canvas.width = image.width
    canvas.height = image.height
    const context = canvas.getContext('2d')
    context.drawImage(image, 0, 0)
    const pixels = context.getImageData(Math.floor(image.width * 0.35), Math.floor(image.height * 0.35),
      Math.floor(image.width * 0.3), Math.floor(image.height * 0.3)).data
    let brightest = 0
    for (let index = 0; index < pixels.length; index += 4) {
      brightest = Math.max(brightest, (pixels[index] + pixels[index + 1] + pixels[index + 2]) / 3)
    }
    return brightest
  }, png)
}

const SHOTS = 'rebin_black_shots'

for (const [name, loader, factor] of [['movie', 'load_test_data_movie', '2'], ['movie-4x4', 'load_test_data_movie', '4'], ['scan', 'load_test_data_lazy_chunked', '2']]) {
  test(`binning the detector of the ${name} keeps its pattern visible`, async () => {
    test.setTimeout(240_000)
    const ctx = await launchApp({ dask: true, env: { SPYDE_LOG_LEVEL: 'INFO', UV_NO_SYNC: '1', SPYDE_GPU_IMAGE: '0' } })
    try {
      const { page } = ctx
      await backendAction(page, loader)
      await waitForSubwindowCount(page, 2, 120_000)
      await page.waitForTimeout(5000)
      await page.screenshot({ path: `${SHOTS}/${name}-1-before.png` })
      const before = await patternBrightness(page, sigWindow(page))
      expect(before).toBeGreaterThan(100)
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
      // A pattern drawn black takes the signal window's bright pixels with it.
      expect(await patternBrightness(page, sigWindow(page))).toBeGreaterThan(0.4 * before)
      ctx.assertNoJsErrors()
    } finally {
      await ctx.app.close()
    }
  })
}
