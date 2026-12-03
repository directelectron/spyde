/**
 * crop_rebin_views.spec.ts — Crop and scan Rebin open as views of their
 * source, on LAZY chunked 4-D data: the result's navigator is the source's
 * cut (Crop) or binned (Rebin) at once, not recomputed, and its frames are
 * read through the source's reader. Screenshots go to crop_rebin_shots/.
 */
import { test, expect } from '@playwright/test'
const { launchApp, backendAction, waitForSubwindowCount, sigWindow } = require('./_harness.cjs')

const SHOTS = 'crop_rebin_shots'
// A navigator still filling: the status bar keeps "… 100%" once it is done.
const UNFINISHED_NAVIGATOR = /Computing navigator\D*\b\d{1,2}%/
let ctx: Awaited<ReturnType<typeof launchApp>>

test.beforeAll(async () => {
  ctx = await launchApp({ dask: true, env: { SPYDE_LOG_LEVEL: 'INFO', UV_NO_SYNC: '1' } })
  await backendAction(ctx.page, 'load_test_data_lazy_chunked')
  await waitForSubwindowCount(ctx.page, 2, 120_000)
})

test.afterAll(async () => {
  await ctx?.app?.close()
})

test.setTimeout(300_000)

async function toolbar(name: string) {
  const { page } = ctx
  const sig = sigWindow(page)
  await sig.getByTestId('subwindow-title').click()
  await sig.getByTestId('subwindow-titlebar').hover()
  await sig.getByTestId(`action-btn-${name}`).click({ timeout: 30_000 })
}

test('crop the scan and the detector, then bin both', async () => {
  const { page } = ctx
  // The source's navigator has to be finished to be cut or binned.
  await expect.poll(async () => page.getByText(UNFINISHED_NAVIGATOR).count(),
    { timeout: 120_000 }).toBe(0)
  await page.waitForTimeout(1000)
  await page.screenshot({ path: `${SHOTS}/01-source.png` })

  await toolbar('Crop')
  await expect(page.getByTestId('crop-wizard')).toBeVisible({ timeout: 10_000 })
  const ranges: Record<string, [string, string]> = {
    nav0: ['4', '20'], nav1: ['4', '20'], sig0: ['4', '28'], sig1: ['4', '28'],
  }
  for (const [key, [from, to]] of Object.entries(ranges)) {
    for (const [end, value] of [['from', from], ['to', to]] as const) {
      const field = page.getByTestId(`crop-${key}-${end}`)
      if (await field.count()) {
        await field.fill(value)
        await field.press('Enter')
      }
    }
  }
  await page.waitForTimeout(1500)
  await page.screenshot({ path: `${SHOTS}/02-crop-panel.png` })
  const started = Date.now()
  await page.getByTestId('crop-run').click()
  await waitForSubwindowCount(page, 4, 60_000)
  await page.waitForTimeout(2000)
  await page.screenshot({ path: `${SHOTS}/03-cropped.png` })
  console.log(`cropped dataset open in ${Date.now() - started} ms`)
  expect(await page.getByText(UNFINISHED_NAVIGATOR).count(),
    'the cropped navigator was computed again instead of cut').toBe(0)

  await toolbar('Rebin')
  for (const [key, value] of [['scan_x', '2'], ['scan_y', '2'], ['scale_x', '2'], ['scale_y', '2']]) {
    await page.getByTestId(`param-row-${key}`).locator('input').fill(value)
  }
  await page.screenshot({ path: `${SHOTS}/04-rebin-params.png` })
  await page.getByTestId('action-run').click()
  await waitForSubwindowCount(page, 6, 60_000)
  await page.waitForTimeout(2000)
  await page.screenshot({ path: `${SHOTS}/05-binned.png` })
  ctx.assertNoJsErrors()
})
