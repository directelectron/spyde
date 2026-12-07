/**
 * pattern_center.spec.ts — the EBSD pattern center in Plot Control.
 *
 *  1  an EBSD scan's axes table has a PC row: X, Y, Z in shares of the screen,
 *     here the synthetic scan's 0.500, 0.500, 0.550;
 *  2  "show" draws the pattern center on the pattern as a purple cross, an
 *     edit to X moves it, and "show" again takes it off.
 *
 * Screenshots land in electron/pattern_center_shots/ (read them).
 */
import { test, expect, Page } from '@playwright/test'
import { join } from 'path'
// eslint-disable-next-line @typescript-eslint/no-var-requires
const { launchApp, backendAction, waitForSubwindowCount, sigWindow, raiseWindow } = require('./_harness.cjs')

const SHOTS = join(__dirname, '..', 'pattern_center_shots')
let ctx: Awaited<ReturnType<typeof launchApp>>
let page: Page

test.beforeAll(async () => {
  ctx = await launchApp({ dask: false })
  page = ctx.page
  await page.waitForTimeout(1500)
  await backendAction(page, 'load_test_data_ebsd')
  await waitForSubwindowCount(page, 2, 60_000)
  await page.waitForTimeout(1500)
  const pattern = sigWindow(page)
  await pattern.getByTestId('subwindow-title').click()
  await raiseWindow(pattern)
})

test.afterAll(async () => { await ctx?.app?.close() })

const shot = (name: string) => page.screenshot({ path: join(SHOTS, name) })

/** Where the purple cross is drawn on the pattern: its pixel count and the
 *  mean column of those pixels, as a share of the canvas width. */
async function purple(): Promise<{ count: number, x: number }> {
  let count = 0, sum = 0, width = 1
  for (const frame of page.frames()) {
    try {
      const found = await frame.evaluate(() => {
        let n = 0, s = 0, w = 1
        for (const c of Array.from(document.querySelectorAll('canvas'))) {
          const g = c.getContext('2d')
          if (!g || !c.width || !c.height) continue
          const d = g.getImageData(0, 0, c.width, c.height).data
          for (let p = 0; p < d.length; p += 4) {
            if (d[p] > 150 && d[p + 1] < 150 && d[p + 2] > 180) { n++; s += (p / 4) % c.width; w = c.width }
          }
        }
        return { n, s, w }
      })
      count += found.n; sum += found.s; width = Math.max(width, found.w)
    } catch { /* a detached frame */ }
  }
  return { count, x: count ? sum / count / width : 0 }
}

test('1: an EBSD scan shows its pattern center in the axes table', async () => {
  await expect(page.getByTestId('pc-row')).toBeVisible({ timeout: 15_000 })
  await expect(page.getByTestId('pc-x')).toHaveText('0.500')
  await expect(page.getByTestId('pc-y')).toHaveText('0.500')
  await expect(page.getByTestId('pc-z')).toHaveText('0.550')
  await expect(page.getByTestId('pc-show')).toHaveAttribute('data-on', 'false')
  await shot('01-pc-row.png')
})

test('2: show draws the cross, an edit moves it, show again hides it', async () => {
  expect((await purple()).count).toBe(0)
  await page.getByTestId('pc-show').click()
  await expect(page.getByTestId('pc-show')).toHaveAttribute('data-on', 'true')
  await expect.poll(async () => (await purple()).count, {
    timeout: 15_000, message: 'no purple cross drawn' }).toBeGreaterThan(10)
  const centered = await purple()
  await shot('02-cross-shown.png')

  await page.getByTestId('pc-x').click()
  await page.getByTestId('pc-x-input').fill('0.3')
  await page.getByTestId('pc-x-input').press('Enter')
  await expect(page.getByTestId('pc-x')).toHaveText('0.300', { timeout: 10_000 })
  await expect.poll(async () => (await purple()).x, {
    timeout: 15_000, message: 'the cross did not move left' }).toBeLessThan(centered.x - 0.05)
  await shot('03-cross-moved.png')

  await page.getByTestId('pc-show').click()
  await expect(page.getByTestId('pc-show')).toHaveAttribute('data-on', 'false')
  await expect.poll(async () => (await purple()).count, {
    timeout: 15_000, message: 'the cross is still drawn' }).toBe(0)
  await shot('04-cross-hidden.png')
  ctx.assertNoJsErrors()
})
