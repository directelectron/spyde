/**
 * phase_viewer_progressive.spec.ts — the phase pop-out on a diffraction
 * dataset: it shows its panes at once, fills in as the simulation finishes,
 * and labels the strongest spots with their indices behind a toggle.
 *
 * The bounds: the pane outlines within 1 s of the click (nothing in Python
 * stands between the click and them), the figure within 20 s (about 1.3 s on
 * a warm dev machine, most of it the first structure-factor calculation),
 * and the fill complete within 120 s.
 */
import { test, expect, ElectronApplication, Page } from '@playwright/test'
import { join } from 'path'
import { mkdirSync } from 'fs'
const { launchApp, backendAction } = require('./_harness.cjs')

const CIF = join(__dirname, '..', '..', 'spyde', 'tests', 'Silver__0011135.cif')
const SHOTS = join(__dirname, '..', 'phase_viewer_shots')

let app: ElectronApplication
let page: Page
let ctx: Awaited<ReturnType<typeof launchApp>>

test.describe.configure({ mode: 'serial' })
test.setTimeout(240_000)

const card = () => page.getByTestId('phase-popout').locator('section').last()

/** The detector pane, clipped clear of its title and hover chrome. */
const detector = async () => {
  const box = (await card().locator('iframe').boundingBox())!
  const third = box.width / 3
  return page.screenshot({ clip: { x: box.x + third * 2 + 6, y: box.y + 30,
                                   width: third - 12, height: box.height - 40 } })
}

test.beforeAll(async () => {
  test.setTimeout(240_000)
  mkdirSync(SHOTS, { recursive: true })
  ctx = await launchApp({})
  app = ctx.app
  page = ctx.page
  await app.evaluate(({ ipcMain }, cif) => {
    ipcMain.removeHandler('spyde:pick-file')
    ipcMain.handle('spyde:pick-file', async () => cif)
  }, CIF)
  await backendAction(page, 'load_test_data_si_grains')
  await page.waitForFunction(
    () => document.querySelectorAll('[data-testid="subwindow"]').length >= 2,
    { timeout: 120_000 })
  const navigators = page.getByTestId('subwindow')
    .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^N-/ }) })
  await navigators.last().getByTestId('subwindow-titlebar').click()
  await page.getByTestId('composition-edit').click()
  await page.getByTestId('phase-0-cif').click()
  await expect(page.getByTestId('phase-0-structure')).toContainText('Silver__0011135')
  await page.getByTestId('ptable-done').click()
})

test.afterAll(async () => {
  ctx?.assertNoJsErrors()
  await app?.close()
})

test('the pop-out shows its panes at once and fills them in', async () => {
  const clicked = Date.now()
  await page.getByTestId('composition-structure-0').click()
  await expect(card().getByTestId(/^phase-skeleton-/)).toBeVisible({ timeout: 1_000 })
  const outlines = Date.now() - clicked
  await page.screenshot({ path: join(SHOTS, 'progressive-01-outlines.png') })

  await expect(card().locator('iframe')).toBeVisible({ timeout: 20_000 })
  const figure = Date.now() - clicked
  const fill = card().getByTestId(/^phase-fill-/)
  await expect(fill).toHaveAttribute('data-state', 'complete', { timeout: 120_000 })
  const complete = Date.now() - clicked
  console.log(`phase pop-out: outlines ${outlines} ms, figure ${figure} ms, complete ${complete} ms`)
  await page.waitForTimeout(800)
  await page.screenshot({ path: join(SHOTS, 'progressive-02-complete.png') })
})

test('the spot labels toggle', async () => {
  const labels = card().getByTestId(/^phase-labels-/)
  await expect(labels).toHaveAttribute('aria-checked', 'true')
  await expect(labels).toContainText('hkl labels')
  const labelled = await detector()

  await labels.click()
  await expect(labels).toHaveAttribute('aria-checked', 'false')
  await expect.poll(async () => (await detector()).equals(labelled), { timeout: 10_000 })
    .toBe(false)
  await page.screenshot({ path: join(SHOTS, 'progressive-03-labels-off.png') })

  await labels.click()
  await expect(labels).toHaveAttribute('aria-checked', 'true')
  await expect.poll(async () => (await detector()).equals(labelled), { timeout: 10_000 })
    .toBe(true)
})

test('hiding the spots hides their label toggle', async () => {
  const spots = card().getByTestId(/^phase-spots-/)
  await spots.click()
  await expect(spots).toHaveAttribute('aria-checked', 'false')
  await expect(card().getByTestId(/^phase-labels-/)).toHaveCount(0)
  await spots.click()
  await expect(card().getByTestId(/^phase-labels-/)).toHaveCount(1)
})
