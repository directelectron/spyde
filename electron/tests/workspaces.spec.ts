/**
 * workspaces.spec.ts — workspaces are tabs, each its own project.
 *
 *   - data opened in a tab stays in that tab: switching shows only its windows;
 *   - the console sees only the active tab's signals;
 *   - a window created while its tab is hidden still draws when it is shown
 *     (figures mount hidden, under anyplotlib's zero-size guard);
 *   - closing a tab asks first, closes its windows, and the backend no longer
 *     holds its data;
 *   - Ctrl+T / Ctrl+Tab / Ctrl+Shift+Tab, and rename by double-click.
 *
 * Screenshots go to SPYDE_WORKSPACE_SHOTS when set, else workspaces_shots/.
 */
import { test, expect, Page } from '@playwright/test'
import { mkdirSync } from 'fs'
import { join } from 'path'
import { WORKSPACE_STRIP_HEIGHT } from '../src/renderer/src/components/layoutMetrics'
const { launchApp, backendAction } = require('./_harness.cjs')

const SHOTS = process.env.SPYDE_WORKSPACE_SHOTS || join(__dirname, '..', 'workspaces_shots')
mkdirSync(SHOTS, { recursive: true })
test.setTimeout(180_000)

const shown = (page: Page) => page.locator('[data-testid="subwindow"]:visible')
const mounted = (page: Page) => page.locator('[data-testid="subwindow"]')

async function shot(page: Page, name: string) {
  await page.screenshot({ path: join(SHOTS, `${name}.png`) })
}

/** Bright pixels drawn in the figures of the windows on screen. */
async function brightPixelsOnScreen(page: Page): Promise<number> {
  let total = 0
  for (const frame of page.frames()) {
    const element = await frame.frameElement().catch(() => null)
    if (!element || !(await element.isVisible())) continue
    total += await frame.evaluate(() => {
      let n = 0
      for (const canvas of Array.from(document.querySelectorAll('canvas'))) {
        const context = canvas.getContext('2d')
        if (!context || !canvas.width || !canvas.height) continue
        const data = context.getImageData(0, 0, canvas.width, canvas.height).data
        for (let p = 0; p < data.length; p += 4) {
          if (data[p] > 30 || data[p + 1] > 30 || data[p + 2] > 30) n++
        }
      }
      return n
    }).catch(() => 0)
  }
  return total
}

/** Run a console cell and wait for its echo to say `expected`. */
async function run(page: Page, code: string, expected: string) {
  const input = page.getByTestId('console-input')
  await input.click()
  await input.fill(code)
  await input.press('Enter')
  // A value echoes in console-echo, an exception in console-error-toggle.
  await expect(page.locator('[data-testid="console-echo"], [data-testid="console-error-toggle"]'))
    .toContainText(expected, { timeout: 15_000 })
}

async function summary(backend: any, page: Page): Promise<any> {
  const before = backend.logBuffer.length
  await backendAction(page, 'test_workspace_summary')
  for (let i = 0; i < 100; i++) {
    const line = backend.logBuffer.slice(before).find((l: string) => l.includes('[WORKSPACES]'))
    if (line) return JSON.parse(line.slice(line.indexOf('{')))
    await page.waitForTimeout(100)
  }
  throw new Error('no workspace summary')
}

test('workspaces keep their data, console and windows apart', async () => {
  const { app, page, backend, assertNoJsErrors } = await launchApp()
  try {
    await expect(page.getByTestId('workspace-tab-1')).toHaveAttribute('data-active', 'true',
      { timeout: 30_000 })
    // One tab: shown with its +, but nothing to close.
    await expect(page.getByTestId('workspace-new')).toBeVisible()
    await expect(page.getByTestId('workspace-close-1')).toHaveCount(0)
    // Its own full-width, fixed-height bar directly under the app bar, above
    // the window area.
    const appBar = (await page.getByTestId('app-bar').boundingBox())!
    const strip = (await page.getByTestId('workspace-tabs').boundingBox())!
    const area = (await page.getByTestId('mdi-area').boundingBox())!
    const viewport = await page.evaluate(() => window.innerWidth)
    expect(strip.y).toBeCloseTo(appBar.y + appBar.height, 0)
    expect(strip.x).toBe(0)
    expect(strip.width).toBe(viewport)
    expect(strip.height).toBe(WORKSPACE_STRIP_HEIGHT)
    expect(area.y).toBeGreaterThanOrEqual(strip.y + strip.height - 0.5)

    // ── Workspace 1: a 2-D image ──────────────────────────────────────────
    await backendAction(page, 'load_test_data_image')
    await expect(shown(page)).toHaveCount(1, { timeout: 30_000 })
    const imageWindow = await shown(page).first().getAttribute('data-window-id')

    // ── Workspace 2: a 4-D dataset (navigator + signal) ───────────────────
    await page.getByTestId('workspace-new').click()
    await expect(page.getByTestId('workspace-tab-2')).toHaveAttribute('data-active', 'true')
    await expect(page.getByTestId('workspace-name-2')).toHaveText('Workspace 2')
    await expect(shown(page)).toHaveCount(0)
    await backendAction(page, 'load_test_data')
    await expect(shown(page)).toHaveCount(2, { timeout: 30_000 })
    await expect(mounted(page)).toHaveCount(3)
    await expect.poll(() => brightPixelsOnScreen(page), { timeout: 15_000 }).toBeGreaterThan(0)
    await shot(page, '01-two-workspaces')

    // ── Switching shows only each tab's windows ───────────────────────────
    await page.getByTestId('workspace-tab-1').click()
    await expect(shown(page)).toHaveCount(1)
    await expect(shown(page).first()).toHaveAttribute('data-window-id', imageWindow!)
    // Kept mounted, so the image is there at once — nothing rebuilt.
    expect(await brightPixelsOnScreen(page)).toBeGreaterThan(0)
    await shot(page, '02-switched-to-workspace-1')

    // ── The console sees only the active tab's signals ────────────────────
    await run(page, 's1.metadata.General.title', 'test_image')
    await run(page, 'test_data', 'NameError')
    await page.getByTestId('workspace-tab-2').click()
    await expect(shown(page)).toHaveCount(2)
    await run(page, 's1.metadata.General.title', 'test_data')
    await run(page, 'test_image', 'NameError')
    await shot(page, '03-workspace-2-console')

    // ── A window born while its tab is hidden draws when shown ────────────
    // The load is queued for workspace 2, then the tab changes before its
    // windows arrive, so they mount hidden.
    await page.evaluate(() => window.electron.action('load_test_data_line', {}))
    await page.getByTestId('workspace-tab-1').click()
    await expect(mounted(page)).toHaveCount(4, { timeout: 30_000 })
    await expect(shown(page)).toHaveCount(1)
    await page.getByTestId('workspace-tab-2').click()
    await expect(shown(page)).toHaveCount(3)
    await expect.poll(() => brightPixelsOnScreen(page), { timeout: 15_000 }).toBeGreaterThan(0)
    // ── Minimized windows belong to their workspace ───────────────────────
    const lineWindow = await shown(page).last().getAttribute('data-window-id')
    await shown(page).last().getByTestId('minimize-btn').click()
    await expect(page.getByTestId(`min-chip-${lineWindow}`)).toBeVisible()
    await page.getByTestId('workspace-tab-1').click()
    await expect(page.getByTestId(`min-chip-${lineWindow}`)).toHaveCount(0)
    await expect(page.getByTestId('minimized-bar')).toHaveCount(0)
    await shown(page).first().getByTestId('minimize-btn').click()
    await expect(shown(page)).toHaveCount(0)
    await expect(page.getByTestId(`min-chip-${imageWindow}`)).toBeVisible()
    // The shelf sits under the strip, inside the window area — never between
    // the strip and the app bar.
    const shelf = (await page.getByTestId('minimized-bar').boundingBox())!
    const stripNow = (await page.getByTestId('workspace-tabs').boundingBox())!
    expect(shelf.y).toBeGreaterThanOrEqual(stripNow.y + stripNow.height - 0.5)
    await shot(page, '06-minimized-workspace-1')
    await page.getByTestId('workspace-tab-2').click()
    await expect(page.getByTestId(`min-chip-${imageWindow}`)).toHaveCount(0)
    await expect(page.getByTestId(`min-chip-${lineWindow}`)).toBeVisible()
    await expect(shown(page)).toHaveCount(2)
    await shot(page, '07-minimized-workspace-2')
    await page.getByTestId('workspace-tab-1').click()
    await page.getByTestId(`min-chip-${imageWindow}`).click()
    await expect(shown(page)).toHaveCount(1)
    await expect(shown(page).first()).toHaveAttribute('data-window-id', imageWindow!)
    await expect(page.getByTestId('minimized-bar')).toHaveCount(0)
    await page.getByTestId('workspace-tab-2').click()
    await expect(shown(page)).toHaveCount(2)

    const before = await summary(backend, page)
    expect(before.workspaces['2'].trees.sort()).toEqual(['1D Spectrum', 'test_data'])
    expect(before.workspaces['1'].trees).toEqual(['test_image'])

    // ── Closing a tab asks, then frees its data ───────────────────────────
    await page.getByTestId('workspace-close-2').click()
    await expect(page.getByTestId('workspace-close-confirm')).toBeVisible()
    await expect(page.getByTestId('workspace-close-confirm')).toContainText('3 windows')
    await shot(page, '04-close-confirm')
    await page.getByTestId('workspace-close-confirm-button').click()
    await expect(page.getByTestId('workspace-tab-2')).toHaveCount(0, { timeout: 15_000 })
    await expect(page.getByTestId('workspace-tab-1')).toHaveAttribute('data-active', 'true')
    await expect(mounted(page)).toHaveCount(1)
    await expect(shown(page).first()).toHaveAttribute('data-window-id', imageWindow!)
    // Its minimized window went with it.
    await expect(page.getByTestId(`min-chip-${lineWindow}`)).toHaveCount(0)
    await expect(page.getByTestId('minimized-bar')).toHaveCount(0)
    const after = await summary(backend, page)
    expect(Object.keys(after.workspaces)).toEqual(['1'])
    expect(after.workspaces['1'].trees).toEqual(['test_image'])
    expect(after.workspaces['1'].windows).toEqual([Number(imageWindow)])
    // Trees of the closed tab still alive after a collection. Zero once a
    // closed plot closes its figure (directelectron/spyde#278); until then the
    // widget registry keeps every closed window's figure, and so its tree.
    test.info().annotations.push({
      type: 'closed_trees_alive', description: String(after.closed_trees_alive),
    })
    // The console of the remaining tab is untouched.
    await run(page, 's1.metadata.General.title', 'test_image')
    await shot(page, '05-after-close')

    // ── Keys and rename ───────────────────────────────────────────────────
    await page.getByTestId('mdi-area').click({ position: { x: 5, y: 5 } })
    await page.keyboard.press('Control+t')
    await expect(page.getByTestId('workspace-tab-3')).toHaveAttribute('data-active', 'true')
    await expect(shown(page)).toHaveCount(0)
    await page.keyboard.press('Control+Tab')
    await expect(page.getByTestId('workspace-tab-1')).toHaveAttribute('data-active', 'true')
    // A real key press goes through the main process first, and works while a
    // figure's iframe has the keyboard.
    await shown(page).first().locator('iframe').first().click()
    await app.evaluate(({ BrowserWindow }) => {
      const contents = BrowserWindow.getAllWindows()[0].webContents
      contents.sendInputEvent({ type: 'keyDown', keyCode: 'Tab', modifiers: ['control'] })
      contents.sendInputEvent({ type: 'keyUp', keyCode: 'Tab', modifiers: ['control'] })
    })
    await expect(page.getByTestId('workspace-tab-3')).toHaveAttribute('data-active', 'true')
    await page.getByTestId('mdi-area').click({ position: { x: 5, y: 5 } })
    await page.keyboard.press('Control+Tab')
    await expect(page.getByTestId('workspace-tab-1')).toHaveAttribute('data-active', 'true')
    await page.keyboard.press('Control+Shift+Tab')
    await expect(page.getByTestId('workspace-tab-3')).toHaveAttribute('data-active', 'true')
    await page.getByTestId('workspace-tab-3').dblclick()
    await page.getByTestId('workspace-rename-input').fill('Analysis')
    await page.getByTestId('workspace-rename-input').press('Enter')
    await expect(page.getByTestId('workspace-name-3')).toHaveText('Analysis')
    // An empty tab closes without asking.
    await page.getByTestId('workspace-close-3').click()
    await expect(page.getByTestId('workspace-close-confirm')).toHaveCount(0)
    await expect(page.getByTestId('workspace-tab-3')).toHaveCount(0, { timeout: 15_000 })
    await expect(shown(page)).toHaveCount(1)
    // Tabs coming and going never moved the window area.
    expect((await page.getByTestId('mdi-area').boundingBox())!.y).toBe(area.y)

    assertNoJsErrors()
  } finally {
    await app.close()
  }
})
