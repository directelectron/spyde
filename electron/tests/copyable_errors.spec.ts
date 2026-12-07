/**
 * copyable_errors.spec.ts — every error can be copied whole.
 *
 * A real backend failure (a dataset that will not open; a library whose
 * structure file will not parse) is shown with a Copy button whose text holds
 * the message, the Python traceback and the versions, and a Details pop-over
 * that shows the same without growing the surface it sits in.
 *
 * Screenshots go to SPYDE_ERROR_SHOTS when set, else electron/copyable_errors_shots.
 */
import { test, expect, type ElectronApplication, type Page } from '@playwright/test'
import { copyFileSync, mkdirSync, mkdtempSync, writeFileSync } from 'fs'
import { tmpdir } from 'os'
import { join } from 'path'

const { launchApp, backendAction, waitForSubwindowCount } = require('./_harness.cjs')

const SHOTS = process.env.SPYDE_ERROR_SHOTS ?? join(__dirname, '..', 'copyable_errors_shots')
mkdirSync(SHOTS, { recursive: true })
const CIF = join(__dirname, '..', '..', 'spyde', 'tests', 'Silver__0011135.cif')

test.setTimeout(240_000)

const clipboardText = (app: ElectronApplication) =>
  app.evaluate(({ clipboard }) => clipboard.readText())

/** Click Copy and return what reached the clipboard. */
async function copyFrom(app: ElectronApplication, page: Page, testid: string): Promise<string> {
  await app.evaluate(({ clipboard }) => clipboard.writeText(''))
  await page.getByTestId(`${testid}-copy`).click()
  await expect(page.getByTestId(`${testid}-copy`)).toHaveText('Copied')
  await expect.poll(() => clipboardText(app)).not.toBe('')
  return clipboardText(app)
}

test('a backend error in the status bar copies with its traceback and versions', async () => {
  const ctx = await launchApp({})
  const { app, page } = ctx
  try {
    const folder = mkdtempSync(join(tmpdir(), 'spyde-copyable-error-'))
    const broken = join(folder, 'broken.hspy')
    writeFileSync(broken, 'this is not an HDF5 file')

    await backendAction(page, 'open_file', { path: broken })
    const status = page.getByTestId('status-error')
    await expect(status).toBeVisible({ timeout: 60_000 })
    await expect(page.getByTestId('status-error-message')).toContainText('Failed to load broken.hspy')

    const text = await copyFrom(app, page, 'status-error')
    expect(text).toContain('Failed to load broken.hspy')
    expect(text).toContain('Traceback (most recent call last)')
    expect(text).toMatch(/^SpyDE: /m)
    expect(text).toMatch(/^numpy: /m)
    expect(text).toContain('Interface: SpyDE app')

    // The status bar does not grow: Details opens over the app.
    const barBefore = await page.getByTestId('status-text').boundingBox()
    await page.getByTestId('status-error-details').click()
    const popover = page.getByTestId('status-error-popover')
    await expect(popover).toBeVisible()
    await expect(page.getByTestId('status-error-details-text')).toContainText('Traceback')
    expect((await page.getByTestId('status-text').boundingBox())?.height).toBe(barBefore?.height)
    await page.screenshot({ path: join(SHOTS, '01-status-bar-details.png') })
    await page.keyboard.press('Escape')
    await expect(popover).toHaveCount(0)
    await page.screenshot({ path: join(SHOTS, '02-status-bar.png') })
  } finally {
    await ctx.app.close()
  }
})

test('a failed library build in the wizard footer copies with its traceback', async () => {
  const folder = mkdtempSync(join(tmpdir(), 'spyde-copyable-error-'))
  const cif = join(folder, 'Silver_copy.cif')
  copyFileSync(CIF, cif)

  const ctx = await launchApp({})
  const { app, page } = ctx
  try {
    await app.evaluate(({ ipcMain }, path) => {
      ipcMain.removeHandler('spyde:pick-file')
      ipcMain.handle('spyde:pick-file', async () => path)
    }, cif)
    await backendAction(page, 'load_test_data_si_grains')
    await waitForSubwindowCount(page, 2, 120_000)

    const signalWindow = page.getByTestId('subwindow')
      .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^S-/ }) }).first()
    await signalWindow.getByTestId('subwindow-titlebar').hover()
    await signalWindow.getByTestId('action-btn-Orientation Mapping').click()
    await expect(page.getByTestId('orientation-wizard')).toBeVisible()
    await page.getByTestId('om-add-phase').click()
    await page.getByTestId('phase-0-cif').click()
    await expect(page.getByTestId('phase-0-structure')).toContainText('Silver_copy')
    await page.getByTestId('ptable-done').click()

    // The structure file goes bad after it was chosen: the build itself fails.
    writeFileSync(cif, 'data_broken\n_cell_length_a not-a-number\n')
    await page.getByTestId('om-tab-Library').click()
    await page.getByTestId('om-generate').click()

    const footer = page.getByTestId('om-status-error')
    await expect(footer).toBeVisible({ timeout: 120_000 })
    await expect(footer).toContainText('Library failed')

    const text = await copyFrom(app, page, 'om-status-error')
    expect(text).toContain('Library failed')
    expect(text).toContain('Traceback (most recent call last)')
    expect(text).toMatch(/^SpyDE: /m)

    await page.getByTestId('om-status-error-details').click()
    await expect(page.getByTestId('om-status-error-popover')).toBeVisible()
    await page.screenshot({ path: join(SHOTS, '03-wizard-footer-details.png') })
  } finally {
    await ctx.app.close()
  }
})

test('an interface error copies with the versions the backend sent', async () => {
  const ctx = await launchApp({})
  const { app, page } = ctx
  try {
    await backendAction(page, 'load_test_data_si_grains')
    await waitForSubwindowCount(page, 2, 120_000)
    const box = page.locator('[data-testid^="figure-box-"]').first()
    const id = Number((await box.getAttribute('data-testid'))!.replace('figure-box-', ''))
    await page.evaluate((m) => { (window as any)._spyde_test_inject?.(m) },
      { type: 'navigator_options', window_id: id, names: [{ not: 'text' }, { also: 'not' }], current: null })
    await expect(page.getByTestId('render-error')).toBeVisible()

    const text = await copyFrom(app, page, 'render-error-message')
    expect(text).toMatch(/^SpyDE: /m)
    expect(text).toContain('Interface: SpyDE app')
    await page.screenshot({ path: join(SHOTS, '04-window-render-error.png') })

    // The update card's error, pushed over its real channel.
    await app.evaluate(({ BrowserWindow }) => {
      BrowserWindow.getAllWindows()[0]?.webContents.send('spyde:update-status',
        { state: 'error', message: 'Update check timed out — check your connection and try again.' })
    })
    await expect(page.getByTestId('update-card-error-copyable')).toBeVisible()
    expect(await copyFrom(app, page, 'update-card-error-copyable')).toContain('Update check timed out')
    await page.screenshot({ path: join(SHOTS, '05-update-card.png') })
  } finally {
    await ctx.app.close()
  }
})
