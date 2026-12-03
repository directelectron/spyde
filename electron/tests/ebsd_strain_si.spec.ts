/**
 * ebsd_strain_si.spec.ts — EBSD Strain on the real Si nano-indent, the whole
 * 64 x 64 scan of 2048 x 2048 frames (33 GB), opened and fitted lazily the way a
 * user does it: File → the MRC (a DE-Server movie, 4096 frames) → fold it into
 * a 64 x 64 EBSD scan at 25 nm in the console → the caret with the 11-2026
 * maps' geometry → Run → Commit.
 *
 * Skips when the dataset is not on this machine. SPYDE_SI_INDENT overrides
 * its path. Screenshots go to ebsd_strain_si_shots/.
 */
import { test, expect } from '@playwright/test'
import { existsSync } from 'fs'
const { launchApp, backendAction, waitForSubwindowCount } = require('./_harness.cjs')

const MRC = process.env.SPYDE_SI_INDENT
  ?? 'D:/directelectron_hr-ebsd-patterns_2025-02-06_1954/20241121_29463_256_frames_dark_and gain_corrected_movie_countedframes.mrc'
const SHOTS = 'ebsd_strain_si_shots'
// The 11-2026 maps' pattern center (Bruker), moved to the field's middle: it
// was given at scan point (0, 0) as (0.4714, 0.535, 0.8788), with 12 um screen
// pixels at 2048, a 25 nm step and a 70 degree tilt.
const PC = { 'pc-x': '0.43936', 'pc-y': '0.50489', 'pc-z': '0.86784' }

let ctx: Awaited<ReturnType<typeof launchApp>>

test.skip(!existsSync(MRC), `the Si indent is not at ${MRC}`)
test.setTimeout(40 * 60_000)

test.beforeAll(async () => {
  // UV_NO_SYNC: the venv as it is, so a de-ebsd ahead of its release is used.
  ctx = await launchApp({ dask: true, env: { SPYDE_LOG_LEVEL: 'INFO', UV_NO_SYNC: '1' } })
})

test.afterAll(async () => {
  await ctx?.app?.close()
})

test('the Si indent, fitted lazily against a 5x5 reference', async () => {
  const { page } = ctx

  await backendAction(page, 'open_file', { path: MRC })
  await waitForSubwindowCount(page, 2, 600_000)
  await page.waitForTimeout(3000)
  await page.screenshot({ path: `${SHOTS}/01-opened-as-a-movie.png` })

  // A DE-Server movie opens as a 4096-frame stack with no scan-shape prompt,
  // so fold it in the console: a lazy reshape, nothing read.
  const fold = "e = hs.signals.Signal2D(s1.data.reshape(64, 64, 2048, 2048)).as_lazy(); "
    + "[setattr(a, 'scale', 0.025) or setattr(a, 'units', 'µm') for a in e.axes_manager.navigation_axes]; "
    + "e.set_signal_type('EBSD'); e.metadata.General.title = 'Si indent 64x64'; show(e)"
  await page.getByTestId('console-input').click()
  await page.getByTestId('console-input').fill(fold)
  await page.screenshot({ path: `${SHOTS}/02-fold-in-the-console.png` })
  await page.keyboard.press('Enter')
  await waitForSubwindowCount(page, 4, 600_000)
  await page.waitForTimeout(5000)
  const sig = page.getByTestId('subwindow')
    .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^S-/ }) })
    .filter({ hasText: 'Si indent' }).first()
  await page.screenshot({ path: `${SHOTS}/03-the-64x64-scan.png` })

  await sig.getByTestId('subwindow-title').click()
  await sig.getByTestId('subwindow-titlebar').hover()
  await sig.getByTestId('action-btn-EBSD Strain').click({ timeout: 60_000 })
  await expect(page.getByTestId('ebsd-strain-wizard')).toBeVisible({ timeout: 30_000 })
  await waitForSubwindowCount(page, 5, 120_000)
  // The recorded geometry lands first; type over it, then read it back.
  await expect(page.getByTestId('ebsd-strain-pc-x')).not.toHaveValue('', { timeout: 30_000 })
  for (const [id, value] of Object.entries(PC)) {
    await page.getByTestId(`ebsd-strain-${id}`).fill(value)
    await page.getByTestId(`ebsd-strain-${id}`).blur()
    await expect(page.getByTestId(`ebsd-strain-${id}`)).toHaveValue(value)
  }
  await page.getByTestId('ebsd-strain-sample-tilt').fill('70')
  await page.getByTestId('ebsd-strain-screen-pixel').fill('12')
  await page.waitForTimeout(6000)
  await page.screenshot({ path: `${SHOTS}/04-reference-and-pattern-centers.png` })

  await page.getByTestId('ebsd-strain-run').click()
  await page.waitForTimeout(60_000)
  await page.screenshot({ path: `${SHOTS}/05-filling.png` })
  await expect(page.getByTestId('ebsd-strain-status'))
    .toContainText(/points fitted/i, { timeout: 35 * 60_000 })
  await page.screenshot({ path: `${SHOTS}/06-fitted.png` })

  await page.getByTestId('ebsd_strain-commit').click()
  await page.waitForTimeout(4000)
  await page.screenshot({ path: `${SHOTS}/07-committed-exx.png` })
  for (const chip of ['εyy', 'εxy', 'rotation']) {
    await page.getByRole('button', { name: chip, exact: true }).first().click()
    await page.waitForTimeout(2500)
    await page.screenshot({ path: `${SHOTS}/08-committed-${chip}.png` })
  }
  ctx.assertNoJsErrors()
})
