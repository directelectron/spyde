/**
 * _harness.cjs — shared Playwright helpers for the SpyDE Electron e2e suite.
 *
 * CommonJS on purpose: Node 23 + Playwright 1.61 crash
 * (`context.conditions?.includes is not a function`) on any cross-file relative
 * `.ts` import, so the shared launch + helpers live in a `.cjs` module that the
 * `.spec.ts` files `require()` at runtime instead of `import`ing.
 *
 * What this gives every spec that opts in:
 *  - ONE canonical app launch (eager SPYDE_NO_DASK or real LocalCluster).
 *  - RENDERER JS-ERROR CAPTURE: page `pageerror` + console `error` are collected;
 *    `assertNoJsErrors()` fails the test if any fired (no spec did this before).
 *  - SIGNAL-BASED WAITS instead of `waitForTimeout` sleeps: `backend.waitForLog`
 *    (e.g. "Dask cluster ready") and `backend.waitForMessage` (parses the
 *    `PLOTAPP:` JSON line protocol, e.g. `nav_drag_result`).
 *  - canvas-pixel helpers (`countColorPixels`, `waitForNonBlackCanvas`) lifted
 *    from visual.spec.ts / vi_lazy.spec.ts / vector_om_lazy.spec.ts.
 *  - NEVER FAIL BLIND: SPYDE_LOG_LEVEL defaults to WARNING (backend
 *    warnings/errors tee to the captured stderr), and an app/window that dies
 *    mid-test immediately console.errors the exit code + the last ~60 backend
 *    log lines (`backend.tail()`), so "browser has been closed" is always
 *    adjacent to the backend's last words. `app.close()` also attaches the
 *    tail to the test report.
 */
const { _electron: electron } = require('@playwright/test')
const { join } = require('path')
const { mkdtempSync, mkdirSync, writeFileSync } = require('fs')
const { tmpdir } = require('os')

/** A scratch ~/.spyde with the welcome tour already dismissed.
 *
 * On a machine that has never RUN SpyDE — i.e. every CI runner — settings.json
 * is absent, `tutorial_seen` is unset, and FirstRunGate auto-opens the welcome
 * tour, while on any dev box the real ~/.spyde has tutorial_seen persisted from
 * actual use. That difference alone made specs pass locally and fail on CI.
 *
 * The tour overlay no longer SWALLOWS pointer events (it is `pointerEvents:
 * none` everywhere except its callout bubble — see Tour.tsx), so the old
 * "<div> from <div data-testid=tour-overlay> subtree intercepts pointer events"
 * failure is gone. The isolation still matters: the bubble itself is a real
 * interactive region and can sit over whatever a spec wants to click, and an
 * auto-loaded tutorial dataset would add subwindows nobody asked for.
 *
 * SPYDE_SETTINGS_DIR redirects only settings.json, never Electron's own
 * profile (Chromium refuses to launch without a real one — see the note in
 * first_run.spec.ts). A fresh dir per launch also means no spec can leak a
 * persisted setting into the next.
 */
function _seenSettingsDir() {
  const dir = join(mkdtempSync(join(tmpdir(), 'spyde-e2e-')), '.spyde')
  mkdirSync(dir, { recursive: true })
  writeFileSync(join(dir, 'settings.json'),
                JSON.stringify({ tutorial_seen: true }))
  return dir
}

/**
 * Launch the app. Returns { app, page, backend, jsErrors, assertNoJsErrors }.
 * @param {{dask?: boolean, env?: Record<string,string>, args?: string[], userDataDir?: string}} opts
 *   dask=false (default) → SPYDE_NO_DASK=1 (renderer-only / eager, fast).
 *   dask=true            → real LocalCluster + client.
 *   args        → extra command-line arguments, e.g. a file to open at launch.
 *   userDataDir → a profile of the spec's choosing, for a spec that launches a
 *     second process against the same app (open_with.spec.ts).
 *   env.SPYDE_SETTINGS_DIR → pass your own to opt OUT of the tour suppression
 *     above (first_run.spec.ts does exactly this to get a genuine first launch).
 */
async function launchApp(opts = {}) {
  const { dask = false, env = {}, args = [], userDataDir } = opts
  const app = await electron.launch({
    // Resolve Electron from THIS app's tree, not Playwright's. Without an
    // explicit path, playwright-core does a bare require('electron/index.js')
    // from its own bundle — in the npm-workspace layout that walks up to the
    // ROOT node_modules, where an auto-installed peer once put electron 43
    // while the app ships 34: every e2e silently ran the wrong Electron
    // (newer Chromium → different stderr log format defeating the
    // backendErrorLines noise filter, different iframe hit-testing breaking
    // caret clicks). Resolving from __dirname pins the binary the app
    // actually declares in electron/package.json.
    executablePath: require(require.resolve('electron/index.js', { paths: [__dirname] })),
    args: [
      join(__dirname, '..', 'out', 'main', 'index.js'),
      // ISOLATE Chromium's profile per launch.
      //
      // Electron defaults to ~/Library/Application Support/spyde-electron (or
      // the platform equivalent), which is the SAME profile a developer's
      // `npm run dev` app uses. Chromium takes a singleton lock on it, so a
      // test launched while the dev app is open does not fail with an error —
      // it HANGS, and Playwright reports `electron.launch: Timeout` with no
      // hint that another instance owns the directory. Three dev windows open
      // at once made every spec in this suite look broken.
      //
      // SPYDE_SETTINGS_DIR below only redirects settings.json; this is the
      // Chromium profile, which is a separate thing and has to be a real
      // directory (Chromium refuses to launch without one).
      `--user-data-dir=${userDataDir ?? mkdtempSync(join(tmpdir(), 'spyde-e2e-profile-'))}`,
      ...args,
    ],
    env: {
      ...process.env,
      ...(dask ? {} : { SPYDE_NO_DASK: '1' }),
      // Only mint a scratch dir if the spec didn't bring its own — otherwise
      // every first_run launch would also leave an unused one behind.
      ...(env.SPYDE_SETTINGS_DIR ? {} : { SPYDE_SETTINGS_DIR: _seenSettingsDir() }),
      // Backend WARNINGS/ERRORS must reach the stderr this harness captures.
      // Setting SPYDE_LOG_LEVEL makes the backend tee logging to stderr
      // (app.py); without it, errors travel only the PLOTAPP stdout protocol
      // the main process consumes — so a backend that dies mid-test dies
      // SILENTLY ("browser has been closed" with no cause in the CI log).
      // Default WARNING when neither the spec nor the shell set a level; specs
      // that wait on INFO/DEBUG log lines already pass their own.
      ...(env.SPYDE_LOG_LEVEL || process.env.SPYDE_LOG_LEVEL
        ? {} : { SPYDE_LOG_LEVEL: 'WARNING' }),
      // Never hand a path to the desktop from a test. On a headless runner
      // xdg-open has no file manager to reach and leaves the app unable to
      // exit — examples_menu's afterAll timed out for 120s on app.close().
      // See the open-path handler in src/main/index.ts.
      SPYDE_NO_SHELL_OPEN: '1',
      ...env,
    },
  })

  const backend = createBackend(app)

  // ---- never fail blind ----------------------------------------------------
  // When the app dies mid-test, Playwright reports only "Target page, context
  // or browser has been closed" — the WHY (a backend traceback, an OOM kill)
  // never reaches the CI log. Dump the backend's last words next to it.
  //
  // Best-effort handle on the current test: specs call launchApp() inside the
  // test body, so test.info() resolves there (null outside a test).
  let testInfo = null
  try { testInfo = require('@playwright/test').test.info() } catch { /* not in a test */ }
  let expectedClose = false
  app.process().on('exit', (code, signal) => {
    if (expectedClose) return
    console.error(
      `\n[harness] Electron process exited MID-TEST (code=${code}, signal=${signal}).` +
      ` Backend log tail:\n${backend.tail()}\n`)
  })
  // Wrap app.close() so (a) the exit listener above stays quiet for the
  // spec's own finally-block close, and (b) the backend log tail is attached
  // to the test (visible in the CI report for any failure).
  const origClose = app.close.bind(app)
  app.close = async () => {
    expectedClose = true
    if (testInfo) {
      try {
        await testInfo.attach('backend-log-tail',
          { body: backend.tail(), contentType: 'text/plain' })
      } catch { /* attaching after teardown — best-effort only */ }
    }
    return origClose()
  }

  const page = await app.firstWindow()
  await page.waitForLoadState('domcontentloaded')
  // A window that closes without the process dying (a renderer crash) hits
  // neither listener above — cover it too.
  page.on('close', () => {
    if (expectedClose) return
    console.error(
      `\n[harness] app window closed MID-TEST. Backend log tail:\n${backend.tail()}\n`)
  })

  // Capture renderer errors from the FIRST paint, not after the mount wait
  // below. A module-level throw (a bad import, a TDZ reference) means React
  // never mounts, so `mdi-area` never appears and the only symptom is an opaque
  // 30 s selector timeout with the actual stack trapped in a console nobody
  // reads. These listeners are attached before the wait so the error is
  // reported INSTEAD of the timeout.
  const bootErrors = []
  page.on('pageerror', (err) => bootErrors.push(`pageerror: ${err.message}\n${err.stack ?? ''}`))
  page.on('console', (msg) => {
    if (msg.type() === 'error') bootErrors.push(`console.error: ${msg.text()}`)
  })

  // The renderer must have mounted (window.electron + IPC wired) before we fire
  // any action, and the Python backend must be ready to receive it. Without this
  // an action sent too early is silently dropped (no window ever opens).
  try {
    await page.waitForSelector('[data-testid="mdi-area"]', { timeout: 30_000 })
  } catch (e) {
    if (bootErrors.length) {
      throw new Error(
        'The renderer never mounted. Errors from the page:\n\n'
        + bootErrors.slice(0, 5).join('\n\n'))
    }
    throw e
  }
  await backend.waitForLog('[spyde backend] ready', 60_000).catch(() => {})
  if (dask) await backend.waitForDask(60_000).catch(() => {})

  // ---- renderer JS-error capture -------------------------------------------
  const jsErrors = []
  page.on('pageerror', (err) => { jsErrors.push(`pageerror: ${err.message}`) })
  page.on('console', (msg) => {
    if (msg.type() === 'error') {
      const t = msg.text()
      // Ignore benign network 404s for optional media (docs screenshots) etc.
      if (/Failed to load resource/.test(t)) return
      jsErrors.push(`console.error: ${t}`)
    }
  })
  const assertNoJsErrors = () => {
    if (jsErrors.length) {
      throw new Error(
        `Renderer JS errors detected (${jsErrors.length}):\n` +
        jsErrors.map((e) => '  - ' + e).join('\n'),
      )
    }
  }

  return { app, page, backend, jsErrors, assertNoJsErrors }
}

/**
 * Wraps the backend subprocess stdout/stderr: lets specs await a log substring
 * or a PLOTAPP JSON message instead of polling with sleeps.
 */
function createBackend(app) {
  const logBuffer = []          // recent raw lines (for waitForLog latecomers)
  const messages = []           // parsed PLOTAPP objects
  const logWaiters = []         // {needle, resolve}
  const msgWaiters = []         // {type, resolve}

  const grab = (d) => {
    const s = String(d)
    for (const ln of s.split('\n')) {
      if (!ln) continue
      logBuffer.push(ln)
      if (logBuffer.length > 2000) logBuffer.shift()
      for (let i = logWaiters.length - 1; i >= 0; i--) {
        if (ln.includes(logWaiters[i].needle)) {
          logWaiters[i].resolve(ln)
          logWaiters.splice(i, 1)
        }
      }
      const j = ln.indexOf('PLOTAPP:')
      if (j >= 0) {
        try {
          const obj = JSON.parse(ln.slice(j + 'PLOTAPP:'.length))
          messages.push(obj)
          for (let i = msgWaiters.length - 1; i >= 0; i--) {
            if (msgWaiters[i].type === obj.type) {
              msgWaiters[i].resolve(obj)
              msgWaiters.splice(i, 1)
            }
          }
        } catch { /* not JSON */ }
      }
    }
  }
  app.process().stdout?.on('data', grab)
  app.process().stderr?.on('data', grab)

  return {
    /** Resolve once a log line containing `needle` is seen (past OR future). */
    waitForLog(needle, timeout = 60_000) {
      if (logBuffer.some((l) => l.includes(needle))) return Promise.resolve()
      return new Promise((resolve, reject) => {
        const w = { needle, resolve }
        logWaiters.push(w)
        setTimeout(() => {
          const k = logWaiters.indexOf(w)
          if (k >= 0) logWaiters.splice(k, 1)
          reject(new Error(`waitForLog timed out waiting for "${needle}"`))
        }, timeout)
      })
    },
    /** Resolve with the next PLOTAPP message of `type` (or one already seen). */
    waitForMessage(type, timeout = 60_000) {
      const seen = messages.find((m) => m.type === type)
      if (seen) return Promise.resolve(seen)
      return new Promise((resolve, reject) => {
        const w = { type, resolve }
        msgWaiters.push(w)
        setTimeout(() => {
          const k = msgWaiters.indexOf(w)
          if (k >= 0) msgWaiters.splice(k, 1)
          reject(new Error(`waitForMessage timed out waiting for "${type}"`))
        }, timeout)
      })
    },
    /**
     * Wait for the Dask cluster to be ready (real-data runs). The backend's
     * "Dask cluster ready" is a PLOTAPP status message (consumed by the main
     * process's readline, so it never reaches Electron stdout), but the main
     * process ECHOES the companion `dask_ready` lifecycle message to stdout as
     * `[spyde backend] dask_ready:` — match that.
     */
    waitForDask(timeout = 60_000) {
      return this.waitForLog('dask_ready', timeout)
    },
    /** The last `n` captured backend stdout+stderr lines, newline-joined —
     *  what launchApp dumps when the app dies mid-test. */
    tail(n = 60) { return logBuffer.slice(-n).join('\n') },
    get logBuffer() { return logBuffer },
    get messages() { return messages },
  }
}

/** Fire a test-only backend action via the renderer IPC bridge. */
async function backendAction(page, action, payload = {}) {
  await page.evaluate(
    ({ a, p }) => window.electron.action(a, p),
    { a: action, p: payload },
  )
}

/** Wait until at least `n` subwindows exist (result windows opening). */
async function waitForSubwindowCount(page, n, timeout = 60_000) {
  await page.waitForFunction(
    (count) => document.querySelectorAll('[data-testid="subwindow"]').length >= count,
    n,
    { timeout },
  )
}

/**
 * Wait for the vector actions to unlock — the REAL "diffraction_vectors
 * attached" signal. While find-vectors is still filling its result window the
 * tree is locked and the vector buttons are shown DISABLED; they become
 * clickable only when it finalizes, attaches the vectors and re-sends the
 * toolbar. So wait for an ENABLED button, never mere presence. (Do NOT wait on
 * the "Found N diffraction vectors" status — it travels the PLOTAPP stdout
 * protocol, invisible to the harness log buffer.)
 */
async function waitForVectorActions(page, timeout = 60_000) {
  await page.waitForFunction(
    () => document.querySelectorAll(
      '[data-testid="action-btn-Strain Mapping"]:not([disabled])').length > 0,
    undefined, { timeout },
  )
}

/**
 * Load the bundled synthetic Find-Vectors RESULT tree (test-only backend
 * action `load_test_vectors`): a 6×6 four-spot dataset run through Find
 * Diffraction Vectors, vectors attached, vector actions unlocked. THE fast
 * path (seconds, works under SPYDE_NO_DASK) for anything downstream of
 * vectors — Strain / Vector VI / Vector OM specs should start here instead of
 * paying the multi-minute distributed batch.
 */
async function loadTestVectors(page, timeout = 60_000) {
  // backend-ready can land slightly before the stdin pump is live; settle
  // first so the action isn't dropped (same pattern the lazy specs use).
  await page.waitForTimeout(1500)
  await backendAction(page, 'load_test_vectors')
  await waitForSubwindowCount(page, 4, timeout)
  await waitForVectorActions(page, timeout)
}

/**
 * Log a dask scheduler/worker snapshot to the backend log at WARNING
 * ([dask-state] lines in ctx.backend.logBuffer): task-state histogram,
 * per-worker load, call stacks of executing tasks. Fire this whenever a
 * compute "looks stuck" before giving up — its output localizes the stall
 * (submission vs scheduling vs worker-side execution).
 */
async function dumpDaskState(page, settleMs = 2_000) {
  await backendAction(page, 'dump_dask_state')
  await page.waitForTimeout(settleMs)
}

/**
 * Count canvas pixels matching a colour across frames. kind:
 *  'bright' (any non-black), 'red' (#ff3030 markers), 'green' (#30ff60 matched
 *  template). The green test requires a non-trivial BLUE channel (b in ~60..160)
 *  so it matches the overlay's #30ff60 (48,255,96) but NOT the navigator's pure
 *  green crosshair (~0,255,0) — that crosshair was a false positive.
 *
 * Frames whose URL/name suggests the navigator are skipped for marker colours,
 * so a green count reflects the DIFFRACTION-pattern overlay, not the navigator.
 */
async function countColorPixels(page, kind) {
  let total = 0
  for (const frame of page.frames()) {
    try {
      total += await frame.evaluate((k) => {
        let n = 0
        for (const c of Array.from(document.querySelectorAll('canvas'))) {
          const ctx = c.getContext('2d')
          if (!ctx || !c.width || !c.height) continue
          const d = ctx.getImageData(0, 0, c.width, c.height).data
          for (let p = 0; p < d.length; p += 4) {
            const r = d[p], g = d[p + 1], b = d[p + 2]
            if (k === 'bright' && (r > 30 || g > 30 || b > 30)) n++
            if (k === 'red' && r > 120 && g < 90 && b < 90) n++
            // #30ff60: green high, red low-ish, blue PRESENT (≈96). The blue band
            // rejects the navigator's pure-green crosshair (blue≈0).
            if (k === 'green' && g > 150 && r < 130 && b > 50 && b < 170) n++
            // #30d0ff, the second crystal's spots: blue full, green high, red
            // low. An IPF key has cyans too, so compare counts, not presence.
            if (k === 'cyan' && b > 220 && g > 170 && g < 235 && r < 90) n++
          }
        }
        return n
      }, kind)
    } catch { /* detached frame */ }
  }
  return total
}

/**
 * The crosshair's centre inside a navigator window's figure iframe, in CSS px
 * RELATIVE TO THAT IFRAME (add the iframe's bounding box to get page coords).
 * Returns null when no crosshair is on screen.
 *
 * Found by locating the pure-green guide lines the widget overlay draws — the
 * column and the row carrying the most green pixels intersect at the centre.
 * (Pure green, blue≈0: the same signature `countColorPixels` deliberately
 * EXCLUDES from its '#30ff60' marker count.)
 *
 * **Use this to drive a navigator — do not press at an arbitrary point.** An
 * anyplotlib crosshair is grabbed, not clicked to: the hit-test only matches
 * within a few px of the centre, and the drag then moves it by the pointer
 * DELTA. A press anywhere else does nothing at all, silently — which is how a
 * spec can "pass" a navigate-and-observe assertion while the navigator never
 * moved and the picture only changed for unrelated reasons.
 *
 * Also returns the guide lines' own EXTENT (`x0,x1,y0,y1`, same iframe-relative
 * CSS px, right/bottom exclusive): the crosshair spans the drawn image exactly,
 * so that rectangle IS the navigator image's on-screen rect and
 * `(x1-x0)/navWidth` is its px per nav column. That is the only honest way for
 * a spec to convert a nav-index
 * target into a pointer delta — the alternative, writing the widget from the
 * backend and grabbing where it lands, desynchronises the renderer's own widget
 * state and the press silently misses (see `_test_aim_ready_position`).
 */
async function crosshairAt(win) {
  const ifel = await win.locator('iframe').first().elementHandle()
  if (!ifel) return null
  const frame = await ifel.contentFrame()
  if (!frame) return null
  return frame.evaluate(() => {
    let best = null
    for (const c of Array.from(document.querySelectorAll('canvas'))) {
      const g = c.getContext('2d')
      if (!g || !c.width || !c.height) continue
      const d = g.getImageData(0, 0, c.width, c.height).data
      const cols = new Int32Array(c.width), rows = new Int32Array(c.height)
      let total = 0
      for (let y = 0; y < c.height; y++) {
        for (let x = 0; x < c.width; x++) {
          const p = (y * c.width + x) * 4
          const r = d[p], gr = d[p + 1], b = d[p + 2], a = d[p + 3]
          if (a > 40 && gr > 110 && gr > r + 45 && gr > b + 45) {
            cols[x]++; rows[y]++; total++
          }
        }
      }
      if (!total || (best && total <= best.green)) continue
      let bx = 0, by = 0
      for (let x = 1; x < c.width; x++) if (cols[x] > cols[bx]) bx = x
      for (let y = 1; y < c.height; y++) if (rows[y] > rows[by]) by = y
      // The lines' full extent = the drawn image rect (see the doc note).
      let gx0 = -1, gx1 = -1, gy0 = -1, gy1 = -1
      for (let x = 0; x < c.width; x++) if (cols[x]) { if (gx0 < 0) gx0 = x; gx1 = x }
      for (let y = 0; y < c.height; y++) if (rows[y]) { if (gy0 < 0) gy0 = y; gy1 = y }
      // Canvas backing store px → CSS px (devicePixelRatio makes them differ).
      const rect = c.getBoundingClientRect()
      const sx = rect.width / c.width, sy = rect.height / c.height
      best = {
        x: rect.left + (bx + 0.5) * sx,
        y: rect.top + (by + 0.5) * sy,
        green: total,
        x0: rect.left + gx0 * sx, x1: rect.left + (gx1 + 1) * sx,
        y0: rect.top + gy0 * sy, y1: rect.top + (gy1 + 1) * sy,
      }
    }
    return best
  })
}

/**
 * Grab the crosshair in navigator window *win* and walk it, calling
 * `onStep(i)` after each move has had `settleMs` to paint. `dx`/`dy` are the
 * per-step offsets in page px.
 *
 * `seekDx`/`seekDy` are an optional FIRST move made inside the same pointer-down,
 * before the stepped walk, for a spec that must start the walk somewhere other
 * than where the crosshair happens to sit. Doing it as part of the drag — rather
 * than parking the crosshair from the backend first — is deliberate: the grab
 * must hit-test against the renderer's own widget state, and a backend-side
 * widget write is not guaranteed to be that state (a press on the redrawn
 * crosshair delivered no pointer event at all; see `_test_aim_ready_position`).
 *
 * Returns `{ start, end, moved }` (iframe-relative positions + the distance the
 * crosshair actually travelled) so the caller can ASSERT it moved — without
 * that guard a navigate-and-observe spec cannot tell a working navigator from a
 * press that missed.
 */
async function dragCrosshair(page, win, { dx = -26, dy = 0, steps = 5,
                                          seekDx = 0, seekDy = 0,
                                          settleMs = 450, onStep } = {}) {
  const box = await win.locator('iframe').first().boundingBox()
  const start = await crosshairAt(win)
  if (!box || !start) return { start: null, end: null, moved: 0 }
  const gx = box.x + start.x + seekDx, gy = box.y + start.y + seekDy
  await page.mouse.move(box.x + start.x, box.y + start.y)
  await page.mouse.down()
  if (seekDx || seekDy) {
    await page.mouse.move(gx, gy, { steps: 6 })
    await page.waitForTimeout(settleMs)
  }
  for (let i = 1; i <= steps; i++) {
    await page.mouse.move(gx + dx * i, gy + dy * i, { steps: 3 })
    await page.waitForTimeout(settleMs)
    if (onStep) await onStep(i)
  }
  await page.mouse.up()
  await page.waitForTimeout(400)
  const end = await crosshairAt(win)
  const moved = end ? Math.hypot(end.x - start.x, end.y - start.y) : 0
  return { start, end, moved }
}

/**
 * Window pickers. The breadcrumb Pill replaced the old "<name> Navigator"
 * title text with an S-/N- kind-prefix chip, so `filter({ hasText:
 * 'Navigator' })` no longer distinguishes windows — select by prefix instead.
 * Windows without a breadcrumb (bare figure windows, e.g. strain) match
 * neither; pick those by their plain title text.
 */
function sigWindow(page) {
  return page.getByTestId('subwindow')
    .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^S-/ }) })
    .first()
}

function navWindow(page) {
  return page.getByTestId('subwindow')
    .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^N-/ }) })
    .first()
}

function navWindows(page) {
  return page.getByTestId('subwindow')
    .filter({ has: page.getByTestId('window-breadcrumb').filter({ hasText: /^N-/ }) })
}

/**
 * REAL backend error lines from the log buffer — the "no errors surfaced"
 * audit several specs end with. Matches Python ERROR/Traceback lines but
 * excludes known-benign noise:
 *  - the Electron dev-mode CSP "Security Warning" (tagged RENDERER-ERROR),
 *  - Chromium's willReadFrequently canvas perf hint (our own pixel probes),
 *  - CHROMIUM PROCESS stderr in `[pid:date:ERROR:file.cc(line)]` format —
 *    on headless Linux CI this fires constantly (bus.cc dbus failures,
 *    viz_main_impl.cc "Exiting GPU process", command_buffer_proxy_impl.cc)
 *    and is infrastructure noise, not a SpyDE error. Python backend lines
 *    never match that shape, so real errors still fail the audit.
 *  - NO USABLE WebGPU ADAPTER, in either wording. Chromium emits this from the
 *    figure iframe on every hosted CI runner under xvfb. anyplotlib falls back
 *    to Canvas2D and the render is still correct (the GPU render math is
 *    covered separately in anyplotlib's own --enable-unsafe-webgpu suite), so
 *    it is benign here. A real backend error is a Python traceback, never this
 *    renderer line. The wording is version-dependent and has already changed
 *    once: Chromium 132 said "Failed to create WebGPU Context Provider",
 *    Chromium 152 says "No available adapters". Match BOTH — an Electron bump
 *    must not turn a missing GPU back into a fake backend error, which is
 *    exactly how the 34 -> 44 upgrade first reddened these audits.
 */
function backendErrorLines(backendOrLines) {
  // Accepts the backend or a plain array of lines, so a spec holding its own
  // snapshot can still use THIS filter instead of copying it. ipf_perf kept a
  // copy and it went stale exactly as you would expect: it knew only the old
  // `bus.cc(406)` shape and the old WebGPU wording, so the Electron 44 bump
  // turned dbus noise back into "backend errors during IPF render".
  const lines = Array.isArray(backendOrLines)
    ? backendOrLines
    : backendOrLines.logBuffer
  return lines.filter((l) =>
    /ERROR|Traceback/i.test(l)
    && !/Security Warning|Content.Security.Policy|Content Security/i.test(l)
    && !/willReadFrequently/i.test(l)
    && !/Failed to create WebGPU Context Provider|No available adapters/i.test(l)
    // Both Chromium stderr shapes: older `bus.cc(405)` and the newer
    // full-path colon form `dbus/bus.cc:405]` (format changed upstream, so an
    // Electron bump must not silently turn infrastructure noise back into
    // "backend errors").
    && !/:(ERROR|FATAL):[a-z_0-9/]+\.(cc|mm)[(:]\d+[)\]]/.test(l)
    // A CANCELLED compute, reported by the scheduler at ERROR. Any spec that
    // supersedes a whole-scan pass mid-flight (drag a virtual detector, drag
    // the DPC beam region) produces one per superseded pass: the client is
    // still gathering the result of a graph whose keys the scheduler has just
    // forgotten. It is the cancellation WORKING — the alternative, letting the
    // pass run to the end, is the bug. Deliberately narrow: only the gather of
    // a key in a released state, so a genuine worker loss still fails the spec.
    && !/Couldn't gather keys.*'(forgotten|cancelled|released)'/.test(l))
}

/**
 * Bring `win` to the front, the way a user does without thinking about it.
 *
 * MDI windows overlap, and a window opened later sits ABOVE an earlier one --
 * over its toolbar, its open caret and its view chips. That is deliberate:
 * a result window should come to the front. A person then clicks the window
 * they want and carries on, so the covering never registers as a problem. A
 * spec has no such reflex; it keeps clicking a point that is now behind
 * another window until it times out, reporting "<iframe ...> intercepts
 * pointer events".
 *
 * Call this before driving a window whose chrome another window may have
 * covered. It is idempotent -- raising the top window changes nothing -- so it
 * is safe to add defensively.
 *
 * It does NOT close an open caret: FloatingToolbar's outside-click handler
 * returns early for WIZARD_ACTIONS, and for every caret it ignores clicks
 * landing inside its own window.
 */
async function raiseWindow(win) {
  // DISPATCH rather than click. A real click has to win hit-testing, and the
  // whole reason we are raising is that something is on top — including,
  // sometimes, the titlebar itself, which left the raise timing out with the
  // very "iframe ... intercepts pointer events" it was added to avoid.
  // SubWindow raises on mousedown on its root (`onMouseDown={() => onFocus(id)}`),
  // so dispatching there fires the same handler whatever is above it.
  //
  // This is a SETUP step, not the thing under test: whatever the spec does
  // next is still a real, hit-tested click, so nothing is being papered over.
  await win.dispatchEvent('mousedown')
  return win
}

/**
 * Raise whichever window OWNS `testid` — an open caret, a view chip, a toolbar
 * button. Saves each spec from re-deriving its own window locator, and is a
 * no-op when nothing matches, so it never turns a missing element into a
 * confusing failure somewhere else.
 */
async function raiseWindowOwning(page, testid) {
  const win = page.getByTestId('subwindow')
    .filter({ has: page.getByTestId(testid) }).first()
  if (await win.count()) await raiseWindow(win)
}

/**
 * A safe point to GRAB the titlebar for a WINDOW-MOVE drag. The breadcrumb
 * pill (left side) is an HTML5 drag SOURCE that stops pointerdown — grabbing
 * it starts a DnD payload drag, NOT a window move. The window controls
 * (minimize/maximize/close, ~90px) own the right edge. Return a point in the
 * empty strip between the two.
 */
async function titlebarGrabPoint(win) {
  const bar = win.getByTestId('subwindow-titlebar')
  const bb = await bar.boundingBox()
  if (!bb) throw new Error('titlebar has no bounding box')
  let x = bb.x + bb.width / 2
  const pill = win.getByTestId('window-breadcrumb')
  if (await pill.count()) {
    const pb = await pill.first().boundingBox()
    if (pb) x = pb.x + pb.width + 20
  }
  x = Math.min(x, bb.x + bb.width - 110)
  return { x, y: bb.y + bb.height / 2 }
}

module.exports = {
  launchApp,
  backendAction,
  waitForSubwindowCount,
  waitForVectorActions,
  loadTestVectors,
  dumpDaskState,
  countColorPixels,
  crosshairAt,
  dragCrosshair,
  sigWindow,
  navWindow,
  navWindows,
  titlebarGrabPoint,
  raiseWindow,
  raiseWindowOwning,
  backendErrorLines,
}
