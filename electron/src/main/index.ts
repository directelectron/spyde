/**
 * index.ts — Electron main process for SpyDE.
 */
import {
  app, BrowserWindow, dialog, ipcMain, Menu, shell, nativeTheme, net, protocol,
  clipboard, ClipboardItem, nativeImage, powerMonitor,
} from 'electron'
import { join, basename, dirname, resolve } from 'path'
import { pathToFileURL } from 'url'
import { tmpdir } from 'os'
import { existsSync, realpathSync, statSync, writeFileSync, rmSync, appendFileSync } from 'fs'
import { writeFile } from 'fs/promises'
import { execFile } from 'child_process'
import {
  configureShell,
  startBackend, sendAction, sendFigureEvent, sendResize, stopBackend,
  resolvePythonEnv, managedEnvPaths, installTorchPerMachine, readLockedTorchVersion,
  parseUvLine,
  initUpdater, checkForUpdates, downloadUpdate, quitAndInstall,
  readUpdateChannel, setUpdateChannel, getLastUpdateStatus, updatesSupported,
  initErrorReporting, reportingConfigured, recordProblem, submitReport,
  collectDiagnostics, registerScreenRecorder,
} from '@de/shell-main'
import { LaunchFileQueue, filePathsFromArgv } from './launchFiles'

// Tell the shell who we are. MUST run before any other @de/shell-main call:
// the IPC channel prefix, settings paths, the `python -m <module>` spawn and the
// packaged-app env var all read from this, and they throw rather than guess.
// Renderer-facing channel names stay `spyde:*`, so this is a pure lift with no
// protocol change.
configureShell({
  appId: 'spyde',
  appName: 'SpyDE',
  pythonModule: 'spyde',
  pythonDist: 'spyde',
})

/** Baked in at build time by electron.vite.config.ts — '' when unconfigured. */
declare const SENTRY_DSN: string

let win: BrowserWindow | null = null

// ── Global crash backstop ─────────────────────────────────────────────────────
//
// A stray rejection or thrown error anywhere in the main process (e.g. the
// updater's quitAndInstall handoff, a late autoUpdater event, some IPC path)
// must NOT silently kill the whole app with no trace. Log it to stderr (the same
// channel the rest of main uses), and — if a window is up — surface a
// non-blocking status line so the user knows something hiccuped rather than the
// window just vanishing. We deliberately do NOT force-exit here: keeping the app
// alive for a non-fatal rejection is the whole point. A genuinely fatal state
// (e.g. a corrupt V8 heap) will still take the process down on its own; we've at
// least written the reason first.
function surfaceMainProcessCrash(kind: string, err: unknown): void {
  const detail = (err as Error)?.stack ?? (err as Error)?.message ?? String(err)
  process.stderr.write(`[spyde main] ${kind}: ${detail}\n`)
  // Keep it for a problem report the user may write later. Recording is local
  // and unconditional; nothing is sent unless they open Help -> Report a
  // Problem and press Send.
  recordProblem(kind, detail)
  try {
    if (win && !win.isDestroyed() && !win.webContents.isDestroyed()) {
      win.webContents.send('spyde:message', {
        type: 'error',
        text: `Unexpected background error (${kind}) — the app is still running.`,
        details: detail,
      })
    }
  } catch { /* never let the crash handler itself throw */ }
}

process.on('uncaughtException', (err) => surfaceMainProcessCrash('uncaughtException', err))
process.on('unhandledRejection', (reason) => surfaceMainProcessCrash('unhandledRejection', reason))

// ── Files the OS asks us to open ──────────────────────────────────────────────
//
// Double-click / "Open with" / `SpyDE <file>`. Every path waits in this queue
// until the backend is ready, then goes through openDatasets — the File → Open
// route — so an unsupported or missing file gets the backend's usual error.
const launchFiles = new LaunchFileQueue()

function openDatasets(paths: readonly string[]): void {
  for (const path of paths) sendAction('open_file', { path })
}

function launchArgvFiles(argv: readonly string[], cwd: string): string[] {
  return filePathsFromArgv(argv, { defaultApp: !!process.defaultApp, cwd })
}

// One SpyDE per user: a second launch (double-clicking another file while SpyDE
// is open) hands its files to the running app and exits. Only an installed app
// takes the lock. Chromium keys it on the profile directory, and every dev
// checkout shares one (`npm run dev` in two clones would quietly merge into the
// first), so dev and the e2e suite run without it unless SPYDE_SINGLE_INSTANCE=1
// asks for it — which is how the second-instance spec tests it, on a profile of
// its own.
const takesSingleInstanceLock =
  app.isPackaged || process.env.SPYDE_SINGLE_INSTANCE === '1'
const isPrimaryInstance = !takesSingleInstanceLock || app.requestSingleInstanceLock(
  // The second process resolves its own relative paths against its own working
  // directory; the running app only ever sees absolute ones.
  { paths: launchArgvFiles(process.argv, process.cwd()) },
)
if (!isPrimaryInstance) {
  // The files went over with the lock request and nothing has been created
  // yet, so exit outright rather than through a quit that waits on startup.
  app.exit(0)
} else {
  launchFiles.add(launchArgvFiles(process.argv, process.cwd()))

  app.on('second-instance', (_event, argv, workingDirectory, additionalData) => {
    const forwarded = (additionalData as { paths?: unknown } | null)?.paths
    launchFiles.add(Array.isArray(forwarded)
      ? forwarded.filter((p): p is string => typeof p === 'string')
      : launchArgvFiles(argv, workingDirectory))
    if (win && !win.isDestroyed()) {
      if (win.isMinimized()) win.restore()
      win.focus()
    }
  })

  // macOS delivers files as events, the first of them before 'ready' when the
  // file is what launched the app — hence registering at module load.
  app.on('open-file', (event, path) => {
    event.preventDefault()
    launchFiles.add([path])
  })
}

// Concurrency guards for anything that writes into the managed Python env:
// the first-run `uv sync` (envSetupInProgress, set around resolvePythonEnv in
// whenReady) and the GPU-triage "Fix PyTorch install" (torchFixInProgress).
// gpu:fix-torch refuses to run while either is set — two uv processes mutating
// one venv concurrently would corrupt it.
let envSetupInProgress = false
let torchFixInProgress = false

// ── Figure protocol ───────────────────────────────────────────────────────────
//
// Figures are anyplotlib-generated HTML written to the OS temp dir and shown in
// iframes. They used to load via raw `file://` URLs, which required app-wide
// `webSecurity: false` (it disables same-origin policy EVERYWHERE, not just for
// figures). Instead we serve them through a dedicated, locked-down custom scheme
// (`spyde-fig://`) so `webSecurity` can stay at its secure default (true).
//
// The scheme is registered as a STANDARD + SECURE + fetch-capable origin so the
// figure page (origin `spyde-fig://figures`) can dynamic-`import()` its sibling
// JS bundle under the SAME origin (cross-scheme module import from a secure page
// to `file://` is blocked by web security — which is the whole point).
const FIG_SCHEME = 'spyde-fig'
const FIG_HOST = 'figures'
const ICON_HOST = 'icons'
// Only ever serve the two kinds of files SpyDE itself writes to tmp; anything
// else (path traversal, arbitrary reads) is refused.
const FIG_NAME_RE = /^spyde_(?:fig_[\w.-]+\.html|figure_esm_[0-9a-f]+\.js)$/
// Toolbar icons are package assets (absolute paths from the Python backend's
// resolve_icon_path). With webSecurity enabled the renderer's http://localhost
// (dev) origin can't load file:// <img> subresources, so icons are served via
// this scheme instead. Guard: the resolved real path must be an .svg/.png that
// lives under a ".../spyde/.../icons/" directory — no arbitrary reads.
const ICON_EXT_RE = /\.(svg|png)$/i
const ICON_CONTAINMENT_RE = /[/\\]spyde[/\\](?:.*[/\\])?icons[/\\][^/\\]+$/i

protocol.registerSchemesAsPrivileged([
  { scheme: FIG_SCHEME, privileges: { standard: true, secure: true, supportFetchAPI: true } },
])

/** Map a `spyde-fig://figures/<name>` request to its temp-dir file, with a strict
 *  basename allowlist (no traversal, no arbitrary reads). */
function resolveFigPath(reqUrl: string): string | null {
  let u: URL
  try { u = new URL(reqUrl) } catch { return null }
  if (u.host !== FIG_HOST) return null
  const name = basename(decodeURIComponent(u.pathname))
  if (!FIG_NAME_RE.test(name)) return null
  const full = join(tmpdir(), name)
  // basename() already strips any `..`; double-check the resolved file actually
  // lives directly in tmpdir and exists before serving.
  if (join(tmpdir(), basename(full)) !== full || !existsSync(full)) return null
  return full
}

/** A `spyde-fig://figures/<name>` URL for a temp file basename. */
function figUrl(name: string): string {
  return `${FIG_SCHEME}://${FIG_HOST}/${encodeURIComponent(name)}`
}

/** Map a `spyde-fig://icons/<abs-path>` request to a package icon file. Serves
 *  only an .svg/.png whose REAL path lives under a spyde ".../icons/" directory;
 *  realpath collapses any `..`/symlink before the containment + extension check. */
function resolveIconPath(reqUrl: string): string | null {
  let u: URL
  try { u = new URL(reqUrl) } catch { return null }
  if (u.host !== ICON_HOST) return null
  // pathname is "/<percent-encoded-absolute-path>"; strip the leading slash.
  const raw = decodeURIComponent(u.pathname.replace(/^\//, ''))
  if (!raw || !ICON_EXT_RE.test(raw) || !existsSync(raw)) return null
  let real: string
  try { real = realpathSync(raw) } catch { return null }
  if (!ICON_CONTAINMENT_RE.test(real) || !ICON_EXT_RE.test(real)) return null
  return real
}

// Messages from the Python backend can arrive before the renderer has finished
// loading and registered its ipcRenderer listener. webContents.send() drops
// anything sent before the frame is ready, which silently swallowed the FIRST
// message after a quiet period — e.g. the nav_shape_prompt when opening a file
// (the dialog then only appeared once a LATER load pushed more messages). Buffer
// until the renderer signals ready, then flush in order.
let rendererReady = false
const pendingMessages: Array<Record<string, unknown>> = []

// Figure HTML files written to tmpdir (served via spyde-fig://). Tracked so we
// can remove them on quit — otherwise a long session with many re-rendered
// figures leaves spyde_fig_*.html accumulating in the OS temp dir.
const figTmpFiles = new Set<string>()

function cleanupFigTmpFiles(): void {
  for (const p of figTmpFiles) {
    try { rmSync(p, { force: true }) } catch { /* best-effort temp cleanup */ }
  }
  figTmpFiles.clear()
}

function rendererAlive(): boolean {
  return !!win && !win.isDestroyed() && !win.webContents.isDestroyed()
}

function sendToRenderer(msg: Record<string, unknown>): void {
  if (rendererReady && rendererAlive()) {
    win!.webContents.send('spyde:message', msg)
  } else {
    pendingMessages.push(msg)
  }
}

function flushPendingMessages(): void {
  rendererReady = true
  if (!rendererAlive()) return
  for (const msg of pendingMessages.splice(0)) {
    win!.webContents.send('spyde:message', msg)
  }
}

// ── Window creation ──────────────────────────────────────────────────────────

// App icon (window/taskbar in dev + unpackaged runs; on packaged Win/macOS the
// OS instead shows the icon electron-builder baked into the exe/app bundle at
// build time — see electron-builder.yml's icon: fields — but Linux and dev
// mode both read this BrowserWindow option, so it's still needed here).
// Dev: __dirname is electron/out/main → three levels up is the repo root,
// where the icon lives (spyde/Spyde.png) — same navigation pythonEnv's
// projectRoot uses. Packaged: bundle-python.mjs stages the WHOLE spyde/
// source tree (icons included, only tests/__pycache__ excluded) into
// <app resources>/python/spyde/, so the identical file is right there too.
function resolveAppIcon(): string {
  const packaged = join(process.resourcesPath, 'python', 'spyde', 'Spyde.png')
  if (app.isPackaged && existsSync(packaged)) return packaged
  return join(__dirname, '..', '..', '..', 'spyde', 'Spyde.png')
}

function createWindow(): BrowserWindow {
  win = new BrowserWindow({
    width: 1400,
    height: 900,
    minWidth: 900,
    minHeight: 600,
    icon: resolveAppIcon(),
    // ONE custom dark title bar on every platform (no native bar stacked on top
    // of ours — the Windows "two header bars" bug came from 'hiddenInset', which
    // is macOS-only and left the native Windows frame in place).
    //  - macOS: 'hidden' keeps the traffic-light buttons overlaid top-left.
    //  - Windows/Linux: 'hidden' + titleBarOverlay draws native, DARK-THEMED
    //    min/max/close buttons top-right (OS handles hit-test/snap), so we don't
    //    hand-roll window controls.
    titleBarStyle: 'hidden',
    ...(process.platform !== 'darwin'
      ? { titleBarOverlay: { color: '#181825', symbolColor: '#cdd6f4', height: 38 } }
      : {}),
    backgroundColor: '#11111b',
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      contextIsolation: true,
      nodeIntegration: false,
      // webSecurity stays at its secure default (true). Figures load via the
      // dedicated `spyde-fig://` scheme (registered above), not raw file://, so
      // same-origin policy is NOT disabled app-wide anymore.
    },
  })

  // Help → Record Screen: this window records itself, with no source picker.
  registerScreenRecorder(win)

  // Workspace keys. Caught here rather than in the page because a figure's
  // iframe swallows key events while it has focus; prevented so the page never
  // sees them too.
  win.webContents.on('before-input-event', (event, input) => {
    if (input.type !== 'keyDown' || input.alt) return
    let command: string | null = null
    if (input.control && input.key === 'Tab') command = input.shift ? 'previous' : 'next'
    else if ((input.control || input.meta) && !input.shift && input.key.toLowerCase() === 't') command = 'new'
    if (command === null) return
    event.preventDefault()
    win?.webContents.send('spyde:workspace_command', command)
  })

  // Once the renderer frame has loaded (and its ipcRenderer listener is live),
  // flush any messages the backend emitted during startup. A fresh reload resets
  // the gate so buffered messages aren't sent to a frame that's tearing down.
  win.webContents.on('did-finish-load', flushPendingMessages)

  // Tee renderer + figure-IFRAME console messages to THIS terminal so a JS error
  // (or a [TILEDBG-JS] tile-render log) is visible without opening DevTools and
  // switching frame context. level: 0=verbose 1=info 2=warning 3=error. We surface
  // warnings/errors always, and any message tagged [TILEDBG] so the tile diagnostics
  // come through. `line`/`sourceId` pinpoint where a JS error was thrown.
  //
  // The positional arguments are deprecated in favour of the event object but are
  // still emitted; the shell's own tee (packages/shell-main/src/window.ts) reads
  // whichever shape it is handed, because when this goes wrong it fails SILENTLY —
  // the tee just stops teeing.
  win.webContents.on('console-message', (_e, level, message, line, sourceId) => {
    const isTag = message.includes('[TILEDBG')
    // A genuine JS error is level>=2 AND not one of our own [TILEDBG] warns (which
    // come through at warning/error level depending on Electron version).
    const isErr = level >= 2 && !isTag
    if (!isErr && !isTag) return
    const tag = isErr ? 'RENDERER-ERROR' : 'RENDERER'
    const where = sourceId ? ` (${sourceId}:${line})` : ''
    process.stderr.write(`[spyde ${tag}] ${message}${where}\n`)
  })
  win.webContents.on('did-start-navigation', (_e, _url, isInPlace, isMainFrame) => {
    if (isMainFrame && !isInPlace) rendererReady = false
  })

  if (process.env['ELECTRON_RENDERER_URL']) {
    win.loadURL(process.env['ELECTRON_RENDERER_URL'])
    // DevTools is opt-in (SPYDE_DEVTOOLS=1) — auto-opening it spams the console
    // with harmless Chromium "Autofill.enable" protocol errors.
    if (process.env['SPYDE_DEVTOOLS'] === '1') {
      win.webContents.openDevTools({ mode: 'detach' })
    }
  } else {
    win.loadFile(join(__dirname, '../renderer/index.html'))
  }

  attachLifecycleDiagnostics(win)
  return win
}

/**
 * DIAGNOSTICS ONLY — no behaviour change.
 *
 * Symptom being chased: after closing and reopening the laptop, every plot
 * window is gone from the workspace, but the app still works and you can just
 * re-load the data.
 *
 * Two facts narrow that a long way. The backend is NEVER respawned (see
 * runner.ts: on close it sets `proc = null` and every later sendAction no-ops),
 * so if it had died, loading data afterwards would be impossible — it isn't, so
 * the backend is alive. And the workspace's window list lives ONLY in the
 * renderer's React state (SpyDEContext `windows: Map`), which nothing persists
 * or rebuilds from the backend.
 *
 * So the renderer lost its state while Python kept running. These listeners say
 * WHICH of the two ways that happened:
 *   • the renderer PROCESS was recreated (crash / OOM / GPU-process death on
 *     resume) — `render-process-gone`, or a navigation the app never asked for;
 *   • or it survived and something reset the state, in which case none of these
 *     fire and the answer is in the renderer.
 *
 * `powerMonitor` is here purely to timestamp the suspend/resume boundary so the
 * log reads as a story. Nothing acts on it yet — wiring recovery is the
 * proposal, not this.
 */
/**
 * Runs IN THE PAGE (via executeJavaScript) and reports what the workspace
 * actually looks like. Two questions, one snapshot:
 *
 *   • `bootedAt` / `navType` — `performance.timeOrigin` is when THIS page
 *     booted, and a reload cannot fake it. A boot time near a resume means the
 *     page reloaded and took the React state with it; an old one means the
 *     renderer lived through the sleep.
 *   • `area` / `subwindows` — where the windows actually are. Present but
 *     outside `area` means they were never lost, just stranded off-screen by a
 *     display change; absent means they left React state.
 *
 * This exists because the two are otherwise indistinguishable from the UI. The
 * app's own Log panel cannot answer either: opening it sends `set_log_level`,
 * which makes the BACKEND replay its buffered records — and the backend
 * survives, so the history looks intact after a reload too.
 */
const WORKSPACE_PROBE_JS = `(() => { try {
  const box = (el) => { if (!el) return null
    const r = el.getBoundingClientRect()
    return { x: Math.round(r.x), y: Math.round(r.y),
             w: Math.round(r.width), h: Math.round(r.height) } }
  return {
    bootedAt: new Date(performance.timeOrigin).toISOString(),
    upMinutes: +(performance.now() / 60000).toFixed(2),
    navType: (performance.getEntriesByType('navigation')[0] || {}).type,
    area: box(document.querySelector('[data-testid="mdi-area"]')),
    subwindows: [...document.querySelectorAll('[data-testid="subwindow"]')].map(
      (el) => ({ ...box(el), display: getComputedStyle(el).display })),
    iframes: document.querySelectorAll('iframe').length,
  }
} catch (e) { return { probeError: String(e) } } })()`

/** Writes to lifecycle.log once attachLifecycleDiagnostics has run. */
let lifecycleLog: (what: string, detail?: unknown) => void = () => {}

function attachLifecycleDiagnostics(w: BrowserWindow): void {
  const t = () => new Date().toISOString()
  // Tee to a file as well as the console. The failure happens when it happens —
  // typically with no terminal attached, and never on demand — so evidence that
  // only exists in a dev server's scrollback is evidence that gets lost.
  const logFile = join(app.getPath('userData'), 'lifecycle.log')
  // Appended to across every launch, so cap it. Truncating at startup (rather
  // than rotating) keeps the most recent sessions, which are the ones anyone
  // ever reads back.
  try {
    if (existsSync(logFile) && statSync(logFile).size > 2_000_000) writeFileSync(logFile, '')
  } catch { /* never break on logging */ }
  const log = (what: string, detail?: unknown) => {
    const line = `[spyde lifecycle ${t()}] ${what}` +
                 (detail === undefined ? '' : ' ' + JSON.stringify(detail))
    console.log(line)
    try { appendFileSync(logFile, line + '\n') } catch { /* never break on logging */ }
  }
  log('lifecycle log started', { file: logFile })
  lifecycleLog = log

  /**
   * Snapshot the workspace. Raced against a timeout because a renderer that
   * CANNOT answer is itself a finding — and an un-raced executeJavaScript into
   * a suspended renderer may simply never settle.
   */
  const probe = async (tag: string) => {
    if (w.isDestroyed()) return
    try {
      const result = await Promise.race([
        w.webContents.executeJavaScript(WORKSPACE_PROBE_JS, true),
        new Promise((_r, reject) => setTimeout(() => reject(new Error('timeout')), 5000)),
      ])
      log(`workspace:${tag}`, result)
    } catch (e) {
      log(`workspace:${tag} FAILED`, String(e))
    }
  }

  // Each registered separately: the typings give powerMonitor a per-event
  // overload, so a loop over a union of event names doesn't narrow.
  powerMonitor.on('suspend', () => { log('power:suspend'); void probe('suspend') })
  powerMonitor.on('resume', () => {
    log('power:resume')
    // Three samples: a display configuration settles over several seconds after
    // a lid-open, so a single reading can catch a transient (an area briefly
    // measuring 0) and report it as the resting state, or miss one entirely.
    void probe('resume+0s')
    setTimeout(() => void probe('resume+5s'), 5000)
    setTimeout(() => void probe('resume+20s'), 20000)
  })
  powerMonitor.on('lock-screen', () => log('power:lock-screen'))
  powerMonitor.on('unlock-screen', () => { log('power:unlock-screen'); void probe('unlock') })

  w.webContents.on('render-process-gone', (_e, details) =>
    log('renderer-process-gone', details))
  // macOS specifically: the GPU / utility processes are the usual casualty
  // across a lid-close, not the renderer. A dead GPU process takes the WebGPU
  // device with it, and Chromium may recreate the renderer to recover — which
  // is exactly how in-memory React state would vanish while Python lives on.
  app.on('child-process-gone', (_e, details) =>
    log('child-process-gone', details))
  w.webContents.on('unresponsive', () => log('renderer-unresponsive'))
  w.webContents.on('responsive', () => log('renderer-responsive'))
  // A reload/navigation the app never requested is the other way React state
  // vanishes while the process lives.
  w.webContents.on('did-start-navigation', (_e, url, isInPlace, isMainFrame) => {
    if (isMainFrame) log('renderer-navigation', { url, isInPlace })
  })
  // A boot line landing right after power:resume IS the reload, stated outright.
  w.webContents.on('did-finish-load', () => {
    log('renderer-did-finish-load')
    void probe('load')
  })
  w.on('closed', () => log('window-closed'))
}

// ── App lifecycle ─────────────────────────────────────────────────────────────

app.whenReady().then(async () => {
  // A second launch only forwards its files (see the single-instance lock).
  if (!isPrimaryInstance) return

  // The whole app chrome is dark; force prefers-color-scheme: dark so the
  // anyplotlib figures (which auto-theme off it) render in dark mode to match.
  nativeTheme.themeSource = 'dark'

  // Serve figure HTML/JS through the locked-down `spyde-fig://` scheme (see the
  // scheme registration near the top). Refuses anything outside the temp-dir
  // basename allowlist.
  protocol.handle(FIG_SCHEME, async (request) => {
    const host = (() => { try { return new URL(request.url).host } catch { return '' } })()
    const filePath = host === ICON_HOST
      ? resolveIconPath(request.url)
      : resolveFigPath(request.url)
    if (!filePath) return new Response('Not found', { status: 404 })
    return net.fetch(pathToFileURL(filePath).href)
  })

  // Tell the preload whether this is a packaged production app, so the renderer
  // can gate test-only hooks. `app.isPackaged` is only readable in the main
  // process; forward it via an env var the preload reads. Set BEFORE the window
  // (and thus the preload) loads.
  if (app.isPackaged) process.env.SPYDE_PACKAGED = '1'

  createWindow()

  // Wire autoUpdater events now that there's a window to report them to. Does
  // NOT check yet — the startup check below fires a few seconds later so it
  // doesn't compete with the Python sidecar coming up.
  initUpdater(win!, app.getPath('userData'))

  // Problem reporting. The DSN is baked in at build time from the CI
  // environment (see electron.vite.config.ts) so it can be rotated without a
  // code change; SPYDE_SENTRY_DSN overrides it for a local test. With neither,
  // reports are still written to <userData>/reports and the dialog says so.
  initErrorReporting({
    dsn: process.env.SPYDE_SENTRY_DSN ?? SENTRY_DSN,
    collectHostDiagnostics: async () => {
      const env = managedEnvPaths(process.resourcesPath, app.getPath('userData'))
      return {
        nvidia: await probeNvidiaSmi(),
        pythonEnv: {
          bundled: env.bundled,
          envExists: env.envExists,
          lockedTorch: env.bundled ? readLockedTorchVersion(env.projectDir) : null,
        },
      }
    },
  })

  // Resolve (and on first packaged run, create via `uv sync`) the Python
  // sidecar env, then start the backend.
  // __dirname is electron/out/main → three levels up is the repo root (dev),
  // where spyde's pyproject.toml lives (so `uv run` resolves the right env).
  const projectRoot = join(__dirname, '..', '..', '..')
  envSetupInProgress = true
  // Whether a real first-run setup actually ran (uv emitted output). Only THEN
  // do we tell the renderer to raise/lower the floating setup overlay — a warm
  // launch (env already built) resolves instantly with no onProgress calls, so
  // the overlay must never flash.
  let envSetupStarted = false
  const resolved = await resolvePythonEnv({
    isPackaged: app.isPackaged,
    resourcesPath: process.resourcesPath,
    projectRoot,
    userData: app.getPath('userData'),
    onProgress: (chunk) => {
      process.stderr.write(`[uv] ${chunk}`)
      // Keep feeding the raw stream/log channel (Raw output view, crash overlay).
      win?.webContents.send('spyde:stream', chunk, 'stderr')
      if (!envSetupStarted) {
        envSetupStarted = true
        sendToRenderer({ type: 'env_setup', event: 'start' })
      }
      // Parse each line into a structured step + push the raw line to the
      // overlay's live tail, so first-run setup shows real, moving progress
      // instead of a single frozen "Setting up…" string.
      for (const line of chunk.split('\n')) {
        if (!line.trim()) continue
        const p = parseUvLine(line)
        sendToRenderer({
          type: 'env_setup', event: 'progress', raw: line.replace(/\r/g, ''),
          phase: p?.phase, step: p?.step, percent: p?.percent ?? null,
        })
      }
    },
  }).catch((err) => {
    const detail = err?.message ?? String(err)
    console.error(`[spyde] Python environment setup failed: ${detail}`)
    // In a PACKAGED build the dev-style `uv run python -m spyde` from a bogus
    // projectRoot (join(__dirname,'..','..','..') is garbage inside the app
    // bundle) is guaranteed to fail with "No module named spyde" — a misleading
    // second crash that buries the REAL env-setup error. So don't attempt it:
    // surface the actual failure and stop, pointing the user at the raw-output
    // view (the streamed uv output is captured there). In DEV the fallback is
    // still useful (projectRoot is the real repo), so keep it there.
    if (app.isPackaged) {
      const text =
        'Python environment setup failed. SpyDE could not build its analysis ' +
        'backend on first launch.\n\n' + detail +
        '\n\nSee "Raw output" (the Log panel toggle, or below) for the full ' +
        'setup log. The environment lives under your user data folder — ' +
        'deleting it forces a clean re-sync on next launch.'
      // Drive the SAME blocking overlay the backend-death path uses (it now
      // renders the last raw-output lines), plus an error status line.
      sendToRenderer({ type: 'error', text: 'Python environment setup failed', details: detail })
      sendToRenderer({ type: 'backend_exited', code: null, reason: text })
      return null
    }
    sendToRenderer({
      type: 'error', text: `Python environment setup failed: ${detail}`,
      details: String(err?.stack ?? detail),
    })
    return { cmd: ['uv', 'run', 'python', '-m', 'spyde'], cwd: projectRoot }
  })

  envSetupInProgress = false

  // Tear down the floating setup overlay once setup finishes (success OR the
  // dev-fallback path). On the packaged failure path `resolved` is null and the
  // blocking backend_exited overlay takes over instead, so only emit `done`
  // when we actually have a resolved env to launch.
  if (envSetupStarted && resolved) {
    sendToRenderer({ type: 'env_setup', event: 'done' })
  }

  // Packaged env-setup failure: overlay is up, do not spawn a doomed backend.
  if (!resolved) return
  const { cmd, cwd } = resolved

  startBackend(cmd, {
    onMessage: (msg) => {
      // Figure HTML must be written to disk here in the main process (the
      // renderer is a browser sandbox with no fs). It's served back to the
      // iframe through the locked-down `spyde-fig://` scheme (NOT raw file://),
      // so app-wide webSecurity can stay enabled.
      if (msg.type === 'figure' && msg.html && msg.fig_id) {
        const figName = `spyde_fig_${String(msg.fig_id)}.html`
        const figPath = join(tmpdir(), figName)
        figTmpFiles.add(figPath)   // tracked for cleanup on quit
        try {
          // The Python side embeds a dynamic `import("file://…/spyde_figure_esm_*.js")`
          // for the shared JS bundle. A secure-scheme page can't import a
          // file:// module (cross-scheme), so rewrite that import to the SAME
          // spyde-fig:// origin (the bundle is served by the same handler). The
          // basename allowlist on the handler still gates which file is read.
          // The path separator before the filename is `/` on posix and an
          // escaped `\\` on Windows (Python JSON-escapes the backslashes), so
          // capture the basename irrespective of separators.
          const html = (msg.html as string).replace(
            /import\(\s*["']file:\/\/.*?(spyde_figure_esm_[0-9a-f]+\.js)["']\s*\)/g,
            (_m, name: string) => `import(${JSON.stringify(figUrl(name))})`,
          )
          writeFileSync(figPath, html, 'utf8')
          msg = { ...msg, file_url: figUrl(figName), html: undefined }
        } catch { /* leave msg as-is on failure */ }
      }
      // Echo key lifecycle messages to the dev terminal so backend health is
      // visible without opening devtools.
      if (msg.type === 'ready' || msg.type === 'dask_ready' || msg.type === 'error') {
        console.log(`[spyde backend] ${msg.type}: ${msg.text ?? msg.dashboard ?? ''}`)
      }
      if (msg.type === 'ready') launchFiles.release((path) => openDatasets([path]))
      // The two things worth having in a problem report written after the fact:
      // the backend dying, and whatever it said before it did.
      if (msg.type === 'backend_exited') {
        recordProblem('backend', `Analysis backend exited (code ${String(msg.code)})`)
      } else if (msg.type === 'backend_stuck') {
        // Part of its process tree outlived the shutdown kill; on Windows that
        // is what holds the install folder open during an update.
        recordProblem('backend', `Analysis backend survived shutdown (pid ${String(msg.pid)})`)
      } else if (msg.type === 'error' && msg.text) {
        recordProblem('backend', String(msg.text))
      }
      sendToRenderer(msg)
    },
    onBinary: (header, payload) => {
      // A raw PLOTBIN image frame. Forward the header + the pixel bytes to the
      // renderer as a structured-clone message; the payload rides as a Uint8Array
      // (binary, no base64/JSON re-encode) so a large frame is cheap to transfer.
      // Shaped like a state_update so the renderer routes it into the same figure
      // by fig_id/key — just with `buffer` (bytes) instead of `value` (base64).
      const buf = payload.buffer.slice(
        payload.byteOffset, payload.byteOffset + payload.byteLength)
      sendToRenderer({
        type: 'state_update_binary',
        fig_id: header.fig_id,
        key: header.key,
        header,
        buffer: new Uint8Array(buf),
      })
    },
    onStream: (text, kind) => {
      // Forward to the renderer AND surface in the dev terminal.
      process[kind === 'stderr' ? 'stderr' : 'stdout'].write(`[spyde] ${text}`)
      // Guard: at teardown the backend stream can still emit a chunk after the
      // window/webContents is destroyed → "TypeError: Object has been destroyed".
      // Only forward to a live webContents.
      if (win && !win.isDestroyed() && !win.webContents.isDestroyed()) {
        win.webContents.send('spyde:stream', text, kind)
      }
    },
  }, cwd)

  buildMenu()

  // Startup check (locked decision: startup + manual, not silent background
  // auto-download). Delayed so it doesn't compete with the Python sidecar's
  // own startup work for network/CPU on a slow first launch.
  setTimeout(() => checkForUpdates(), 5000)

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

app.on('window-all-closed', () => {
  stopBackend()
  cleanupFigTmpFiles()
  if (process.platform !== 'darwin') app.quit()
})

// Tear the backend down on EVERY quit path, not just when the last window
// closes (e.g. macOS Cmd-Q, the File→Quit menu role, an app.quit() from IPC).
// stopBackend() is idempotent + null-safe, so overlapping with window-all-closed
// is harmless. Without this the Python sidecar (and its Dask workers) could
// outlive the UI on those paths.
app.on('before-quit', () => { stopBackend(); cleanupFigTmpFiles() })

// A console SIGINT/SIGTERM (Ctrl-C in `npm run dev`, or a parent killing us)
// bypasses the normal Electron quit events, so kill the backend explicitly then
// exit. Guard against double-registration under HMR with `.once` semantics via
// a flag is unnecessary here — main is evaluated once per process.
for (const sig of ['SIGINT', 'SIGTERM'] as const) {
  process.on(sig, () => {
    stopBackend()
    cleanupFigTmpFiles()
    app.quit()
    // Give the graceful-quit write + tree-kill a moment, then hard-exit so the
    // signal isn't swallowed if Electron's own teardown stalls.
    setTimeout(() => process.exit(0), 2000)
  })
}

// ── Application menu ──────────────────────────────────────────────────────────

function buildMenu(): void {
  const menu = Menu.buildFromTemplate([
    {
      label: 'File',
      submenu: [
        {
          label: 'Open…',
          accelerator: 'CmdOrCtrl+O',
          click: async () => {
            const result = await dialog.showOpenDialog(win!, {
              properties: ['openFile', 'multiSelections'],
              filters: [
                { name: 'EM Data', extensions: ['hspy', 'zspy', 'mrc', 'tif', 'tiff', 'de5', 'csb', 'dm3', 'dm4', 'emd', 'mib', 'blo', 'rpl'] },
                { name: 'HyperSpy', extensions: ['hspy', 'zspy'] },
                { name: 'MRC', extensions: ['mrc'] },
                { name: 'TIFF', extensions: ['tif', 'tiff'] },
                { name: 'DE CSB (.csb)', extensions: ['csb'] },
                { name: 'Gatan DigitalMicrograph (.dm3, .dm4)', extensions: ['dm3', 'dm4'] },
                { name: 'EMD (.emd)', extensions: ['emd'] },
                { name: 'Quantum Detectors Merlin (.mib)', extensions: ['mib'] },
                { name: 'Blockfile (.blo)', extensions: ['blo'] },
                { name: 'Ripple (.rpl)', extensions: ['rpl'] },
              ],
            })
            if (!result.canceled) {
              openDatasets(result.filePaths)
            }
          },
        },
        {
          label: 'Open Zarr Folder (.zspy)…',
          // .zspy / .zarr are Zarr DIRECTORY stores, not files — the native
          // file picker can't select them (and on Windows a dialog can't mix
          // file + folder modes), so this uses a directory picker.
          click: async () => {
            const result = await dialog.showOpenDialog(win!, {
              title: 'Open a .zspy / .zarr dataset folder',
              properties: ['openDirectory', 'multiSelections'],
            })
            if (!result.canceled) {
              openDatasets(result.filePaths)
            }
          },
        },
        {
          label: 'Load Stack…',
          // Opens the in-app StackDialog (reorderable list of datasets) rather
          // than the native picker — the user adds/reorders there, then confirms.
          click: () => win?.webContents.send('spyde:open_stack_dialog'),
        },
        {
          label: 'Load Multi-Angle 4D STEM…',
          // One 4-D dataset per (tilt, azimuth): the in-app loader is where the
          // angles are assigned and the two alignments are solved before the
          // acquisition is opened.
          click: () => win?.webContents.send('spyde:open_multiangle_loader'),
        },
        {
          label: 'Load In-Situ Data…',
          // A potentiostat / holder log recorded alongside a movie. Auto-
          // discovery already scans the movie's own folder on open; this is
          // for a record that lives elsewhere, or one the duration scorer
          // passed over.
          click: () => pickInsituData(),
        },
        { type: 'separator' },
        {
          label: 'Save Signal…',
          accelerator: 'CmdOrCtrl+S',
          click: async () => {
            const result = await dialog.showSaveDialog(win!, {
              // Default to .zspy (Zarr folder store — lazy, chunked, the format
              // SpyDE prefers); .hspy still available as a secondary option.
              defaultPath: 'signal.zspy',
              filters: [
                { name: 'Zarr (.zspy)', extensions: ['zspy'] },
                { name: 'HyperSpy (.hspy)', extensions: ['hspy'] },
              ],
            })
            if (!result.canceled && result.filePath) {
              sendAction('save_signal', { path: result.filePath })
            }
          },
        },
        {
          label: 'Export to NumPy…',
          click: () => exportNumpyDialog(),
        },
        { type: 'separator' },
        { role: 'quit' },
      ],
    },
    {
      label: 'Examples',
      submenu: [
        'mgo_nanocrystals',
        'small_ptychography',
        'zrnb_precipitate',
        'pdcusi_insitu',
        'sped_ag',
        'fe_multi_phase_grains',
      ].map((name) => ({
        label: name,
        click: () => sendAction('load_example', { name }),
      })),
    },
    { role: 'viewMenu' as const },
    {
      label: 'Window',
      submenu: [
        {
          label: 'Tile Windows',
          click: () => win?.webContents.send('spyde:tile'),
        },
        { role: 'minimize' as const },
      ],
    },
    {
      label: 'Help',
      submenu: [
        {
          label: 'Guided Tour: Finding Diffraction Vectors',
          click: () => win?.webContents.send('spyde:start_guide', 'find-vectors'),
        },
        { type: 'separator' },
        {
          label: 'Dask Dashboard',
          click: () => win?.webContents.send('spyde:open_dashboard'),
        },
        {
          label: 'GitHub',
          click: () => shell.openExternal('https://github.com/cssfrancis/spyde'),
        },
        { type: 'separator' },
        {
          label: 'Check for Updates…',
          click: () => win?.webContents.send('spyde:open_update_dialog'),
        },
        {
          label: 'GPU & CUDA',
          click: () => win?.webContents.send('spyde:open_gpu_help_dialog'),
        },
        {
          label: 'GPU Status…',
          click: () => win?.webContents.send('spyde:open_gpu_status_dialog'),
        },
        { type: 'separator' },
        {
          label: 'Report a Problem…',
          click: () => win?.webContents.send('spyde:open_report_dialog'),
        },
      ],
    },
  ])
  Menu.setApplicationMenu(menu)
}

// ── IPC handlers (renderer → main → Python) ──────────────────────────────────

/** Forward a toolbar action to Python. */
ipcMain.on('spyde:action', (_, action: string, payload: Record<string, unknown>, windowId?: number) => {
  sendAction(action, payload, windowId)
})

/** Open a native file dialog and send path to Python. */
ipcMain.handle('spyde:open-file', async () => {
  const result = await dialog.showOpenDialog(win!, {
    properties: ['openFile', 'multiSelections'],
    filters: [
      { name: 'EM Data', extensions: ['hspy', 'zspy', 'mrc', 'tif', 'tiff', 'de5', 'csb', 'dm3', 'dm4', 'emd', 'mib', 'blo', 'rpl'] },
    ],
  })
  if (!result.canceled) {
    openDatasets(result.filePaths)
  }
})

/** Pick an instrument record (potentiostat / holder log) and attach it.
 *  `.txt` is offered because EC-Lab's ASCII export is routinely saved that way;
 *  Python dispatches on the file's own magic, not on the extension. */
async function pickInsituData(): Promise<void> {
  const result = await dialog.showOpenDialog(win!, {
    title: 'Load in-situ instrument data',
    properties: ['openFile'],
    filters: [
      { name: 'In-Situ Data', extensions: ['mpr', 'mpt', 'txt', 'mps'] },
      { name: 'BioLogic EC-Lab', extensions: ['mpr', 'mpt', 'mps'] },
      { name: 'All Files', extensions: ['*'] },
    ],
  })
  if (!result.canceled) {
    for (const p of result.filePaths) sendAction('load_insitu_data', { path: p })
  }
}

ipcMain.handle('spyde:load-insitu-data', () => pickInsituData())

/** Open a .zspy/.zarr DIRECTORY store (folder picker → load). */
ipcMain.handle('spyde:open-zarr-folder', async () => {
  const result = await dialog.showOpenDialog(win!, {
    title: 'Open a .zspy / .zarr dataset folder',
    properties: ['openDirectory', 'multiSelections'],
  })
  if (!result.canceled) {
    openDatasets(result.filePaths)
  }
})

/** Quit the app (custom-titlebar menu has no native File→Quit on Win/Linux). */
ipcMain.handle('spyde:quit', () => app.quit())

/** Multi-select file picker that RETURNS the chosen paths to the renderer (does
 *  NOT auto-open). Used by the StackDialog's "Add datasets…" tile. */
ipcMain.handle('spyde:pick-files', async (_e, opts?: { name?: string; extensions?: string[] }) => {
  const exts = (opts?.extensions ?? ['hspy', 'zspy', 'mrc', 'tif', 'tiff', 'de5']).map((e) =>
    e.replace(/^\./, ''),
  )
  const result = await dialog.showOpenDialog(win!, {
    title: 'Add datasets to the stack',
    properties: ['openFile', 'multiSelections'],
    filters: [{ name: opts?.name ?? 'EM Data', extensions: exts }],
  })
  return result.canceled ? [] : result.filePaths
})

/** Multi-select DIRECTORY picker (for .zspy / .zarr Zarr stores, which are
 *  folders not files — Windows can't mix file + folder selection in one dialog). */
ipcMain.handle('spyde:pick-folders', async () => {
  const result = await dialog.showOpenDialog(win!, {
    title: 'Add .zspy / .zarr folders to the stack',
    properties: ['openDirectory', 'multiSelections'],
  })
  return result.canceled ? [] : result.filePaths
})

/** Pick a file and RETURN its path to the renderer (for action params, e.g. a
 *  .cif crystal structure) — does NOT auto-open it as a dataset. */
ipcMain.handle('spyde:pick-file', async (_e, opts: { name?: string; extensions?: string[] }) => {
  const exts = (opts?.extensions ?? []).map((e) => e.replace(/^\./, ''))
  const result = await dialog.showOpenDialog(win!, {
    properties: ['openFile'],
    filters: exts.length ? [{ name: opts?.name ?? 'Files', extensions: exts }] : [],
  })
  return result.canceled || !result.filePaths.length ? null : result.filePaths[0]
})

/** Export what the focused window shows (a strain / orientation / DPC result,
 *  a virtual image, a spectrum, a line profile) as a .npz — or the shown array
 *  alone as .npy, or as .csv columns. The backend picks the window (the active
 *  one) and what it contributes. */
async function exportNumpyDialog(): Promise<void> {
  const result = await dialog.showSaveDialog(win!, {
    defaultPath: 'maps.npz',
    filters: [
      { name: 'NumPy archive (.npz)', extensions: ['npz'] },
      { name: 'NumPy array (.npy)', extensions: ['npy'] },
      { name: 'CSV (.csv)', extensions: ['csv'] },
    ],
  })
  if (!result.canceled && result.filePath) {
    sendAction('export_numpy', { path: result.filePath })
  }
}

ipcMain.handle('spyde:export-numpy-dialog', () => exportNumpyDialog())

/** Save dialog. */
ipcMain.handle('spyde:save-dialog', async () => {
  const result = await dialog.showSaveDialog(win!, {
    // Default to .zspy (Zarr folder store); .hspy available as a fallback.
    defaultPath: 'signal.zspy',
    filters: [
      { name: 'Zarr (.zspy)', extensions: ['zspy'] },
      { name: 'HyperSpy (.hspy)', extensions: ['hspy'] },
    ],
  })
  if (!result.canceled && result.filePath) {
    sendAction('save_signal', { path: result.filePath })
  }
})

/** Report save dialog — RETURNS the chosen path (or null) to the renderer;
 *  does not send any backend action itself (the Report sidebar drives the
 *  actual save via its own action once it has a path). */
ipcMain.handle('report:save-dialog', async (_e, defaultPath?: string) => {
  const result = await dialog.showSaveDialog(win!, {
    defaultPath: defaultPath ?? 'report.spyde-report',
    filters: [{ name: 'SpyDE Report', extensions: ['spyde-report'] }],
  })
  return result.canceled || !result.filePath ? null : result.filePath
})

/** Report open dialog (single file) — RETURNS the chosen path (or null). */
ipcMain.handle('report:open-dialog', async () => {
  const result = await dialog.showOpenDialog(win!, {
    title: 'Open a SpyDE Report',
    properties: ['openFile'],
    filters: [{ name: 'SpyDE Report', extensions: ['spyde-report'] }],
  })
  return result.canceled || !result.filePaths.length ? null : result.filePaths[0]
})

/** Report EXPORT dialog — one handler for the export targets the Report sidebar
 *  and the Movie Export wizard offer (standalone HTML, PDF, a folder of assets,
 *  or an mp4/gif movie). RETURNS the chosen path (or null); does not perform the
 *  export itself. */
ipcMain.handle('report:export-dialog', async (_e, kind: 'html' | 'pdf' | 'folder' | 'mp4', defaultName?: string) => {
  if (kind === 'folder') {
    const result = await dialog.showOpenDialog(win!, {
      title: 'Choose a folder to export the report into',
      properties: ['openDirectory', 'createDirectory', 'promptToCreate'],
    })
    return result.canceled || !result.filePaths.length ? null : result.filePaths[0]
  }
  const filter =
    kind === 'pdf' ? { name: 'PDF', extensions: ['pdf'] }
      : kind === 'mp4' ? { name: 'Movie', extensions: ['mp4', 'gif'] }
        : { name: 'HTML', extensions: ['html'] }
  const result = await dialog.showSaveDialog(win!, {
    defaultPath: defaultName ?? (kind === 'pdf' ? 'report.pdf' : kind === 'mp4' ? 'movie.mp4' : 'report.html'),
    filters: [filter],
  })
  return result.canceled || !result.filePath ? null : result.filePath
})

/** Render an already-exported standalone report HTML file to PDF. Runs the
 *  render in a hidden, locked-down BrowserWindow (sandbox on, no node
 *  integration) — this is trusted local content (SpyDE wrote the HTML itself
 *  moments ago via report:export-dialog + the renderer's own save), but the
 *  window still gets no Node/IPC surface since it only needs to rasterize. */
const PDF_EXPORT_TIMEOUT_MS = 30000

ipcMain.handle('report:export-pdf', async (_e, htmlPath: string, pdfPath: string) => {
  if (typeof htmlPath !== 'string' || !htmlPath.toLowerCase().endsWith('.html') || !existsSync(htmlPath)) {
    return { ok: false, error: 'htmlPath must be an existing .html file' }
  }
  if (typeof pdfPath !== 'string' || !pdfPath.toLowerCase().endsWith('.pdf')) {
    return { ok: false, error: 'pdfPath must end with .pdf' }
  }

  let pdfWin: BrowserWindow | null = new BrowserWindow({
    show: false,
    width: 900,
    height: 1200,
    webPreferences: {
      sandbox: true,
      contextIsolation: true,
      nodeIntegration: false,
    },
  })

  // Race the whole load+settle+printToPDF sequence against a hard timeout so a
  // hung page load or a stuck renderer (printToPDF has been seen to wedge on
  // pathological content) can never leave the hidden window running forever —
  // the timeout branch always destroys it, same as the normal `finally` below.
  let timer: ReturnType<typeof setTimeout> | null = null
  const timeout = new Promise<{ ok: false; error: string }>((resolve) => {
    timer = setTimeout(() => resolve({ ok: false, error: 'PDF render timed out' }), PDF_EXPORT_TIMEOUT_MS)
  })

  const render = (async () => {
    try {
      const loaded = new Promise<void>((resolve, reject) => {
        pdfWin!.webContents.once('did-finish-load', () => resolve())
        pdfWin!.webContents.once('did-fail-load', (_ev, code, desc) =>
          reject(new Error(`did-fail-load: ${code} ${desc}`)),
        )
      })
      await pdfWin!.loadFile(htmlPath)
      await loaded
      // Let images/fonts referenced by the report settle before rasterizing.
      await new Promise((resolve) => setTimeout(resolve, 250))

      // No `margins`: Electron 44 dropped `marginType`, and the 'default' it
      // named is now what you get by omitting the key — 1cm on every side.
      const pdfBuffer = await pdfWin!.webContents.printToPDF({
        printBackground: true,
        pageSize: 'A4',
      })
      writeFileSync(pdfPath, pdfBuffer)
      return { ok: true as const }
    } catch (err) {
      return { ok: false as const, error: (err as Error)?.message ?? String(err) }
    }
  })()

  try {
    return await Promise.race([render, timeout])
  } finally {
    if (timer) clearTimeout(timer)
    // Destroy on EVERY path, including the timeout branch (where `render` may
    // still be in flight) — a hidden BrowserWindow left alive after a timed-out
    // export is a leaked renderer process.
    if (pdfWin && !pdfWin.isDestroyed()) pdfWin.destroy()
    pdfWin = null
  }
})

// A data URL is ~4/3 the size of the decoded bytes (base64) — cap the STRING
// itself so we reject before any decode work at all.
const PNG_MAX_BYTES = 32 * 1024 * 1024
const PNG_MAX_DATA_URL_LEN = Math.ceil((PNG_MAX_BYTES * 4) / 3) + 64
const PNG_DATA_URL_PREFIX = 'data:image/png;base64,'
const PNG_SIGNATURE = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])
let lastPngFolder: string | null = null

/** Save a figure's PNG through a native Save dialog. A figure's own "Save PNG…"
 *  hands its image to the host (anyplotlib's framed save), and the host asks
 *  where to put it. The name comes from the figure, so only its last path part
 *  is kept, and the bytes must really be a PNG. */
ipcMain.handle('spyde:save-png', async (event, dataUrl: string, suggestedName: string) => {
  if (typeof dataUrl !== 'string' || !dataUrl.startsWith(PNG_DATA_URL_PREFIX)) {
    return { ok: false, error: 'expected a base64 data:image/png URL' }
  }
  if (dataUrl.length > PNG_MAX_DATA_URL_LEN) return { ok: false, error: 'image too large' }
  const bytes = Buffer.from(dataUrl.slice(PNG_DATA_URL_PREFIX.length), 'base64')
  if (!bytes.subarray(0, PNG_SIGNATURE.length).equals(PNG_SIGNATURE)) {
    return { ok: false, error: 'not a PNG image' }
  }
  const name = basename(String(suggestedName || 'figure.png'))
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
  const fileName = name.toLowerCase().endsWith('.png') ? name : `${name}.png`
  const result = await dialog.showSaveDialog(BrowserWindow.fromWebContents(event.sender) ?? win!, {
    title: 'Save figure as PNG',
    defaultPath: join(lastPngFolder ?? app.getPath('downloads'), fileName),
    filters: [{ name: 'PNG image', extensions: ['png'] }],
  })
  if (result.canceled || !result.filePath) return { ok: false, canceled: true }
  try {
    await writeFile(result.filePath, bytes)
  } catch (err) {
    return { ok: false, error: (err as Error)?.message ?? String(err) }
  }
  lastPngFolder = dirname(result.filePath)
  return { ok: true, path: result.filePath }
})

/** Write a PNG data URL (e.g. a figure snapshot) to the OS clipboard as an
 *  image, for the Report sidebar's "Copy image" action. Rejects oversized
 *  images up front — `nativeImage.createFromDataURL` decodes synchronously on
 *  the main process's only thread, so an unbounded image would block the
 *  whole app (every window, every IPC reply) for however long the decode takes. */
ipcMain.handle('clipboard:write-png', async (_e, dataUrl: string) => {
  if (typeof dataUrl !== 'string' || !dataUrl.startsWith('data:image/png')) {
    return { ok: false, error: 'expected a data:image/png URL' }
  }
  if (dataUrl.length > PNG_MAX_DATA_URL_LEN) {
    return { ok: false, error: 'image too large for clipboard' }
  }
  try {
    const image = nativeImage.createFromDataURL(dataUrl)
    if (image.isEmpty()) return { ok: false, error: 'failed to decode PNG data URL' }
    // Electron 44 replaced writeImage with the W3C shape: MIME-typed items,
    // async. The decode above still earns its place as the validity check —
    // it is what rejects a well-formed URL carrying junk before the junk
    // reaches the user's clipboard.
    await clipboard.write([
      new ClipboardItem({ 'image/png': new Blob([image.toPNG()], { type: 'image/png' }) }),
    ])
    return { ok: true }
  } catch (err) {
    return { ok: false, error: (err as Error)?.message ?? String(err) }
  }
})

/** Forward figure interaction events to Python. */
ipcMain.on('spyde:figure-event', (_, figId: string, eventJson: string) =>
  sendFigureEvent(figId, eventJson)
)

/** Forward MDI resize to Python. */
ipcMain.on('spyde:resize', (_, figId: string, width: number, height: number) =>
  sendResize(figId, width, height)
)

// Only hand a URL to the OS if it parses AND uses a protocol we trust. Without
// this, the renderer (or any compromised iframe content posting through it)
// could ask the OS to open arbitrary `file:`, custom-scheme, or `javascript:`
// URLs — a classic shell.openExternal abuse. Allowlist web + mail only.
const OPEN_EXTERNAL_ALLOWED = new Set(['https:', 'http:', 'mailto:'])
// A part of the interface failed to render. The renderer shows a fallback in
// its place; this keeps the error for a problem report and in lifecycle.log,
// where a vanished interface used to leave no trace at all.
ipcMain.on('spyde:renderer-error', (_, detail: {
  scope?: string; message?: string; stack?: string; componentStack?: string
}) => {
  const text = `${detail?.scope ?? 'interface'}: ${detail?.message ?? ''}\n` +
               `${detail?.stack ?? ''}\n${detail?.componentStack ?? ''}`
  process.stderr.write(`[spyde renderer-error] ${text}\n`)
  recordProblem('renderer', text)
  lifecycleLog('renderer-error', { scope: detail?.scope, message: detail?.message })
})

ipcMain.on('open-external', (_, url: string) => {
  let parsed: URL
  try {
    parsed = new URL(url)
  } catch {
    console.warn(`[spyde] open-external rejected unparseable URL: ${url}`)
    return
  }
  if (!OPEN_EXTERNAL_ALLOWED.has(parsed.protocol)) {
    console.warn(`[spyde] open-external rejected disallowed protocol: ${parsed.protocol}`)
    return
  }
  shell.openExternal(parsed.href)
})

// Reveal a LOCAL DIRECTORY in the OS file manager (Examples → Show Example Data
// Directory). Deliberately separate from open-external, which allowlists
// web/mail protocols precisely so it can never be talked into opening a local
// path: this one takes a filesystem path and opens it as a FOLDER only.
// `openPath` on a directory opens it in the file manager; it will not execute a
// file, and the isDirectory check means a path that somehow named an executable
// is refused rather than run.
ipcMain.on('open-path', async (_, target: string) => {
  try {
    const resolved = resolve(String(target ?? ''))
    if (!existsSync(resolved) || !statSync(resolved).isDirectory()) {
      console.warn(`[spyde] open-path rejected non-directory: ${resolved}`)
      return
    }
    // Test seam, same shape as SPYDE_SETTINGS_DIR: handle the request and log
    // it, but do not hand the path to the desktop. On a headless CI runner
    // `shell.openPath` shells out to xdg-open, which has no file manager to
    // reach and leaves something behind that stops the app exiting — the
    // examples_menu spec's own assertion passed and then its afterAll timed
    // out for 120s on app.close(). There is nothing to verify past this point
    // in CI anyway ("did a file manager window appear" is not observable), so
    // the spec still covers backend -> renderer -> main and stops here.
    if (process.env.SPYDE_NO_SHELL_OPEN === '1') {
      console.log(`[spyde] open-path (suppressed): ${resolved}`)
      return
    }
    const err = await shell.openPath(resolved)
    if (err) console.warn(`[spyde] open-path failed: ${err}`)
  } catch (e) {
    console.warn(`[spyde] open-path error: ${String(e)}`)
  }
})

// ── Update / GPU-status IPC ───────────────────────────────────────────────────

/** Manual "Check Now" from the update dialog. Result arrives async via the
 *  spyde:update-status push channel (checking -> available/not-available). */
ipcMain.on('spyde:check-for-updates', () => checkForUpdates())

/** User clicked "Download" in the update dialog. */
ipcMain.on('spyde:download-update', () => downloadUpdate())

/** User clicked "Restart to Install" once the update finished downloading. */
ipcMain.on('spyde:quit-and-install', () => quitAndInstall())

/** Current channel + whether this build even supports auto-update (dev/e2e
 *  builds have no app-update.yml, so the dialog can say so instead of
 *  silently doing nothing). */
ipcMain.handle('spyde:get-update-info', () => ({
  channel: readUpdateChannel(),
  supported: updatesSupported(),
  status: getLastUpdateStatus(),
  appVersion: app.getVersion(),
}))

// ── Problem reporting (Help → Report a Problem) ───────────────────────────────

/** What the dialog shows before the user writes anything: whether a report can
 *  be sent at all, and the machine facts they are about to include. Reading
 *  them is free of side effects — nothing is sent by opening the dialog. */
ipcMain.handle('spyde:report-diagnostics', async () => ({
  canSend: reportingConfigured(),
  diagnostics: await collectDiagnostics(),
}))

/** The user pressed Send. Writes the report locally either way, and sends it
 *  when a reporting service is configured and reachable. */
ipcMain.handle(
  'spyde:submit-report',
  (_, input: { message: string; contact?: string }) => submitReport(input),
)

/** Channel radio in the update dialog — persisted Electron-side (updater.ts)
 *  AND mirrored into ~/.spyde/settings.json via the Python action so it's
 *  visible/debuggable from that side too. */
ipcMain.on('spyde:set-update-channel', (_, channel: 'stable' | 'beta') => {
  setUpdateChannel(channel)
  sendAction('set_update_channel', { channel })
})

// ── GPU triage (Help → GPU & CUDA) ────────────────────────────────────────────

/** Probe the machine's NVIDIA GPU via nvidia-smi. Resolves null when nvidia-smi
 *  is absent/failing (= no usable NVIDIA driver stack, which for triage means
 *  "no NVIDIA GPU"). Short timeout — this runs on dialog open. */
function probeNvidiaSmi(): Promise<{ name: string; driver: string } | null> {
  return new Promise((resolve) => {
    try {
      execFile(
        'nvidia-smi',
        ['--query-gpu=name,driver_version', '--format=csv,noheader'],
        { timeout: 5000 },
        (err, stdout) => {
          if (err || !stdout?.trim()) return resolve(null)
          // One line per GPU: "NVIDIA TITAN X (Pascal), 576.02" — take the first.
          const parts = stdout.trim().split('\n')[0].split(',').map((s) => s.trim())
          if (parts.length < 2 || !parts[0]) return resolve(null)
          resolve({ name: parts[0], driver: parts[1] })
        },
      )
    } catch {
      resolve(null)
    }
  })
}

/** Triage probe for the GPU & CUDA help dialog: what nvidia-smi sees, whether a
 *  managed (packaged) Python env exists to fix, the locked torch release, and
 *  whether an env-mutating operation is currently running. The torch-side facts
 *  (installed? CUDA usable? why not?) come from the backend's get_gpu_status —
 *  the renderer combines both. */
ipcMain.handle('gpu:triage', async () => {
  const env = managedEnvPaths(process.resourcesPath, app.getPath('userData'))
  return {
    nvidia: await probeNvidiaSmi(),
    // "Managed" = a packaged install with the staged payload; dev runs (repo
    // uv env) are report-only — fixing torch there is the developer's job.
    managedEnv: app.isPackaged && env.bundled,
    envExists: env.envExists,
    lockedTorch: readLockedTorchVersion(env.projectDir),
    busy: envSetupInProgress || torchFixInProgress,
  }
})

/** "Fix PyTorch install": re-install the locked torch release into the managed
 *  env with the backend resolved for THIS machine (--torch-backend=auto). Same
 *  command as first-run setup's step 2. Progress streams to the renderer's raw
 *  output view; restart stays manual (the renderer prompts). */
ipcMain.handle('gpu:fix-torch', async () => {
  if (envSetupInProgress || torchFixInProgress) {
    return { ok: false, error: 'Environment setup or another fix is already running.' }
  }
  const env = managedEnvPaths(process.resourcesPath, app.getPath('userData'))
  if (!app.isPackaged || !env.bundled) {
    return { ok: false, error: 'No managed environment (development run).' }
  }
  if (!env.envExists) {
    return { ok: false, error: 'The Python environment has not been created yet — restart SpyDE to run first-time setup.' }
  }
  torchFixInProgress = true
  try {
    await installTorchPerMachine(env.projectDir, env.envDir, (line) => {
      process.stderr.write(`[uv fix-torch] ${line}`)
      // Land the progress in the same raw-output stream the Log panel +
      // backend-exited overlay render.
      if (rendererAlive()) win!.webContents.send('spyde:stream', line, 'stderr')
    })
    return { ok: true }
  } catch (err) {
    return { ok: false, error: (err as Error)?.message ?? String(err) }
  } finally {
    torchFixInProgress = false
  }
})
