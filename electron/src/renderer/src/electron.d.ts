// Type declarations for window.electron (set by preload/index.ts)
declare global {
  interface Window {
    electron: {
      platform: string
      isPackaged: boolean
      onMessage: (cb: (msg: Record<string, unknown>) => void) => () => void
      onStream: (cb: (text: string, kind: 'stdout' | 'stderr') => void) => () => void
      onTile: (cb: () => void) => () => void
      onWorkspaceCommand?: (cb: (command: string) => void) => () => void
      onOpenDashboard: (cb: () => void) => () => void
      onStartGuide: (cb: (id: string) => void) => () => void
      onOpenStackDialog: (cb: () => void) => () => void
      onOpenMultiAngleLoader?: (cb: () => void) => () => void
      onOpenUpdateDialog: (cb: () => void) => () => void
      onOpenGpuStatusDialog: (cb: () => void) => () => void
      onOpenGpuHelpDialog: (cb: () => void) => () => void
      onOpenReportDialog: (cb: () => void) => () => void
      onUpdateStatus: (cb: (status: Record<string, unknown>) => void) => () => void
      action: (action: string, payload?: Record<string, unknown>, windowId?: number) => void
      openFile: () => Promise<void>
      openZarrFolder: () => Promise<void>
      loadInsituData: () => Promise<void>
      quit: () => Promise<void>
      saveDialog: () => Promise<void>
      exportNumpyDialog: () => Promise<void>
      pickFile: (opts: { name?: string; extensions?: string[] }) => Promise<string | null>
      pickFiles: (opts?: { name?: string; extensions?: string[] }) => Promise<string[]>
      pickFolders: () => Promise<string[]>
      reportSaveDialog: (defaultName?: string) => Promise<string | null>
      reportOpenDialog: () => Promise<string | null>
      reportExportDialog: (kind: 'html' | 'pdf' | 'folder' | 'mp4', defaultName?: string) => Promise<string | null>
      reportExportPdf: (htmlPath: string, pdfPath: string) => Promise<{ ok: boolean; error?: string }>
      clipboardWritePng: (dataUrl: string) => Promise<{ ok: boolean; error?: string }>
      savePng: (dataUrl: string, suggestedName: string) => Promise<{
        ok: boolean; path?: string; canceled?: boolean; error?: string
      }>
      recorder: import('@de/shell-renderer').RecorderApi
      pathForFile?: (file: File) => string | null
      figureEvent: (figId: string, eventJson: string) => void
      resizeFigure: (figId: string, width: number, height: number) => void
      openExternal: (url: string) => void
      /** Reveal a local directory in the OS file manager. */
      openPath: (path: string) => void
      getUpdateInfo: () => Promise<{
        channel: 'stable' | 'beta'
        supported: boolean
        status: Record<string, unknown>
        appVersion: string
      }>
      checkForUpdates: () => void
      downloadUpdate: () => void
      quitAndInstallUpdate: () => void
      setUpdateChannel: (channel: 'stable' | 'beta') => void
      gpuTriage: () => Promise<{
        nvidia: { name: string; driver: string } | null
        managedEnv: boolean
        envExists: boolean
        lockedTorch: string | null
        busy: boolean
      }>
      gpuFixTorch: () => Promise<{ ok: boolean; error?: string }>
      reportRendererError?: (detail: {
        scope: string; message: string; stack: string; componentStack: string
      }) => void
      reportDiagnostics: () => Promise<{
        canSend: boolean
        diagnostics: Record<string, unknown>
      }>
      submitReport: (input: { message: string; contact?: string }) => Promise<{
        sent: boolean
        eventId?: string
        bundlePath?: string
        error?: string
      }>
    }

    // Test-only hooks attached by the renderer for Playwright e2e (DEV /
    // non-packaged builds only — never in `npm run dist`). See SpyDEContext.tsx.
    _spyde_test_inject?: (msg: Record<string, unknown>) => void
    _spyde_test_widgets?: (
      figId: string,
    ) => Array<{ panel_id: string; id: string; type: string; data: Record<string, unknown> }>
    _spyde_test_panel_json?: (figId: string) => string[]
    _spyde_test_image_sig?: (figId: string) => string
    _spyde_test_report?: () => Record<string, unknown> | null
  }
}

export {}
