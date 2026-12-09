/**
 * layoutMetrics.ts — sizes that more than one component, or a test, has to
 * agree on.
 *
 * A module of its own, with no imports, for two reasons: PlotControlDock
 * imports the Composition and Metadata panels, whose style objects are built
 * at import time, before PlotControlDock's own constants exist; and the
 * Playwright specs can import a plain module, but not a component that pulls in
 * the renderer's context.
 */

/** Padding of every section in the Plot Control dock. The Composition and
 *  Metadata panels render inline among the dock's sections, so they compress
 *  with them. */
export const DOCK_SECTION_PADDING = '5px 10px'

/** The workspace strip's height; the MDI area below gives up exactly this much. */
export const WORKSPACE_STRIP_HEIGHT = 22
