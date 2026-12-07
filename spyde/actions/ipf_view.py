"""
ipf_view.py — the 3-D IPF explorer (anyplotlib ``scatter3d`` on the unit sphere).

An orientation IPF window normally shows the 2-D RGB map. This adds a SECOND
figure to that same window — a 3-D scatter of every position's reduced crystal
direction on the unit sphere, coloured by its IPF colour — tagged ``view="3d"``
so the frontend renders a 2D ⇄ 3D toggle (the
``cssfrancis.github.io/anyplotlib`` IPF-explorer view).

Works for BOTH the dense Orientation Mapping result (``SpyDEOrientationMap``)
and the Vector Orientation result (which exposes ``to_orientation_map()``).
No Qt.
"""
from __future__ import annotations

import logging

import numpy as np

from spyde.actions.figure_window import emit_figure, register_figure

log = logging.getLogger(__name__)


def _as_orientation_map(result):
    """Normalise either result type to a SpyDEOrientationMap (has
    ``ipf_sphere_points``)."""
    if hasattr(result, "to_orientation_map"):
        return result.to_orientation_map()
    return result


def tree_orientation_result(tree):
    """The orientation result associated with *tree* (the IPF window's tree), or
    None. Checks the cached ``_ipf_result`` first (set by :func:`attach_ipf_3d`),
    then the raw-OM / vector-OM attach points — the SAME resolution chain
    ``ipf_set_direction`` uses, factored out so the Report Builder's scene3d
    snapshot resolves the result identically."""
    if tree is None:
        return None
    return (getattr(tree, "_ipf_result", None)
            or getattr(tree, "orientation_map", None)
            or getattr(tree, "vector_orientation", None))


# The 3-D IPF scene's fixed display parameters — ONE source of truth shared by
# the live explorer (build_ipf_3d_figure) and the report scene3d panel renderer
# (figure_builder._render_panel), so a report cell mirrors the live view.
IPF3D_POINT_SIZE = 6.0
IPF3D_BOUNDS = ((-1.0, 1.0),) * 3
IPF3D_ZOOM = 1.4


def ipf_scene_data(result, direction: str = "z"):
    """Compute the 3-D IPF sphere scene from an orientation *result* →
    ``(xyz (M,3) float32, rgb (M,3) uint8, scene dict)`` — or None when the
    result yields no points. The shared builder behind BOTH ``emit_ipf_3d``
    (live explorer) and the Report Builder's ``_snapshot_scene3d``; the returned
    ``scene`` dict is the SMALL param record stored on ``PanelSpec.scene``
    (never the arrays)."""
    om = _as_orientation_map(result)
    try:
        xyz, rgb = om.ipf_sphere_points(direction)
    except Exception as e:
        log.debug("ipf_sphere_points failed: %s", e)
        return None
    if xyz is None or len(xyz) == 0:
        return None
    scene = {
        "kind": "ipf3d",
        "direction": str(direction),
        "point_size": float(IPF3D_POINT_SIZE),
        "bounds": [list(b) for b in IPF3D_BOUNDS],
    }
    return np.asarray(xyz), np.asarray(rgb), scene


def scatter_ipf_sphere(ax, xyz: np.ndarray, rgb: np.ndarray, *,
                       point_size: float = IPF3D_POINT_SIZE,
                       bounds=IPF3D_BOUNDS, zoom: float = IPF3D_ZOOM,
                       azimuth: float | None = None,
                       elevation: float | None = None):
    """Draw the IPF unit-sphere scatter onto *ax* → the live ``Plot3D``. The one
    ``scatter3d`` call both the live explorer and the report scene3d panel make
    (crystal-axis labels, fixed unit bounds, GPU instanced points, reference
    sphere).

    ``azimuth``/``elevation`` aim the opening camera; omit them for
    ``scatter3d``'s default (-60°, 30°)."""
    colors = np.clip(np.asarray(rgb).astype(np.float32) / 255.0, 0.0, 1.0)
    xyz = np.asarray(xyz)
    aim = {}
    if azimuth is not None:
        aim["azimuth"] = float(azimuth)
    if elevation is not None:
        aim["elevation"] = float(elevation)
    p3d = ax.scatter3d(
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        colors=colors, point_size=float(point_size),
        x_label="[100]", y_label="[010]", z_label="[001]",
        bounds=tuple(tuple(b) for b in bounds), zoom=float(zoom),
        gpu=True, **aim,
    )
    try:
        p3d.set_sphere(1.0)
    except Exception as e:
        log.debug("setting IPF sphere failed: %s", e)
    return p3d


def build_ipf_3d_figure(xyz: np.ndarray, rgb: np.ndarray, highlight=None):
    """Build the 3-D IPF scatter figure → ``(fig, fig_id, html)``. If
    ``highlight`` is a 3-vector, draw a large black-ringed white marker there (the
    orientation of the pixel picked by the map's point selector)."""
    import anyplotlib as apl

    from spyde.actions.ipf_window import _aim_at

    fig, axes = apl.subplots(1, 1)
    ax = axes[0][0] if isinstance(axes, list) else axes
    az, el = _aim_at(xyz)          # open looking AT the cloud, not past it
    p3d = scatter_ipf_sphere(ax, xyz, rgb, azimuth=az, elevation=el)
    if highlight is not None:
        try:
            p3d.set_highlight(float(highlight[0]), float(highlight[1]),
                              float(highlight[2]), color="#ffffff", size=11)
        except Exception as e:
            log.debug("setting IPF highlight failed: %s", e)

    fig_id, html = register_figure(fig)
    return fig, fig_id, html, p3d


def emit_ipf_3d(window_id: int, result, direction: str = "z",
                highlight_iyix=None, tree=None) -> bool:
    """Compute the sphere points from *result* and emit a ``view="3d"`` figure for
    *window_id*. ``highlight_iyix=(iy,ix)`` marks that pixel's orientation. When a
    ``tree`` is given the live ``Plot3D`` is cached on ``tree._ipf_p3d`` so a later
    point-pick updates the highlight IN PLACE (camera preserved) instead of
    re-emitting. Returns True if a figure was emitted."""
    scene = ipf_scene_data(result, direction)
    if scene is None:
        return False
    xyz, rgb, _params = scene

    highlight = None
    if highlight_iyix is not None:
        try:
            iy, ix = int(highlight_iyix[0]), int(highlight_iyix[1])
            om = _as_orientation_map(result)
            highlight = om.ipf_xyz(iy, ix, 0, direction)[0]      # the sphere point
        except Exception:
            highlight = None

    fig, fig_id, html, p3d = build_ipf_3d_figure(xyz, rgb, highlight=highlight)
    if tree is not None:
        tree._ipf_p3d = p3d
    emit_figure(window_id, fig, "IPF (3D)", registered=(fig_id, html),
                view="3d")
    return True


def _ipf_key_color_grid(phase, direction: str, n: int):
    """Build the IPF colour-KEY raster over the fundamental sector → ``(rgba,
    extent, xy_edges, label_xy, labels)``.

    ``rgba`` is an ``(n, n, 4)`` uint8 image — the orix IPF colour at each
    cell-centre direction, alpha 0 outside the fundamental sector (the visual
    clip is additionally enforced by ``clip_path`` on the raster marker).
    ``extent`` is the ``(x0, x1, y0, y1)`` data-coord bounding box, oriented so
    row 0 of ``rgba`` is the TOP (max y) and column 0 is the LEFT (min x) — the
    convention :meth:`anyplotlib.Plot1D.add_raster` stretches the image with.
    """
    import numpy as np
    from orix.plot import IPFColorKeyTSL
    from orix.projections import InverseStereographicProjection

    from spyde.signals.orientation_map import _direction_vector, ipf_triangle_xy

    key = IPFColorKeyTSL(phase.point_group.laue,
                         direction=_direction_vector(direction))
    dck = key.direction_color_key
    sector = phase.point_group.laue.fundamental_sector

    xy_edges, label_xy, labels = ipf_triangle_xy(phase)
    ex, ey = np.asarray(xy_edges)[:, 0], np.asarray(xy_edges)[:, 1]
    xmin, xmax = float(ex.min()), float(ex.max())
    ymin, ymax = float(ey.min()), float(ey.max())

    # Cell-corner grid (n+1) and cell-centre grid (n) for the colour eval.
    xe = np.linspace(xmin, xmax, n + 1)
    ye = np.linspace(ymin, ymax, n + 1)
    cx = 0.5 * (xe[:-1] + xe[1:])
    cy = 0.5 * (ye[:-1] + ye[1:])
    CX, CY = np.meshgrid(cx, cy)              # row i = cy[i] (ascending y, row 0 = ymin)

    inv = InverseStereographicProjection()
    v = inv.xy2vector(CX.ravel(), CY.ravel())
    inside = np.asarray(v < sector).reshape(CX.shape)        # fundamental sector
    rgb = np.asarray(dck.direction2color(v)).reshape(CX.shape + (3,))
    rgb8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)

    rgba = np.zeros(CX.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb8
    rgba[..., 3] = np.where(inside, 255, 0).astype(np.uint8)

    # `CX`/`CY` rows ascend with y (row 0 = ymin) — add_raster wants row 0 = TOP
    # (max y), so flip vertically. Columns already ascend with x (col 0 = xmin
    # = left), so no horizontal flip needed.
    rgba = rgba[::-1, :, :]
    extent = (xmin, xmax, ymin, ymax)
    return (np.ascontiguousarray(rgba), extent,
           np.asarray(xy_edges), np.asarray(label_xy), labels)


#: Fraction of the panel's short edge the pinned colour key occupies.
IPF_KEY_SIZE = 0.26

#: The key's card. An IPF map is saturated colour edge to edge — including pale
#: yellows and lavenders — and the corner indices are drawn in white, so on a
#: bare key they land on whatever the map happens to be underneath and are
#: unreadable over the light regions. A translucent dark slab makes them legible
#: over ANY orientation without hiding much of the map (the key is ~26% of the
#: short edge, pinned in a corner). Matches the app's surface colour at the same
#: opacity the report's own overlay cards use.
IPF_KEY_BG = "rgba(24,24,37,0.72)"
IPF_KEY_BORDER = "#45475a"


def ipf_key_overlay(result, direction: str = "z", *, n: int = 120):
    """``(rgba, labels)`` for :meth:`anyplotlib.Plot2D.add_key` → the colour-key
    triangle as a floating overlay, or ``None`` if it cannot be built.

    ``labels`` are dicts with ``x``/``y`` in FRACTIONS OF THE KEY IMAGE
    (``add_key``'s convention) rather than data coordinates, so the corner
    indices track the triangle through a panel resize. ``y`` is measured from
    the TOP because :func:`_ipf_key_color_grid` already flipped the raster so
    row 0 is max-y.

    Each label is ALIGNED AWAY FROM ITS EDGE — a ``[h k l]`` sitting at x=1.0
    is right-aligned, so it grows inwards. Centre-aligning everything (the
    obvious first cut) clips the outermost indices against the panel edge,
    which is exactly where the cubic sector puts two of its three corners.
    """
    om = _as_orientation_map(result)
    phase = om.orix_phase(0)
    rgba, extent, _xy_edges, label_xy, labels = _ipf_key_color_grid(
        phase, direction, n)
    x0, x1, y0, y1 = (float(v) for v in extent)
    w, h = (x1 - x0) or 1.0, (y1 - y0) or 1.0

    out = []
    for (lx, ly), txt in zip(np.asarray(label_xy, dtype=float), labels):
        fx = min(max((float(lx) - x0) / w, 0.0), 1.0)
        fy = min(max((y1 - float(ly)) / h, 0.0), 1.0)
        # Inset a hair as well as aligning: the glyph box still has a little
        # bearing on the side it is anchored by.
        if fx > 0.75:
            align, fx = "right", min(fx, 0.98)
        elif fx < 0.25:
            align, fx = "left", max(fx, 0.02)
        else:
            align = "center"
        fy = min(max(fy, 0.06), 0.94)
        out.append({"x": fx, "y": fy, "text": str(txt), "align": align})
    return rgba, out


def attach_ipf_key(plot, result, direction: str = "z", *,
                   hover_only: bool = True) -> bool:
    """Pin the IPF colour key over *plot* as a native anyplotlib key overlay.

    Replaces what used to be an entire second anyplotlib FIGURE — its own
    ``view="ipf_key"`` emit, its own iframe, its own resize and state-replay
    plumbing in the renderer — with one call on the map plot itself. A key
    floats in screen space and neither pans nor zooms with the data, which is
    exactly what a legend wants and what the separate figure was faking.

    ``hover_only`` keeps the map unobstructed until the pointer is over it; the
    key is still baked into a PNG export either way, so what you save is what
    you see while reading the map.
    """
    p2d = getattr(plot, "_plot2d", plot)
    add_key = getattr(p2d, "add_key", None)
    if add_key is None:                        # anyplotlib < 0.7.0
        log.debug("this anyplotlib has no add_key; skipping the IPF key")
        return False
    try:
        built = ipf_key_overlay(result, direction)
        if built is None:
            return False
        rgba, labels = built
        add_key(rgba, corner="bottom-right", size=IPF_KEY_SIZE,
                hover_only=bool(hover_only), labels=labels, name="ipf_key",
                bgcolor=IPF_KEY_BG, border=IPF_KEY_BORDER)
        return True
    except Exception as e:
        log.debug("attaching the IPF key overlay failed: %s", e)
        return False


#: The map window's three projection chips, in canonical order.
PROJECTION_LABELS = ("IPF-X", "IPF-Y", "IPF-Z")


def attach_ipf_projections(tree, result, direction: str = "z") -> bool:
    """**Window 1** — turn *tree*'s orientation-map window into the X / Y / Z
    PROJECTION window.

    The map plot itself is tagged as one chip (the *direction* it is painted
    with) and the other two sample directions are emitted as sibling
    ``view_label`` figures, so the window gets the app's ordinary chip strip:
    click a chip to show one projection, ⌘-click to tile them side by side with
    linked crosshairs (:mod:`spyde.actions.views`).

    Appends to any views the caller already registered (EBSD's NCC / Similarity
    / ADP quality maps) rather than replacing them.
    """
    from spyde.actions.views import emit_view_figure, register_views

    sp = next(iter(getattr(tree, "signal_plots", []) or []), None)
    wid = getattr(sp, "window_id", None)
    if wid is None:
        return False
    om = _as_orientation_map(result)
    d = str(direction).lower()
    try:
        maps = [(lbl, om.ipf_color_map(lbl[-1].lower())) for lbl in PROJECTION_LABELS]
    except Exception as e:
        log.debug("building IPF projection maps failed: %s", e)
        return False
    own = f"IPF-{d.upper()}"

    def _pick(iy, ix):
        """Resolved LAZILY: attach_ipf_point_selector (which owns the pick
        function) runs after this, so binding it now would capture None."""
        fn = getattr(tree, "_ipf_pick_fn", None)
        if fn is not None:
            fn(int(iy), int(ix))

    register_views(wid, maps, cmap="gray", levels=None, append=True,
                   pick_hook=_pick)
    # One key image, reused by every projection: it is the CRYSTAL-direction
    # colour map, identical for sample X, Y and Z.
    key = None
    try:
        key = ipf_key_overlay(result, d)
    except Exception as e:
        log.debug("building the IPF key overlay failed: %s", e)
    # Emit the OTHER two first: `set_view_tag` re-emits the live map plot, and
    # the frontend's figure reducer moves a replaced figure to the end — so
    # tagging last is what puts the chips in X, Y, Z order.
    for lbl, m in maps:
        if lbl == own:
            continue                               # already on screen as the plot
        emit_view_figure(wid, m, lbl, kind="2d", pick_hook=_pick, key=key)
    # The painted map is a chip too, and it is a live Plot rather than a figure
    # emit_view_figure built — so it needs the key attached directly. Do it
    # BEFORE set_view_tag, which re-emits the plot's html.
    attach_ipf_key(sp, result, d)
    try:
        sp.set_view_tag(own, "2d")                 # the painted map IS one chip
    except Exception as e:
        log.debug("tagging the IPF map view failed: %s", e)
    return True


def attach_ipf_3d(tree, result, direction: str = "z", session=None) -> bool:
    """Attach the IPF views for an orientation result.

    With a *session* this opens the TWO-window layout: the colour-key legend and
    the X/Y/Z projection chips stay on the map window (window 1), and the
    inverse pole figure itself moves to its own explorer window (window 2 —
    :func:`spyde.actions.ipf_window.open_ipf_window`, the ``[2D|3D]`` ×
    ``[Points|Heatmap]`` toggles).

    Without one (older callers, unit tests) it falls back to the historical
    single-window behaviour: 3-D sphere + density heatmap emitted onto the map
    window as extra ``view`` figures.
    """
    sp = next(iter(getattr(tree, "signal_plots", []) or []), None)
    wid = getattr(sp, "window_id", None)
    if wid is None:
        return False
    tree._ipf_result = result          # remember it for X/Y/Z re-colouring
    tree._ipf_direction = str(direction).lower()
    # The colour key rides on the map figures themselves (attach_ipf_projections
    # below, and attach_ipf_key for the single-window fallback) rather than
    # being emitted as its own `view="ipf_key"` figure.
    if session is None:
        attach_ipf_key(sp, result, direction)

    if session is not None:
        from spyde.actions.ipf_window import open_ipf_window
        attach_ipf_projections(tree, result, direction)
        return open_ipf_window(session, tree, result, direction) is not None

    ok = emit_ipf_3d(wid, result, direction, tree=tree)
    try:                               # native IPDF density heatmap (3rd toggle)
        from spyde.actions.ipf_density import emit_ipf_density
        emit_ipf_density(wid, result, direction)
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("ipf density attach failed: %s", e)
    return ok


def attach_ipf_point_selector(tree, result, direction: str = "z") -> None:
    """Add a white crosshair POINT SELECTOR to the IPF map's first plot. Picking a
    pixel shows that position's orientation on the IPF explorer window — marked
    on all four views, with the spheres rotated to face it.

    The pick FUNCTION is published as ``tree._ipf_pick_fn`` so the sibling
    projection views (IPF-X / IPF-Y and the ⌘-tiled comparison, wired by
    :func:`attach_ipf_projections`) drive the exact same interaction — the
    crosshair has to keep working whichever projection chip is showing."""
    sp = next(iter(getattr(tree, "signal_plots", []) or []), None)
    plot2d = getattr(sp, "_plot2d", None) if sp is not None else None
    wid = getattr(sp, "window_id", None)
    if plot2d is None or wid is None:
        log.warning("IPF point selector skipped: the map window has no live "
                    "2-D plot yet (plot2d=%r window_id=%r)", plot2d, wid)
        return
    try:
        ny, nx = int(result.nav_shape[0]), int(result.nav_shape[1])
        widget = plot2d.add_crosshair_widget(color="#ffffff")
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("ipf point selector init failed: %s", e)
        return
    tree._ipf_picker = widget
    tree._ipf_result = result
    # attach_ipf_3d runs first, so an explorer window exists by now unless this
    # tree uses the single-window layout.
    explorer_layout = getattr(tree, "_ipf_window", None) is not None

    def _pick(iy, ix):
        if not (0 <= iy < ny and 0 <= ix < nx):
            return
        res = getattr(tree, "_ipf_result", result)
        d = getattr(tree, "_ipf_direction", direction)
        # Two-window layout: the IPF explorer window owns every view, and it
        # both marks the orientation AND rotates its spheres to face it. Once
        # it is closed there is nothing left to mark.
        if explorer_layout:
            ctrl = getattr(tree, "_ipf_window", None)
            if ctrl is not None and not getattr(ctrl, "_closed", False):
                ctrl.show_orientation(iy, ix)
            return
        p3d = getattr(tree, "_ipf_p3d", None)
        if p3d is not None:
            # Camera-preserving: move the highlight on the existing 3-D figure in
            # place (a view-only push) rather than rebuilding the whole sphere.
            try:
                v = _as_orientation_map(res).ipf_xyz(iy, ix, 0, d)[0]
                p3d.set_highlight(float(v[0]), float(v[1]), float(v[2]),
                                  color="#ffffff", size=11)
                return
            except Exception as e:
                log.debug("in-place IPF highlight failed, rebuilding: %s", e)
        emit_ipf_3d(wid, res, d, (iy, ix), tree=tree)   # fallback: rebuild

    tree._ipf_pick_fn = _pick          # the sibling projection views call this

    def _on_pick(event=None):
        try:
            _pick(int(round(float(widget.cy))), int(round(float(widget.cx))))
        except Exception as e:
            log.debug("IPF pick from the map crosshair failed: %s", e)

    try:
        widget.add_event_handler(_on_pick, "pointer_up")
    except Exception as e:
        log.debug("wiring IPF point-selector pick handler failed: %s", e)


def ipf_set_direction(session, plot, payload) -> None:
    """Re-colour an IPF window's views by sample direction x | y | z (the IPF
    axis selector). The orientation result is cached on the tree by
    ``attach_ipf_3d``; works for raw-OM (`orientation_map`) and vector-OM
    (`vector_orientation`).

    The X/Y/Z buttons live on the IPF EXPLORER window (window 2), which is a
    BARE figure window — dispatch resolves ``plot=None`` there, so fall back to
    the window controller the dispatcher's injected ``window_id`` points at.
    """
    direction = str(payload.get("direction", "z")).lower()
    if direction not in ("x", "y", "z"):
        return
    tree = getattr(plot, "signal_tree", None)
    if tree is None:
        ctrl = None
        if session is not None:
            try:
                ctrl = session.controller_by_window_id(payload.get("window_id"))
            except Exception as e:
                log.debug("resolving IPF window controller failed: %s", e)
        if ctrl is not None and hasattr(ctrl, "set_direction"):
            ctrl.set_direction(direction)
        return
    result = tree_orientation_result(tree)
    if result is None:
        return
    try:
        om = _as_orientation_map(result)
        ipf = om.ipf_color_map(direction)                 # (ny,nx,3) uint8
        for sp in list(getattr(tree, "signal_plots", [])):
            try:
                sp.needs_auto_level = True
                sp.set_data(ipf)
            except Exception as e:
                log.debug("painting IPF map for new direction failed: %s", e)
        tree._ipf_direction = direction
        # Two-window layout: the explorer window owns the 3-D / density views.
        ctrl = getattr(tree, "_ipf_window", None)
        if ctrl is not None and not getattr(ctrl, "_closed", False):
            ctrl.set_direction(direction)
            return
        wid = getattr(plot, "window_id", None)
        if wid is not None:
            emit_ipf_3d(wid, result, direction, tree=tree)   # frontend replaces the old 3-D
            try:                                              # refresh density heatmap too
                from spyde.actions.ipf_density import emit_ipf_density
                emit_ipf_density(wid, result, direction)
            except Exception as e:
                log.debug("refreshing IPF density heatmap failed: %s", e)
    except Exception as e:
        import logging
        logging.getLogger(__name__).debug("ipf_set_direction failed: %s", e)
