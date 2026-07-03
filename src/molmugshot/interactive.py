"""Interactive two-pane angle explorer.

Left pane: the heavy-atom ball-and-stick skeleton projected onto the current
view frame, rendered like ``animate.py``'s top panel -- black bonds, atom
dots, halos (yellow for heteroatoms, red for carbons drawn linear) and the
live minimum-pairwise-distance score in the corner. Drag the background with
the left mouse button to rotate the frame (trackball: horizontal drag spins
about the screen-vertical axis, vertical drag about the screen-horizontal
axis). Drag an atom to move it within the screen plane (perpendicular to the
view direction, depth held fixed); a "Reset to conformer" button restores the
original geometry.

Right pane: the ACS semi-3D drawing (``draw_acs_rdkit.render_view``) of that
exact angle, with depth-cued bonds. RDKit -> SVG -> PNG is too slow to run on
every motion event, so the right pane redraws when the mouse button is
released; the left pane updates live during the drag.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image
from rdkit import Chem

from molmugshot.draw_acs_rdkit import render_view
from molmugshot.principal_view import (
    ViewResult,
    _rodrigues,
    closest_pair_push,
    heavy_atom_coords,
    linear_carbon_mask,
    min_pairwise_distance,
    project,
)

# Halo styling, matched to animate.py.
_HETERO_FACE = (1.0, 0.95, 0.0, 0.35)
_HETERO_EDGE = (1.0, 0.8, 0.0, 0.6)
_LINEAR_FACE = (1.0, 0.0, 0.0, 0.30)
_LINEAR_EDGE = (0.8, 0.0, 0.0, 0.7)

_DRAG_SENSITIVITY = 0.01  # radians of rotation per pixel of mouse drag


def _orthonormalize(axes: np.ndarray) -> np.ndarray:
    """Snap a near-orthonormal frame back to the closest right-handed rotation,
    cancelling the floating-point drift that accumulates over many incremental
    drag rotations.
    """
    u, _s, vt = np.linalg.svd(axes)
    r = u @ vt
    if np.linalg.det(r) < 0:
        r[2] = -r[2]
    return r


def _heavy_bonds(mol: Chem.Mol) -> list[tuple[int, int]]:
    """Bonds between heavy atoms, as index pairs into the heavy-atom ordering
    used by ``heavy_atom_coords`` (i.e. with hydrogens removed).
    """
    heavy_indices = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    heavy_pos = {orig: k for k, orig in enumerate(heavy_indices)}
    return [
        (heavy_pos[b.GetBeginAtomIdx()], heavy_pos[b.GetEndAtomIdx()])
        for b in mol.GetBonds()
        if b.GetBeginAtomIdx() in heavy_pos and b.GetEndAtomIdx() in heavy_pos
    ]


def launch_interactive(
    mol_3d: Chem.Mol,
    frame0: np.ndarray,
    is_hetero: np.ndarray,
    *,
    halo_radius: float = 0.5,
    render_kwargs: dict | None = None,
    save_dpi: int = 360,
) -> None:
    """Open the interactive two-pane window for ``mol_3d`` starting at the view
    frame ``frame0`` (a (3, 3) array whose rows are r1, r2, r3).

    ``is_hetero`` is the per-heavy-atom hetero/label mask used for halos and
    the score; ``render_kwargs`` are forwarded verbatim to ``render_view`` for
    the right pane. ``save_dpi`` is the resolution used by the "Save Mugshot"
    button (independent of the higher live-preview dpi in ``render_kwargs``).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle, FancyArrowPatch
    from matplotlib.widgets import Button

    render_kwargs = render_kwargs or {}

    heavy = heavy_atom_coords(mol_3d)
    heavy_bonds = _heavy_bonds(mol_3d)
    n_heavy = len(heavy)

    # Heavy-atom k <-> original atom index, so an atom dragged in the left pane
    # can also be written back to mol_3d's conformer (which the right pane
    # renders). Snapshot the starting geometry for the reset button.
    heavy_indices = [a.GetIdx() for a in mol_3d.GetAtoms() if a.GetAtomicNum() != 1]
    heavy_coord_count = [
        sum(
            1
            for nb in mol_3d.GetAtomWithIdx(gi).GetNeighbors()
            if nb.GetAtomicNum() != 1
        )
        for gi in heavy_indices
    ]
    conf = mol_3d.GetConformer()
    heavy_original = heavy.copy()
    orig_conf = np.array(
        [list(conf.GetAtomPosition(i)) for i in range(mol_3d.GetNumAtoms())]
    )

    # Fixed, symmetric limits sized to the molecule's radius so the skeleton
    # never clips and the frame doesn't jitter while rotating.
    centered = heavy - heavy.mean(axis=0)
    r_max = float(np.linalg.norm(centered, axis=1).max())
    lim = r_max * 1.15
    grad_arrow_len = 0.18 * lim  # data-unit length of the gradient arrow(s)

    state = {"axes": frame0.copy(), "drag": None, "drag_atom": None}

    fig, (ax_mol, ax_draw) = plt.subplots(1, 2, figsize=(12, 6))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("molmugshot - interactive")

    # --- Left pane: ball-and-stick skeleton ---------------------------------
    ax_mol.set_aspect("equal")
    ax_mol.set_xlim(-lim, lim)
    ax_mol.set_ylim(-lim, lim)
    ax_mol.set_xticks([])
    ax_mol.set_yticks([])
    ax_mol.set_title("drag background to rotate · drag an atom to move it")

    bond_lines = [
        ax_mol.plot([], [], "-", color="black", lw=1.5, zorder=4)[0]
        for _ in heavy_bonds
    ]
    atom_scatter = ax_mol.scatter([], [], s=30, color="#1f77b4", zorder=5)
    halo_patches = [
        Circle(
            (0.0, 0.0),
            radius=halo_radius,
            facecolor=_HETERO_FACE if is_hetero[k] else _LINEAR_FACE,
            edgecolor=_HETERO_EDGE if is_hetero[k] else _LINEAR_EDGE,
            linewidth=0.8,
            zorder=3,
            visible=False,
        )
        for k in range(n_heavy)
    ]
    for patch in halo_patches:
        ax_mol.add_patch(patch)

    # Red gradient arrow(s): the push the relax step would apply to the closest
    # pair. Up to two (the tie case, when both atoms move). Hidden until placed.
    grad_arrows = [
        FancyArrowPatch(
            (0.0, 0.0),
            (0.0, 0.0),
            arrowstyle="-|>",
            mutation_scale=14,
            color="red",
            linewidth=2.0,
            zorder=7,
            visible=False,
        )
        for _ in range(2)
    ]
    for arrow in grad_arrows:
        ax_mol.add_patch(arrow)

    score_text = ax_mol.text(
        0.02,
        0.98,
        "",
        transform=ax_mol.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        family="monospace",
        bbox={
            "boxstyle": "round",
            "facecolor": "white",
            "alpha": 0.7,
            "edgecolor": "0.7",
        },
        zorder=6,
    )

    ax_mol.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=8,
                markerfacecolor=_HETERO_FACE,
                markeredgecolor=_HETERO_EDGE,
                label="hetero atom",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=8,
                markerfacecolor=_LINEAR_FACE,
                markeredgecolor=_LINEAR_EDGE,
                label="linear carbon",
            ),
        ],
        loc="upper right",
        fontsize=7,
        framealpha=0.85,
        handlelength=1.2,
    )

    # --- Right pane: ACS semi-3D drawing ------------------------------------
    ax_draw.set_xticks([])
    ax_draw.set_yticks([])
    ax_draw.set_title("ACS semi-3D drawing")
    draw_artist = ax_draw.imshow(np.ones((10, 10, 4)))

    def update_left() -> None:
        proj = project(heavy, state["axes"])[:, :2]
        linear = linear_carbon_mask(mol_3d, proj)
        halo_mask = is_hetero | linear
        score = min_pairwise_distance(
            proj, halo_mask=halo_mask, halo_radius=halo_radius
        )
        atom_scatter.set_offsets(proj)
        for line, (a, b) in zip(bond_lines, heavy_bonds, strict=True):
            line.set_data([proj[a, 0], proj[b, 0]], [proj[a, 1], proj[b, 1]])
        for k, patch in enumerate(halo_patches):
            patch.center = (proj[k, 0], proj[k, 1])
            patch.set_visible(bool(halo_mask[k]))
            if linear[k] and not is_hetero[k]:
                patch.set_facecolor(_LINEAR_FACE)
                patch.set_edgecolor(_LINEAR_EDGE)
        # Red arrow(s) along the score gradient on the closest pair.
        movers = closest_pair_push(proj, heavy_coord_count, halo_mask, halo_radius)
        for arrow in grad_arrows:
            arrow.set_visible(False)
        for arrow, (k, dirn) in zip(grad_arrows, movers, strict=False):
            base = proj[k]
            tip = base + dirn * grad_arrow_len
            arrow.set_positions((base[0], base[1]), (tip[0], tip[1]))
            arrow.set_visible(True)
        score_text.set_text(f"score: {score:.3f}")
        fig.canvas.draw_idle()

    def _current_view() -> ViewResult:
        # render_view's depth cue treats the smallest r3 as nearest (thickest
        # bonds), but the left pane projects with +r3 toward the viewer. Negate
        # r3 only for the drawing so the two panes agree: x and y are unchanged
        # (they use rows 0 and 1), only the depth axis flips, so front atoms get
        # the bold bonds. The frame goes left-handed, which view_with_depth
        # tolerates (it only projects).
        draw_axes = state["axes"].copy()
        draw_axes[2] = -draw_axes[2]
        return ViewResult(
            axes=draw_axes, min_distance=0.0, tilt_deg=0.0, inplane_angle_deg=0.0
        )

    def update_right() -> None:
        ax_draw.set_title("rendering...")
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        _svg, png = render_view(mol_3d, _current_view(), **render_kwargs)
        img = np.asarray(Image.open(BytesIO(png)))
        draw_artist.set_data(img)
        draw_artist.set_extent((0, img.shape[1], img.shape[0], 0))
        ax_draw.set_xlim(0, img.shape[1])
        ax_draw.set_ylim(img.shape[0], 0)
        ax_draw.set_title("ACS semi-3D drawing")
        fig.canvas.draw_idle()

    def on_press(event):
        if event.inaxes is not ax_mol or event.button != 1 or event.xdata is None:
            return
        # If the press lands on an atom, drag that atom; otherwise rotate.
        proj = project(heavy, state["axes"])[:, :2]
        dists = np.hypot(proj[:, 0] - event.xdata, proj[:, 1] - event.ydata)
        nearest = int(np.argmin(dists))
        if dists[nearest] <= halo_radius:
            state["drag_atom"] = nearest
        else:
            state["drag"] = (event.x, event.y)

    def on_motion(event):
        if state["drag_atom"] is not None:
            if event.xdata is None or event.ydata is None:
                return
            k = state["drag_atom"]
            axes = state["axes"]
            # Move the atom within the screen plane (r1, r2) to follow the
            # cursor, leaving its depth (r3) untouched. project() re-centers on
            # the heavy centroid, so moving one of n atoms shifts that centroid
            # by 1/n of the move; scale by n/(n-1) to cancel it and keep the
            # atom exactly under the cursor. The same world-space shift is
            # written to mol_3d's conformer so the right pane matches.
            cur = project(heavy, axes)[k, :2]
            scale = n_heavy / (n_heavy - 1) if n_heavy > 1 else 1.0
            ds_x = (event.xdata - cur[0]) * scale
            ds_y = (event.ydata - cur[1]) * scale
            delta = ds_x * axes[0] + ds_y * axes[1]
            heavy[k] += delta
            p = conf.GetAtomPosition(heavy_indices[k])
            conf.SetAtomPosition(
                heavy_indices[k], (p.x + delta[0], p.y + delta[1], p.z + delta[2])
            )
            update_left()
            return
        if state["drag"] is None or event.x is None or event.y is None:
            return
        x0, y0 = state["drag"]
        dx = event.x - x0
        dy = event.y - y0
        state["drag"] = (event.x, event.y)
        axes = state["axes"]
        # Rotate the frame about its own screen-vertical axis (r2) for
        # horizontal drags and screen-horizontal axis (r1) for vertical drags.
        rot = _rodrigues(axes[1], -dx * _DRAG_SENSITIVITY) @ _rodrigues(
            axes[0], dy * _DRAG_SENSITIVITY
        )
        state["axes"] = _orthonormalize((rot @ axes.T).T)
        update_left()

    def on_release(event):
        if state["drag"] is not None or state["drag_atom"] is not None:
            state["drag"] = None
            state["drag_atom"] = None
            update_right()

    def on_reset(_event):
        heavy[:] = heavy_original
        for i in range(mol_3d.GetNumAtoms()):
            conf.SetAtomPosition(i, tuple(orig_conf[i]))
        update_left()
        update_right()

    def on_reset_view(_event):
        # Restore the view angle to the algorithm's best frame (geometry kept).
        state["axes"] = frame0.copy()
        update_left()
        update_right()

    def on_save(_event):
        # Render the current view at the normal (save) dpi and write it out.
        save_kwargs = {**render_kwargs, "dpi": save_dpi}
        _svg, png = render_view(mol_3d, _current_view(), **save_kwargs)
        out_path = "interactive_mugshot.png"
        with open(out_path, "wb") as f:
            f.write(png)
        print(f"saved {out_path}")

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)

    fig.tight_layout(rect=(0, 0.07, 1, 1))
    # Keep references on `state` so the buttons stay responsive.
    ax_reset = fig.add_axes((0.02, 0.015, 0.22, 0.045))
    state["reset_button"] = Button(ax_reset, "Reset to conformer")
    state["reset_button"].on_clicked(on_reset)
    ax_reset_view = fig.add_axes((0.26, 0.015, 0.22, 0.045))
    state["reset_view_button"] = Button(ax_reset_view, "Reset view angle")
    state["reset_view_button"].on_clicked(on_reset_view)
    ax_save = fig.add_axes((0.50, 0.015, 0.22, 0.045))
    state["save_button"] = Button(ax_save, "Save Mugshot")
    state["save_button"].on_clicked(on_save)

    update_left()
    update_right()
    plt.show()
