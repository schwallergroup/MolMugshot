"""Interactive two-pane angle explorer.

Left pane: the heavy-atom ball-and-stick skeleton projected onto the current
view frame, rendered like ``animate.py``'s top panel -- black bonds, atom
dots, halos (yellow for heteroatoms, red for carbons drawn linear) and the
live minimum-pairwise-distance score in the corner. Drag with the left mouse
button to rotate the frame (trackball: horizontal drag spins about the
screen-vertical axis, vertical drag about the screen-horizontal axis).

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
) -> None:
    """Open the interactive two-pane window for ``mol_3d`` starting at the view
    frame ``frame0`` (a (3, 3) array whose rows are r1, r2, r3).

    ``is_hetero`` is the per-heavy-atom hetero/label mask used for halos and
    the score; ``render_kwargs`` are forwarded verbatim to ``render_view`` for
    the right pane.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    render_kwargs = render_kwargs or {}

    heavy = heavy_atom_coords(mol_3d)
    heavy_bonds = _heavy_bonds(mol_3d)
    n_heavy = len(heavy)

    # Fixed, symmetric limits sized to the molecule's radius so the skeleton
    # never clips and the frame doesn't jitter while rotating.
    centered = heavy - heavy.mean(axis=0)
    r_max = float(np.linalg.norm(centered, axis=1).max())
    lim = r_max * 1.15

    state = {"axes": frame0.copy(), "drag": None}

    fig, (ax_mol, ax_draw) = plt.subplots(1, 2, figsize=(12, 6))
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title("molmugshot - interactive")

    # --- Left pane: ball-and-stick skeleton ---------------------------------
    ax_mol.set_aspect("equal")
    ax_mol.set_xlim(-lim, lim)
    ax_mol.set_ylim(-lim, lim)
    ax_mol.set_xticks([])
    ax_mol.set_yticks([])
    ax_mol.set_title("drag to rotate")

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
        score_text.set_text(f"score: {score:.3f}")
        fig.canvas.draw_idle()

    def update_right() -> None:
        ax_draw.set_title("rendering...")
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        # render_view's depth cue treats the smallest r3 as nearest (thickest
        # bonds), but the left pane projects with +r3 toward the viewer. Negate
        # r3 only for the drawing so the two panes agree: x and y are unchanged
        # (they use rows 0 and 1), only the depth axis flips, so front atoms get
        # the bold bonds. The frame goes left-handed, which view_with_depth
        # tolerates (it only projects).
        draw_axes = state["axes"].copy()
        draw_axes[2] = -draw_axes[2]
        view = ViewResult(
            axes=draw_axes, min_distance=0.0, tilt_deg=0.0, inplane_angle_deg=0.0
        )
        _svg, png = render_view(mol_3d, view, **render_kwargs)
        img = np.asarray(Image.open(BytesIO(png)))
        draw_artist.set_data(img)
        draw_artist.set_extent((0, img.shape[1], img.shape[0], 0))
        ax_draw.set_xlim(0, img.shape[1])
        ax_draw.set_ylim(img.shape[0], 0)
        ax_draw.set_title("ACS semi-3D drawing")
        fig.canvas.draw_idle()

    def on_press(event):
        if event.inaxes is ax_mol and event.button == 1:
            state["drag"] = (event.x, event.y)

    def on_motion(event):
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
        if state["drag"] is not None:
            state["drag"] = None
            update_right()

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("button_release_event", on_release)

    fig.tight_layout()
    update_left()
    update_right()
    plt.show()
