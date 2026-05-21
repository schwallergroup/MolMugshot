"""Animate the spiral-view search.

Produces a GIF with two panels:
    - top: the molecule's heavy-atom skeleton projected onto the current
      candidate (r1, r2) frame from the spiral search;
    - bottom: the minimum pairwise 2D heavy-atom distance for each spiral
      sample, drawn progressively over time.
"""

from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from rdkit import Chem

from molmugshot.principal_view import (
    embed_3d,
    heavy_atom_coords,
    heavy_atom_is_hetero,
    linear_carbon_mask,
    min_pairwise_distance,
    principal_axes,
    project,
    view_axes,
)


def animate_spiral(
    smiles: str,
    output_path: str = "spiral.mp4",
    *,
    fps: int = 60,
    duration_s: float = 5.0,
    hold_best_s: float = 1.5,
    n_spiral_samples: int = 300,
    max_tilt_deg: float | None = None,
    n_turns: float = 5.0,
    method: str = "fibonacci",
    halo_radius: float = 0.25,
    seed: int = 22,
    force_field: str = "MMFF94s",
    figsize: tuple[float, float] = (5.0, 7.0),
    dpi: int = 400,
) -> str:
    """Render an animation of the spiral search for the given SMILES.

    The writer is chosen from the extension: ``.mp4`` uses FFMpegWriter
    (recommended, exact fps), ``.gif`` uses PillowWriter (GIF format caps
    effective fps near 50). Number of frames is ``int(fps * duration_s)``.
    """
    # Spiral phase lasts exactly ``duration_s``. Each playback frame is mapped
    # to a sample index by proportional indexing, so samples are skipped when
    # there are more of them than frames (e.g. 1000 samples for a 10 s @ 30 fps
    # animation) and repeated when there are fewer.
    n_spiral_frames = max(1, round(fps * duration_s))
    n_hold = round(fps * hold_best_s)
    n_frames = n_spiral_frames + n_hold

    mol_3d = embed_3d(Chem.MolFromSmiles(smiles), seed=seed, force_field=force_field)
    heavy = heavy_atom_coords(mol_3d)
    is_hetero = heavy_atom_is_hetero(mol_3d)
    axes, _ = principal_axes(heavy)

    # Heavy-atom index map (original idx -> position in `heavy`).
    heavy_indices = [a.GetIdx() for a in mol_3d.GetAtoms() if a.GetAtomicNum() != 1]
    heavy_pos = {orig: k for k, orig in enumerate(heavy_indices)}
    heavy_bonds = [
        (heavy_pos[b.GetBeginAtomIdx()], heavy_pos[b.GetEndAtomIdx()])
        for b in mol_3d.GetBonds()
        if b.GetBeginAtomIdx() in heavy_pos and b.GetEndAtomIdx() in heavy_pos
    ]

    frames = list(
        view_axes(axes, max_tilt_deg, n_spiral_samples, method=method, n_turns=n_turns)
    )
    # Reorder Fibonacci samples for a smooth visualization: greedy nearest
    # neighbor on r3 directions, starting from the untilted frame (index 0).
    # The spiral is already smooth by construction, so leave it alone.
    if method == "fibonacci" and len(frames) > 2:
        r3s = np.stack([f[2] for f in frames])
        n = len(frames)
        remaining = np.ones(n, dtype=bool)
        order = np.empty(n, dtype=int)
        order[0] = 0
        remaining[0] = False
        current = r3s[0]
        for step in range(1, n):
            # Cosine distance is monotonic in angular distance on the unit sphere.
            sims = r3s @ current
            sims[~remaining] = -np.inf
            j = int(np.argmax(sims))
            order[step] = j
            remaining[j] = False
            current = r3s[j]
        frames = [frames[i] for i in order]
    projections = [project(heavy, f)[:, :2] for f in frames]
    # Per-frame linear-carbon masks (depend on the 2D projection).
    linear_masks = [linear_carbon_mask(mol_3d, p) for p in projections]
    halo_masks = [is_hetero | lc for lc in linear_masks]
    min_distances = np.array(
        [
            min_pairwise_distance(p, halo_mask=m, halo_radius=halo_radius)
            for p, m in zip(projections, halo_masks, strict=True)
        ]
    )

    # Fixed axis limits for the molecule panel: take the union extent.
    all_xy = np.concatenate(projections, axis=0)
    pad = 0.15 * (all_xy.max(axis=0) - all_xy.min(axis=0)).max()
    xlim = (all_xy[:, 0].min() - pad, all_xy[:, 0].max() + pad)
    ylim = (all_xy[:, 1].min() - pad, all_xy[:, 1].max() + pad)

    fig, (ax_mol, ax_plot) = plt.subplots(
        2, 1, figsize=figsize, dpi=dpi, gridspec_kw={"height_ratios": [3, 1]}
    )

    ax_mol.set_aspect("equal")
    ax_mol.set_xlim(xlim)
    ax_mol.set_ylim(ylim)
    ax_mol.set_xticks([])
    ax_mol.set_yticks([])
    ax_mol.set_title("2D projection")

    # Translucent green ghost of the optimal projection, always visible.
    best_idx = int(np.argmax(min_distances))
    best_proj = projections[best_idx]
    ghost_color = (0.0, 1.0, 0.0, 0x44 / 0xFF)
    for a, b in heavy_bonds:
        ax_mol.plot(
            [best_proj[a, 0], best_proj[b, 0]],
            [best_proj[a, 1], best_proj[b, 1]],
            "-",
            color=ghost_color,
            lw=2.5,
            zorder=1,
        )
    ax_mol.scatter(
        best_proj[:, 0],
        best_proj[:, 1],
        s=40,
        color=ghost_color,
        zorder=2,
    )

    bond_lines = [
        ax_mol.plot([], [], "-", color="black", lw=1.5, zorder=4)[0]
        for _ in heavy_bonds
    ]
    atom_scatter = ax_mol.scatter([], [], s=30, color="#1f77b4", zorder=5)

    # One halo patch per heavy atom; visible only when that atom carries a
    # halo in the current frame. Yellow = hetero atom (always on), red =
    # carbon drawn linear in this projection (flicks on/off per frame).
    hetero_face = (1.0, 0.95, 0.0, 0.35)
    hetero_edge = (1.0, 0.8, 0.0, 0.6)
    linear_face = (1.0, 0.0, 0.0, 0.30)
    linear_edge = (0.8, 0.0, 0.0, 0.7)
    halo_patches = [
        Circle(
            (0.0, 0.0),
            radius=halo_radius,
            facecolor=hetero_face if is_hetero[k] else linear_face,
            edgecolor=hetero_edge if is_hetero[k] else linear_edge,
            linewidth=0.8,
            zorder=3,
            visible=False,
        )
        for k in range(len(heavy))
    ]
    for patch in halo_patches:
        ax_mol.add_patch(patch)

    # Default neutral border; turns green on the best frame.
    default_spine_color = "0.7"
    default_spine_lw = 0.8
    for spine in ax_mol.spines.values():
        spine.set_edgecolor(default_spine_color)
        spine.set_linewidth(default_spine_lw)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=8,
            markerfacecolor=hetero_face,
            markeredgecolor=hetero_edge,
            label="hetero atom",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=8,
            markerfacecolor=linear_face,
            markeredgecolor=linear_edge,
            label="linear carbon",
        ),
        Line2D(
            [0],
            [0],
            color=ghost_color,
            lw=2.5,
            label="best projection",
        ),
    ]
    ax_mol.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=6,
        framealpha=0.85,
        handlelength=1.2,
        borderpad=0.4,
        labelspacing=0.3,
    )

    ax_plot.set_xlim(0, n_spiral_samples - 1)
    ax_plot.set_ylim(min_distances.min() * 0.95, min_distances.max() * 1.05)
    ax_plot.set_xlabel("angle sample")
    ax_plot.set_ylabel("min 2D heavy-atom distance")
    (line_plot,) = ax_plot.plot([], [], color="#d62728", lw=1.5)
    (marker,) = ax_plot.plot([], [], "o", color="#d62728", ms=5)
    ax_plot.axvline(best_idx, color="gray", ls="--", lw=0.8, alpha=0.6)
    ax_plot.axhline(min_distances[best_idx], color="gray", ls="--", lw=0.8, alpha=0.6)
    ax_plot.axhline(0, color="gray", lw=0.25)

    fig.tight_layout()

    def update(i: int):
        # Map playback frame to spiral sample; freeze on best during the hold.
        if i >= n_spiral_frames:
            j = best_idx
        else:
            j = min(
                int(i * n_spiral_samples / n_spiral_frames),
                n_spiral_samples - 1,
            )
        proj = projections[j]
        mask = halo_masks[j]
        linear_now = linear_masks[j]
        atom_scatter.set_offsets(proj)
        for line, (a, b) in zip(bond_lines, heavy_bonds, strict=True):
            line.set_data([proj[a, 0], proj[b, 0]], [proj[a, 1], proj[b, 1]])
        for k, patch in enumerate(halo_patches):
            patch.center = (proj[k, 0], proj[k, 1])
            patch.set_visible(bool(mask[k]))
            if linear_now[k] and not is_hetero[k]:
                patch.set_facecolor(linear_face)
                patch.set_edgecolor(linear_edge)
        line_plot.set_data(np.arange(j + 1), min_distances[: j + 1])
        marker.set_data([j], [min_distances[j]])
        return (
            *bond_lines,
            atom_scatter,
            *halo_patches,
            line_plot,
            marker,
            *ax_mol.spines.values(),
        )

    # blit=False so spine color/width changes redraw correctly each frame.
    anim = FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps, blit=False)
    if output_path.lower().endswith(".gif"):
        writer = PillowWriter(fps=fps)
    else:
        writer = FFMpegWriter(fps=fps, bitrate=4000, codec="libx264")
    anim.save(output_path, writer=writer)
    plt.close(fig)
    return output_path
