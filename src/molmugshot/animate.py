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
    heavy_atom_is_terminal,
    linear_carbon_mask,
    min_pairwise_distance,
    principal_axes,
    project,
    refine_dihedrals_for_view,
    relax_layout_for_view,
    view_axes,
)

_State = tuple[np.ndarray, np.ndarray, np.ndarray, float]


def _post_search_states(
    mol_3d: Chem.Mol,
    best_frame: np.ndarray,
    best_score: float,
    is_hetero: np.ndarray,
    *,
    halo_radius: float,
    refine_min_distance_threshold: float,
    relax_min_distance_threshold: float,
    relax_step_size: float,
    max_relax_steps: int,
    max_dihedral_refinements: int,
    seed: int,
    include_mask: np.ndarray | None = None,
) -> tuple[list[_State], list[_State]]:
    """Run dihedral refinement then layout relaxation on a copy of ``mol_3d``
    under ``best_frame``, recording a geometry snapshot per step.

    Returns ``(rot_states, relax_states)``; each is a list of
    ``(proj, linear_mask, halo_mask, score)`` snapshots projected onto
    ``best_frame``, and is empty if that phase changed nothing (so the caller
    can append it only if it ran).
    """

    def state(geo: np.ndarray) -> _State:
        p = project(geo, best_frame)[:, :2]
        lc = linear_carbon_mask(mol_3d, p)
        hm = is_hetero | lc
        s = min_pairwise_distance(p, halo_mask=hm, halo_radius=halo_radius)
        return p, lc, hm, s

    mol_work = Chem.Mol(mol_3d)
    rot_states: list[_State] = []
    if best_score < refine_min_distance_threshold:
        rec = [heavy_atom_coords(mol_work)]
        refine_dihedrals_for_view(
            mol_work,
            best_frame,
            halo_radius=halo_radius,
            is_hetero=is_hetero,
            n_iterations=max_dihedral_refinements,
            seed=seed,
            verbose=False,
            record=rec,
            include_mask=include_mask,
        )
        if len(rec) > 1:
            rot_states = [state(g) for g in rec]

    # Gate relaxation on the full all-atom score (state() ignores include_mask),
    # so terminal overlaps still trigger it even when the frame was aligned on
    # the core only.
    post_full = (
        rot_states[-1][3] if rot_states else state(heavy_atom_coords(mol_work))[3]
    )
    relax_states: list[_State] = []
    if relax_min_distance_threshold > 0 and post_full < relax_min_distance_threshold:
        rec = [heavy_atom_coords(mol_work)]
        relax_layout_for_view(
            mol_work,
            best_frame,
            target_min_distance=relax_min_distance_threshold,
            step_size=relax_step_size,
            max_steps=max_relax_steps,
            halo_radius=halo_radius,
            is_hetero=is_hetero,
            verbose=False,
            record=rec,
        )
        if len(rec) > 1:
            relax_states = [state(g) for g in rec]

    return rot_states, relax_states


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
    refine_duration_s: float = 3.0,
    relax_duration_s: float = 3.0,
    refine_min_distance_threshold: float = 0.2,
    relax_min_distance_threshold: float = 0.4,
    relax_step_size: float = 0.01,
    max_relax_steps: int = 300,
    max_dihedral_refinements: int = 50,
    ignore_terminal: bool = False,
    figsize: tuple[float, float] = (5.0, 7.0),
    dpi: int = 400,
) -> str:
    """Render an animation of the spiral search for the given SMILES.

    The writer is chosen from the extension: ``.mp4`` uses FFMpegWriter
    (recommended, exact fps), ``.gif`` uses PillowWriter (GIF format caps
    effective fps near 50).

    After the spiral search and the hold on the best frame, two further phases
    are appended *if they change anything*: a bond-rotation phase (dihedral
    refinement under the best frame, shown when the best score is below
    ``refine_min_distance_threshold``) and a layout-relaxation phase (gradient
    nudge, shown when still below ``relax_min_distance_threshold``). The bottom
    panel shows one continuous score-vs-progress curve spanning all phases.
    """
    # Spiral phase lasts exactly ``duration_s``. Each playback frame is mapped
    # to a sample index by proportional indexing, so samples are skipped when
    # there are more of them than frames (e.g. 1000 samples for a 10 s @ 30 fps
    # animation) and repeated when there are fewer.
    n_spiral_frames = max(1, round(fps * duration_s))
    n_hold = round(fps * hold_best_s)

    mol_3d = embed_3d(Chem.MolFromSmiles(smiles), seed=seed, force_field=force_field)
    heavy = heavy_atom_coords(mol_3d)
    is_hetero = heavy_atom_is_hetero(mol_3d)
    include_mask = ~heavy_atom_is_terminal(mol_3d) if ignore_terminal else None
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
    # Reorder Fibonacci samples for a smooth visualization. Greedy nearest
    # neighbor on r3 directions seeds an open Hamiltonian path starting at the
    # untilted frame (index 0); 2-opt then removes the long "leftover" jumps
    # greedy leaves near the tail. The spiral method is already smooth by
    # construction, so leave it alone.
    if method == "fibonacci" and len(frames) > 2:
        r3s = np.stack([f[2] for f in frames])
        n = len(frames)
        # Start at the outer rim (most-tilted sample, farthest from the pole
        # at index 0). The path then spirals inward, which follows the
        # Fibonacci lattice's natural structure and avoids the arbitrary
        # initial direction greedy has to commit to when starting at the pole.
        start = int(np.argmin(r3s @ r3s[0]))
        remaining = np.ones(n, dtype=bool)
        order = np.empty(n, dtype=int)
        order[0] = start
        remaining[start] = False
        current = r3s[start]
        for step in range(1, n):
            # Cosine distance is monotonic in angular distance on the unit sphere.
            sims = r3s @ current
            sims[~remaining] = -np.inf
            j = int(np.argmax(sims))
            order[step] = j
            remaining[j] = False
            current = r3s[j]

        # 2-opt + Or-opt polish on the open path. Angular distance via
        # arccos(clip(dot)). Position 0 is pinned; moves only touch positions
        # >= 1. We alternate the two until neither improves: 2-opt fixes edge
        # crossings, Or-opt relocates 1-3 node chains stuck in the wrong
        # place (something 2-opt can't do).
        dots = np.clip(r3s @ r3s.T, -1.0, 1.0)
        dist = np.arccos(dots)

        def two_opt_pass(order: np.ndarray) -> bool:
            improved = False
            for i in range(1, n - 2):
                a, b = order[i - 1], order[i]
                d_ab = dist[a, b]
                cs = order[i + 1 : n - 1]
                ds = order[i + 2 : n]
                delta = (dist[a, cs] + dist[b, ds]) - (d_ab + dist[cs, ds])
                k = int(np.argmin(delta))
                if delta[k] < -1e-12:
                    j = i + 1 + k
                    order[i : j + 1] = order[i : j + 1][::-1]
                    improved = True
            return improved

        def or_opt_pass(order: np.ndarray) -> tuple[np.ndarray, bool]:
            # For segment lengths 1, 2, 3: try lifting each segment out and
            # reinserting it elsewhere (forward or reversed). Position 0 is
            # never part of a moved segment.
            improved_any = False
            for seg_len in (1, 2, 3):
                i = 1
                while i + seg_len <= n:
                    seg = order[i : i + seg_len]
                    head, tail = seg[0], seg[-1]
                    prev_node = order[i - 1]
                    if i + seg_len < n:
                        next_node = order[i + seg_len]
                        removal_gain = (
                            dist[prev_node, head]
                            + dist[tail, next_node]
                            - dist[prev_node, next_node]
                        )
                    else:
                        removal_gain = dist[prev_node, head]

                    without = np.concatenate([order[:i], order[i + seg_len :]])
                    m = n - seg_len  # = len(without)
                    # Insert after position k in `without`, for k in [0, m-1].
                    # k = i-1 reproduces the current placement; forbid it.
                    a_arr = without
                    d_a_head = dist[head, a_arr]
                    d_a_tail = dist[tail, a_arr]  # reversed segment: first=tail
                    d_tail_b = np.zeros(m)
                    d_head_b = np.zeros(m)
                    d_ab = np.zeros(m)
                    if m > 1:
                        b_arr = without[1:]
                        d_tail_b[:-1] = dist[tail, b_arr]
                        d_head_b[:-1] = dist[head, b_arr]
                        d_ab[:-1] = dist[a_arr[:-1], b_arr]
                    insert_fwd = d_a_head + d_tail_b - d_ab
                    insert_rev = d_a_tail + d_head_b - d_ab
                    forbid = i - 1
                    if 0 <= forbid < m:
                        insert_fwd[forbid] = np.inf
                        insert_rev[forbid] = np.inf

                    k_fwd = int(np.argmin(insert_fwd))
                    k_rev = int(np.argmin(insert_rev))
                    if insert_fwd[k_fwd] <= insert_rev[k_rev]:
                        best_cost, best_k, reverse = insert_fwd[k_fwd], k_fwd, False
                    else:
                        best_cost, best_k, reverse = insert_rev[k_rev], k_rev, True

                    if best_cost - removal_gain < -1e-12:
                        new_seg = seg[::-1] if reverse else seg
                        order = np.concatenate(
                            [without[: best_k + 1], new_seg, without[best_k + 1 :]]
                        )
                        improved_any = True
                        # Don't advance i: the segment at position i is now different.
                    else:
                        i += 1
            return order, improved_any

        while True:
            changed = False
            while two_opt_pass(order):
                changed = True
            order, or_changed = or_opt_pass(order)
            if not (changed or or_changed):
                break
        frames = [frames[i] for i in order]
    projections = [project(heavy, f)[:, :2] for f in frames]
    # Per-frame linear-carbon masks (depend on the 2D projection).
    linear_masks = [linear_carbon_mask(mol_3d, p) for p in projections]
    halo_masks = [is_hetero | lc for lc in linear_masks]
    min_distances = np.array(
        [
            min_pairwise_distance(
                p, halo_mask=m, halo_radius=halo_radius, include_mask=include_mask
            )
            for p, m in zip(projections, halo_masks, strict=True)
        ]
    )

    best_idx = int(np.argmax(min_distances))
    best_frame = frames[best_idx]
    best_score = float(min_distances[best_idx])

    # Appended phases: dihedral refinement then layout relaxation, each kept
    # only if it actually moved atoms. See _post_search_states.
    rot_states, relax_states = _post_search_states(
        mol_3d,
        best_frame,
        best_score,
        is_hetero,
        halo_radius=halo_radius,
        refine_min_distance_threshold=refine_min_distance_threshold,
        relax_min_distance_threshold=relax_min_distance_threshold,
        relax_step_size=relax_step_size,
        max_relax_steps=max_relax_steps,
        max_dihedral_refinements=max_dihedral_refinements,
        seed=seed,
        include_mask=include_mask,
    )
    rot_scores = np.array([st[3] for st in rot_states])
    relax_scores = np.array([st[3] for st in relax_states])
    n_rot, n_relax = len(rot_states), len(relax_states)

    # Fixed axis limits for the molecule panel: union extent over every state.
    all_xy = np.concatenate(
        [*projections, *(st[0] for st in rot_states), *(st[0] for st in relax_states)],
        axis=0,
    )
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

    # Unified score-over-time curve: spiral samples, then rotation steps, then
    # relaxation steps, laid out on one contiguous integer progress axis.
    S = n_spiral_samples
    n_states = S + n_rot + n_relax
    all_scores = np.concatenate([min_distances, rot_scores, relax_scores])
    ax_plot.set_xlim(0, max(n_states - 1, 1))
    ax_plot.set_ylim(all_scores.min() * 0.95, all_scores.max() * 1.05)
    ax_plot.set_xlabel("progress: search -> refine -> relax")
    ax_plot.set_ylabel("min 2D heavy-atom distance")
    (line_plot,) = ax_plot.plot([], [], color="#d62728", lw=1.5)
    (marker,) = ax_plot.plot([], [], "o", color="#d62728", ms=5)
    ax_plot.axvline(best_idx, color="gray", ls=":", lw=0.8, alpha=0.5)
    if n_rot:
        ax_plot.axvline(S - 0.5, color="gray", ls="--", lw=0.8, alpha=0.6)
    if n_relax:
        ax_plot.axvline(S + n_rot - 0.5, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax_plot.axhline(
            relax_min_distance_threshold, color="green", ls="--", lw=0.8, alpha=0.5
        )
    ax_plot.axhline(0, color="gray", lw=0.25)

    fig.tight_layout()

    # Playback phase boundaries (frame indices). Each appended phase gets at
    # least one frame so its top-panel states are actually shown.
    nB = max(1, round(fps * refine_duration_s)) if n_rot else 0
    nC = max(1, round(fps * relax_duration_s)) if n_relax else 0
    n_frames = n_spiral_frames + n_hold + nB + nC
    a_end = n_spiral_frames
    hold_end = a_end + n_hold
    b_end = hold_end + nB

    def update(i: int):
        # Resolve the current state (top-panel geometry + masks) and the score
        # curve to draw (x = arange(len(ys))), per phase.
        if i < a_end:  # spiral sweep
            j = min(int(i * S / n_spiral_frames), S - 1)
            proj, linear_now, mask = projections[j], linear_masks[j], halo_masks[j]
            ys = min_distances[: j + 1]
            ax_mol.set_title("searching angles")
        elif i < hold_end:  # hold on best frame
            proj = projections[best_idx]
            linear_now, mask = linear_masks[best_idx], halo_masks[best_idx]
            ys = min_distances
            ax_mol.set_title("best angle")
        elif i < b_end:  # bond-rotation refinement
            r = min(int((i - hold_end) * n_rot / nB), n_rot - 1)
            proj, linear_now, mask, _ = rot_states[r]
            ys = np.concatenate([min_distances, rot_scores[: r + 1]])
            ax_mol.set_title("refining bond rotations")
        else:  # layout relaxation
            ln = min(int((i - b_end) * n_relax / nC), n_relax - 1)
            proj, linear_now, mask, _ = relax_states[ln]
            ys = np.concatenate([min_distances, rot_scores, relax_scores[: ln + 1]])
            ax_mol.set_title("relaxing layout")
        atom_scatter.set_offsets(proj)
        for line, (a, b) in zip(bond_lines, heavy_bonds, strict=True):
            line.set_data([proj[a, 0], proj[b, 0]], [proj[a, 1], proj[b, 1]])
        for k, patch in enumerate(halo_patches):
            patch.center = (proj[k, 0], proj[k, 1])
            patch.set_visible(bool(mask[k]))
            if linear_now[k] and not is_hetero[k]:
                patch.set_facecolor(linear_face)
                patch.set_edgecolor(linear_edge)
        line_plot.set_data(np.arange(len(ys)), ys)
        marker.set_data([len(ys) - 1], [ys[-1]])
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
