"""Command-line entry point for molmugshot.

Examples
--------
Interactive viewer (top-N + mirrors browsable with arrow keys)::

    molmugshot "CC(=O)[C@@H]1CCC[C@@H]2CC[C@H]1N2" --n-best 4

Save a single best PNG::

    molmugshot "<SMILES>" -o molecule.png

Save best PNG + 2 x N_BEST grid PNG (originals / mirrors)::

    molmugshot "<SMILES>" -o molecule.png --n-best 4

Add an animation of the candidate-view sweep::

    molmugshot "<SMILES>" -o molecule.png --animation sweep.mp4
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from rdkit import Chem

from molmugshot.draw_acs_rdkit import build_grid, mirrored_view, render_view
from molmugshot.principal_view import (
    ViewResult,
    _score_under_fixed_axes,
    embed_3d,
    heavy_atom_coords,
    heavy_atom_is_hetero,
    heavy_atom_is_terminal,
    principal_axes,
    refine_dihedrals_for_view,
    relax_layout_for_view,
    terminal_methyl_mask,
    top_n_views,
)

# Fixed defaults -- tweak in code, not from the CLI.
_FORCE_FIELD = "MMFF94s"
_HALO_RADIUS = 0.5
_DPI = 360
_INTERACTIVE_DPI = 750
_ANIM_FPS = 24
_ANIM_DURATION_S = 34.0
_ANIM_HOLD_BEST_S = 4.0
_MAX_THICKNESS_ZOOM = 3.0
_MIN_THICKNESS_ZOOM = 1.0
_NOISE_SIGMA_COEFF = 0.0
_LABEL_PADDING = 0.02
# Sampling: max_tilt_deg=None lets the library pick the right default per
# method (180 for fibonacci, 60 for spiral). n_turns only affects spiral.
_MAX_TILT_DEG: float | None = None
_N_TURNS = 8.0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="molmugshot",
        description=(
            "Render an ACS-style 2D drawing from SMILES using a 3D-derived "
            "principal-axis view. Without --output, opens an interactive "
            "browser of the top-N views and their mirrors."
        ),
    )
    p.add_argument("smiles", help="SMILES string of the molecule to draw")
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help=(
            "Output path for the best view (PNG or SVG by extension). When "
            "--n-best > 1, a sibling 2 x N grid PNG is also written next to "
            "it. Omit to open the interactive viewer."
        ),
    )
    p.add_argument(
        "-n",
        "--n-best",
        type=int,
        default=1,
        help="Number of top views to keep (default: 1)",
    )
    p.add_argument(
        "--min-separation-deg",
        type=float,
        default=15.0,
        help="Min angular gap between top-N r3 axes (default: 15)",
    )

    p.add_argument(
        "--method",
        choices=("fibonacci", "spiral"),
        default="fibonacci",
        help="Candidate-view sampling method (default: fibonacci)",
    )
    p.add_argument(
        "--n-angle-samples",
        type=int,
        default=1000,
        help="Number of candidate views (default: 1000)",
    )

    p.add_argument("--seed", type=int, default=22, help="RNG seed")

    p.add_argument(
        "--refine-min-distance-threshold",
        type=float,
        default=0.2,
        help=(
            "If the best view's min 2D distance is below this, refine the "
            "geometry by rotating non-terminal single bonds (default: 0.2). "
            "Set to 0 to disable."
        ),
    )
    p.add_argument(
        "--max-dihedral-refinements",
        type=int,
        default=50,
        help=(
            "Max rounds of dihedral refinement when below the threshold "
            "(default: 50)."
        ),
    )
    p.add_argument(
        "--relax-min-distance-threshold",
        type=float,
        default=0.5,
        help=(
            "After view search and dihedral refinement, nudge atoms apart along "
            "the score gradient until the min 2D distance reaches this "
            "(default: 0.5). Set to 0 to disable."
        ),
    )
    p.add_argument(
        "--relax-step-size",
        type=float,
        default=0.01,
        help="Step size for each layout-relaxation nudge (default: 0.01).",
    )
    p.add_argument(
        "--max-relax-steps",
        type=int,
        default=300,
        help="Max layout-relaxation steps (default: 300).",
    )
    p.add_argument(
        "--ignore-terminal-atoms",
        action="store_true",
        help=(
            "Score the view search and dihedral refinement on the molecular "
            "core only (atoms with >= 2 heavy neighbors), ignoring terminal "
            "atoms (methyls, =O, halides, ...). This aligns the frame to the "
            "core; the relaxation step then spaces the terminal atoms."
        ),
    )
    p.add_argument(
        "--methyl-labels",
        action="store_true",
        help=(
            "Render terminal CH3 groups as 'Me' labels, and treat them as "
            "label-bearing atoms for halo/view-search spacing."
        ),
    )
    p.add_argument(
        "--frame-only",
        action="store_true",
        help=(
            "Render bonds as single lines (no double/triple/aromatic "
            "decorations) and watermark the image 'Frame-only'."
        ),
    )
    p.add_argument(
        "--no-map",
        action="store_true",
        help=(
            "Ignore any atom map numbers in the SMILES: zero them out before "
            "rendering so no atom-map coloring is applied. By default a mapped "
            "molecule is drawn with its atoms colored by map number."
        ),
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help=(
            "Open an interactive two-pane window: drag the ball-and-stick view "
            "on the left to set the angle (halos + live score, as in the "
            "animation); the ACS semi-3D drawing on the right redraws at that "
            "exact angle on mouse release. Starts from the computed best view."
        ),
    )
    p.add_argument(
        "--animation",
        type=Path,
        default=None,
        help="If given, also write an .mp4/.gif of the view sweep",
    )
    return p


def _single_conformer_mol(mol_multi: Chem.Mol, conf_id: int) -> Chem.Mol:
    """Return a copy of ``mol_multi`` holding only the conformer with id
    ``conf_id`` (and that conformer renumbered to id 0 so downstream code that
    calls ``GetConformer()`` without an id keeps working)."""
    out = Chem.Mol(mol_multi)
    for c in list(out.GetConformers()):
        if c.GetId() != conf_id:
            out.RemoveConformer(c.GetId())
    out.GetConformer(conf_id).SetId(0)
    return out


def _pipeline_for_conformer(
    mol_conf: Chem.Mol,
    args: argparse.Namespace,
    is_hetero: np.ndarray,
    include_mask: np.ndarray | None = None,
) -> tuple[list[ViewResult], list[Chem.Mol]]:
    """Run view search + per-view dihedral refinement on a single-conformer mol.

    Returns the top-N views (with refinement-updated ``min_distance``) and a
    parallel list of mols whose geometry was used to score each view (a fresh
    refined copy when refinement ran, otherwise ``mol_conf`` itself).

    ``include_mask`` (per heavy atom) restricts which atoms count toward the
    score, e.g. core-only when terminal atoms are ignored for frame alignment.
    """
    heavy = heavy_atom_coords(mol_conf)
    axes, _ = principal_axes(heavy)
    views = top_n_views(
        heavy,
        axes,
        max_tilt_deg=_MAX_TILT_DEG,
        n=args.n_best,
        n_samples=args.n_angle_samples,
        n_turns=_N_TURNS,
        is_hetero=is_hetero,
        halo_radius=_HALO_RADIUS,
        mol=mol_conf,
        method=args.method,
        min_separation_deg=args.min_separation_deg,
        include_mask=include_mask,
    )

    threshold = args.refine_min_distance_threshold
    mols_per_view: list[Chem.Mol] = []
    for k, v in enumerate(views):
        if threshold > 0 and v.min_distance < threshold:
            print(
                f"  view {k} min 2D dist {v.min_distance:.3f} < "
                f"{threshold:.3f}; refining bond rotations under its frame..."
            )
            mol_view = Chem.Mol(mol_conf)
            new_score = refine_dihedrals_for_view(
                mol_view,
                v.axes,
                halo_radius=_HALO_RADIUS,
                is_hetero=is_hetero,
                n_iterations=args.max_dihedral_refinements,
                seed=args.seed,
                include_mask=include_mask,
            )
            views[k] = replace(v, min_distance=new_score)
            mols_per_view.append(mol_view)
        else:
            mols_per_view.append(mol_conf)
    return views, mols_per_view


def _compute_views(
    args: argparse.Namespace,
) -> tuple[list[ViewResult], list[Chem.Mol], np.ndarray]:
    """Embed the SMILES, run the view search (with per-view dihedral refinement
    and, if needed, a best-conformer sweep) and return the top-N views, the
    parallel list of mols whose geometry scored each view, and the heavy-atom
    ``is_hetero`` mask. Shared by ``_render_all`` and the interactive viewer.
    """
    mol = Chem.MolFromSmiles(args.smiles)
    if mol is None:
        print(f"error: invalid SMILES: {args.smiles!r}", file=sys.stderr)
        sys.exit(2)

    if args.no_map:
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)

    np.random.seed(args.seed)
    mol_3d_multi = embed_3d(mol, seed=args.seed, force_field=_FORCE_FIELD)
    conf_ids = [c.GetId() for c in mol_3d_multi.GetConformers()]

    is_hetero = heavy_atom_is_hetero(mol_3d_multi)
    if args.methyl_labels:
        is_hetero = is_hetero | terminal_methyl_mask(mol_3d_multi)

    # When ignoring terminal atoms for frame alignment, score only the core
    # (atoms with >= 2 heavy neighbors); the relaxation step later aligns the
    # terminal atoms via the gradient.
    include_mask = (
        ~heavy_atom_is_terminal(mol_3d_multi) if args.ignore_terminal_atoms else None
    )

    threshold = args.refine_min_distance_threshold

    def _run(ci: int) -> tuple[list[ViewResult], list[Chem.Mol], Chem.Mol]:
        m = _single_conformer_mol(mol_3d_multi, conf_ids[ci])
        _, moments = principal_axes(heavy_atom_coords(m))
        print(f"conformer {ci}: principal moments I1<I2<I3: {moments}")
        v, mpv = _pipeline_for_conformer(m, args, is_hetero, include_mask)
        for k, vk in enumerate(v):
            print(
                f"  view {k}: tilt={vk.tilt_deg:.2f}, "
                f"in-plane={vk.inplane_angle_deg:.2f}, "
                f"min 2D dist={vk.min_distance:.3f}"
            )
        return v, mpv, m

    views, mols_per_view, _ = _run(0)
    best_score = views[0].min_distance

    if threshold > 0 and best_score < threshold and len(conf_ids) > 1:
        print(
            f"conformer 0 best view {best_score:.3f} still < threshold "
            f"{threshold:.3f}; trying {len(conf_ids) - 1} remaining conformer(s)..."
        )
        for ci in range(1, len(conf_ids)):
            v_ci, mpv_ci, _ = _run(ci)
            if v_ci[0].min_distance > best_score:
                best_score = v_ci[0].min_distance
                views, mols_per_view = v_ci, mpv_ci
                print(f"  -> conformer {ci} is the new best ({best_score:.3f})")
        print(f"selected best conformer with view-0 score {best_score:.3f}")

    # Final polish: nudge atoms apart along the score gradient. Runs after the
    # conformer sweep so it doesn't inflate the scores used to pick the best
    # conformer. Copies the mol first to avoid mutating a shared conformer.
    relax_threshold = args.relax_min_distance_threshold
    if relax_threshold > 0:
        for k, v in enumerate(views):
            # Gate on the full all-atom score (not v.min_distance, which may be
            # core-only when terminal atoms are ignored) so terminal overlaps
            # still trigger relaxation.
            full_score = _score_under_fixed_axes(
                mols_per_view[k], v.axes, _HALO_RADIUS, is_hetero
            )
            if full_score >= relax_threshold:
                continue
            print(
                f"  view {k} min 2D dist {full_score:.3f} < "
                f"{relax_threshold:.3f}; relaxing layout along score gradient..."
            )
            mol_view = Chem.Mol(mols_per_view[k])
            new_score = relax_layout_for_view(
                mol_view,
                v.axes,
                target_min_distance=relax_threshold,
                step_size=args.relax_step_size,
                max_steps=args.max_relax_steps,
                halo_radius=_HALO_RADIUS,
                is_hetero=is_hetero,
            )
            views[k] = replace(v, min_distance=new_score)
            mols_per_view[k] = mol_view

    return views, mols_per_view, is_hetero


def _render_all(args: argparse.Namespace):
    views, mols_per_view, _ = _compute_views(args)

    def _render(mol_for_view, v):
        return render_view(
            mol_for_view,
            v,
            max_thickness_zoom=_MAX_THICKNESS_ZOOM,
            min_thickness_zoom=_MIN_THICKNESS_ZOOM,
            noise_sigma_coeff=_NOISE_SIGMA_COEFF,
            random_seed=args.seed,
            additional_atom_label_padding=_LABEL_PADDING,
            dpi=_DPI,
            frame_only=args.frame_only,
            methyl_labels=args.methyl_labels,
        )

    rendered = [_render(m, v) for m, v in zip(mols_per_view, views, strict=True)]
    mirrored = [
        _render(m, mirrored_view(v)) for m, v in zip(mols_per_view, views, strict=True)
    ]
    return rendered, mirrored


def _save(args: argparse.Namespace, rendered, mirrored) -> None:
    out: Path = args.output
    best_svg, best_png = rendered[0]
    if out.suffix.lower() == ".svg":
        out.write_text(best_svg)
    else:
        out.write_bytes(best_png)
    print(f"wrote {out}")

    if args.n_best > 1:
        grid = build_grid(
            [png for _, png in rendered],
            [png for _, png in mirrored],
        )
        grid_path = out.with_name(f"{out.stem}_grid_{args.n_best}.png")
        grid.save(grid_path)
        print(f"wrote {grid_path}: 2 x {args.n_best}")


def _interactive_viewer(rendered, mirrored) -> None:
    import matplotlib.pyplot as plt

    n = len(rendered)
    originals = [np.asarray(Image.open(BytesIO(p))) for _, p in rendered]
    mirrors = [np.asarray(Image.open(BytesIO(p))) for _, p in mirrored]
    panels = [originals, mirrors]  # panels[0] = originals, panels[1] = mirrors
    row_labels = ("original", "mirror")

    state = {"col": 0, "row": 0}

    fig, ax = plt.subplots(figsize=(7, 7))
    fig.subplots_adjust(bottom=0.18)
    ax.set_xticks([])
    ax.set_yticks([])
    img_artist = ax.imshow(panels[0][0])

    legend = (
        "left / right : switch view (1 .. N)    "
        "up / down : flip original <-> mirror    "
        "q : quit"
    )
    fig.text(0.5, 0.06, legend, ha="center", va="center", fontsize=9, color="#444")

    def refresh():
        img_artist.set_data(panels[state["row"]][state["col"]])
        ax.set_title(f"view {state['col'] + 1}/{n}  -  {row_labels[state['row']]}")
        fig.canvas.draw_idle()

    def on_key(event):
        if event.key in ("right", "l"):
            state["col"] = (state["col"] + 1) % n
            refresh()
        elif event.key in ("left", "h"):
            state["col"] = (state["col"] - 1) % n
            refresh()
        elif event.key in ("up", "down", "j", "k"):
            state["row"] = 1 - state["row"]
            refresh()
        elif event.key in ("q", "escape"):
            plt.close(fig)

    fig.canvas.mpl_connect("key_press_event", on_key)
    refresh()
    plt.show()


def _interactive_drag(args: argparse.Namespace) -> None:
    from molmugshot.interactive import launch_interactive

    views, mols_per_view, is_hetero = _compute_views(args)
    render_kwargs = {
        "max_thickness_zoom": _MAX_THICKNESS_ZOOM,
        "min_thickness_zoom": _MIN_THICKNESS_ZOOM,
        "noise_sigma_coeff": _NOISE_SIGMA_COEFF,
        "random_seed": args.seed,
        "additional_atom_label_padding": _LABEL_PADDING,
        "dpi": _INTERACTIVE_DPI,
        "frame_only": args.frame_only,
        "methyl_labels": args.methyl_labels,
    }
    launch_interactive(
        mols_per_view[0],
        views[0].axes,
        is_hetero,
        halo_radius=_HALO_RADIUS,
        render_kwargs=render_kwargs,
        save_dpi=_DPI,
    )


def _maybe_animate(args: argparse.Namespace) -> None:
    if args.animation is None:
        return
    from molmugshot.animate import animate_spiral

    path = animate_spiral(
        args.smiles,
        str(args.animation),
        fps=_ANIM_FPS,
        duration_s=_ANIM_DURATION_S,
        hold_best_s=_ANIM_HOLD_BEST_S,
        n_spiral_samples=args.n_angle_samples,
        max_tilt_deg=_MAX_TILT_DEG,
        n_turns=_N_TURNS,
        method=args.method,
        halo_radius=_HALO_RADIUS,
        seed=args.seed,
        force_field=_FORCE_FIELD,
        refine_min_distance_threshold=args.refine_min_distance_threshold,
        relax_min_distance_threshold=args.relax_min_distance_threshold,
        relax_step_size=args.relax_step_size,
        max_relax_steps=args.max_relax_steps,
        max_dihedral_refinements=args.max_dihedral_refinements,
        ignore_terminal=args.ignore_terminal_atoms,
    )
    print(f"wrote {path}")


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)

    if args.interactive:
        _interactive_drag(args)
        _maybe_animate(args)
        return

    rendered, mirrored = _render_all(args)

    if args.output is not None:
        _save(args, rendered, mirrored)
    else:
        _interactive_viewer(rendered, mirrored)

    _maybe_animate(args)


if __name__ == "__main__":
    main()
