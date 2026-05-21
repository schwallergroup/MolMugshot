"""Render each SMILES in 50_smallest_bridged_species_npatlas.smi through the
draw_acs_rdkit pipeline. Writes a single best PNG and a 2 x N_BEST grid PNG
per molecule into data/renders/.
"""

from pathlib import Path

import numpy as np
from rdkit import Chem

from molmugshot.draw_acs_rdkit import build_grid, mirrored_view, render_view
from molmugshot.principal_view import (
    embed_3d,
    heavy_atom_coords,
    heavy_atom_is_hetero,
    principal_axes,
    top_n_views,
)

HERE = Path(__file__).parent
INPUT_FILE = HERE / "50_smallest_bridged_species_npatlas.smi"
OUT_DIR = HERE / "renders"
OUT_DIR.mkdir(exist_ok=True)

N_BEST = 4
MIN_SEPARATION_DEG = 15.0
N_ANGLE_SAMPLES = 1000
MAX_TILT_DEG = 60.0
N_SPIRAL_TURNS = 8.0
SAMPLING_METHOD = "fibonacci"
HALO_RADIUS = 0.5
RANDOM_SEED = 22
DPI = 576


def render_smiles(smiles: str, stem: str) -> None:
    print(f"\n=== {stem}: {smiles}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print("  skip: invalid SMILES")
        return
    np.random.seed(RANDOM_SEED)
    try:
        mol_3d = embed_3d(mol, seed=RANDOM_SEED, force_field="MMFF94s")
    except RuntimeError as e:
        print(f"  skip: {e}")
        return

    heavy = heavy_atom_coords(mol_3d)
    is_hetero = heavy_atom_is_hetero(mol_3d)
    axes, _moments = principal_axes(heavy)
    views = top_n_views(
        heavy,
        axes,
        max_tilt_deg=MAX_TILT_DEG,
        n=N_BEST,
        n_samples=N_ANGLE_SAMPLES,
        n_turns=N_SPIRAL_TURNS,
        is_hetero=is_hetero,
        halo_radius=HALO_RADIUS,
        mol=mol_3d,
        method=SAMPLING_METHOD,
        min_separation_deg=MIN_SEPARATION_DEG,
    )
    for k, v in enumerate(views):
        print(
            f"  view {k}: tilt={v.tilt_deg:.2f}, "
            f"in-plane={v.inplane_angle_deg:.2f}, "
            f"min 2D dist={v.min_distance:.3f}"
        )

    rendered = [render_view(mol_3d, v) for v in views]
    best_svg, best_png = rendered[0]
    (OUT_DIR / f"{stem}.svg").write_text(best_svg)
    (OUT_DIR / f"{stem}.png").write_bytes(best_png)
    print(f"  wrote {stem}.svg and {stem}.png @ {DPI} dpi")

    if N_BEST > 1:
        mirrored = [render_view(mol_3d, mirrored_view(v)) for v in views]
        grid = build_grid(
            [png for _, png in rendered],
            [png for _, png in mirrored],
        )
        grid_path = OUT_DIR / f"{stem}_grid_{N_BEST}.png"
        grid.save(grid_path)
        print(f"  wrote {grid_path.name}: 2 x {N_BEST}")


if __name__ == "__main__":
    lines = [
        line.strip() for line in INPUT_FILE.read_text().splitlines() if line.strip()
    ]
    print(f"rendering {len(lines)} molecules from {INPUT_FILE.name}")
    for i, smi in enumerate(lines, start=1):
        render_smiles(smi, stem=f"npatlas_{i:02d}")
    print(f"\ndone -> {OUT_DIR}")
