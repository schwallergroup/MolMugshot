# %% [markdown]
# # molmugshot end-to-end example
#
# Edit the parameters below, then run:
#
#     python notebooks/example.py
#
# Outputs (in the current working directory):
#
# - `OUTPUT_SVG` / `OUTPUT_PNG`: the single best view.
# - `GRID_OUTPUT` (only if `N_BEST > 1`): 2 x N_BEST grid with each top
#   view (top row) and its enantiomeric mirror (bottom row).
# - `ANIMATION_OUTPUT` (only if `MAKE_ANIMATION`): mp4/gif of the
#   candidate-view sweep.

# %%
import numpy as np
from rdkit import Chem

from molmugshot.animate import animate_spiral
from molmugshot.draw_acs_rdkit import build_grid, mirrored_view, render_view
from molmugshot.principal_view import (
    embed_3d,
    heavy_atom_coords,
    heavy_atom_is_hetero,
    principal_axes,
    top_n_views,
)

# %% [markdown]
# ## Molecule

# %%
SMILES = "CC(=O)[C@@H]1CCC[C@@H]2CC[C@H]1N2"
# SMILES = "N1(C)C(=O)N(C)C=2N=CN(C)C2C1=O"   # Caffeine
# SMILES = "C12CCC(CC1)CC2"                    # bicyclo[2.2.2]octane
# SMILES = "C=C1C[C@@H]2C[C@H](C1)C2(C)C"

# %% [markdown]
# ## Outputs

# %%
OUTPUT_SVG = "molecule_principal_view_acs.svg"
OUTPUT_PNG = "molecule_principal_view_acs.png"
GRID_OUTPUT_TEMPLATE = "grid_{n}.png"   # rendered when N_BEST > 1
ANIMATION_OUTPUT = "animation.mp4"      # rendered when MAKE_ANIMATION = True

# %% [markdown]
# ## View search

# %%
N_BEST = 4                       # number of top views to render
MIN_SEPARATION_DEG = 15.0        # min angular distance between top-N r3 axes

N_ANGLE_SAMPLES = 1000           # candidate samples in the spherical cap
MAX_TILT_DEG = 60.0              # max tilt of r3 away from e3
N_SPIRAL_TURNS = 8.0             # azimuthal turns (only used by "spiral")
SAMPLING_METHOD = "fibonacci"    # "fibonacci" or "spiral"

# Hetero-atom halo: hetero labels visually occupy space. Subtracts
# HALO_RADIUS * (num_hetero in pair) from each pairwise distance when
# scoring a view.
HALO_RADIUS = 0.5

# %% [markdown]
# ## 3D embedding & RNG

# %%
RANDOM_SEED = 22
FORCE_FIELD = "MMFF94s"

# %% [markdown]
# ## Drawing
#
# Depth cue: bond width is `base_width / depth`, where heavy-atom depth is
# rescaled to `[1/MAX_THICKNESS_ZOOM, 1/MIN_THICKNESS_ZOOM]`.

# %%
MAX_THICKNESS_ZOOM = 3.0   # >= 1
MIN_THICKNESS_ZOOM = 1.0   # <= 1

NOISE_SIGMA_COEFF = 0.0     # gaussian noise on x,y as fraction of mean bond
ADDITIONAL_ATOM_LABEL_PADDING = 0.02   # bond -> label whitespace
DPI = 576

# %% [markdown]
# ## Animation (optional)

# %%
MAKE_ANIMATION = False
ANIMATION_FPS = 30
ANIMATION_DURATION_S = 10.0
ANIMATION_HOLD_BEST_S = 4.0

# %% [markdown]
# ## Pipeline

# %%
np.random.seed(RANDOM_SEED)

mol = Chem.MolFromSmiles(SMILES)
mol_3d = embed_3d(mol, seed=RANDOM_SEED, force_field=FORCE_FIELD)

heavy = heavy_atom_coords(mol_3d)
is_hetero = heavy_atom_is_hetero(mol_3d)
axes, moments = principal_axes(heavy)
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
print(f"principal moments I1<I2<I3: {moments}")
for k, v in enumerate(views):
    print(
        f"  view {k}: tilt={v.tilt_deg:.2f} deg, "
        f"in-plane={v.inplane_angle_deg:.2f} deg, "
        f"min 2D dist={v.min_distance:.3f}"
    )

# %% [markdown]
# ## Render best view

# %%
def _render(v):
    return render_view(
        mol_3d,
        v,
        max_thickness_zoom=MAX_THICKNESS_ZOOM,
        min_thickness_zoom=MIN_THICKNESS_ZOOM,
        noise_sigma_coeff=NOISE_SIGMA_COEFF,
        random_seed=RANDOM_SEED,
        additional_atom_label_padding=ADDITIONAL_ATOM_LABEL_PADDING,
        dpi=DPI,
    )


rendered = [_render(v) for v in views]

best_svg, best_png = rendered[0]
with open(OUTPUT_SVG, "w") as f:
    f.write(best_svg)
with open(OUTPUT_PNG, "wb") as f:
    f.write(best_png)
print(f"wrote {OUTPUT_SVG} and {OUTPUT_PNG} @ {DPI} dpi")

# %% [markdown]
# ## Grid of top views and mirrors

# %%
if N_BEST > 1:
    mirrored = [_render(mirrored_view(v)) for v in views]
    grid = build_grid(
        [png for _, png in rendered],
        [png for _, png in mirrored],
    )
    grid_path = GRID_OUTPUT_TEMPLATE.format(n=N_BEST)
    grid.save(grid_path)
    print(f"wrote {grid_path}: 2 x {N_BEST} (originals / mirrors)")

# %% [markdown]
# ## Animation

# %%
if MAKE_ANIMATION:
    path = animate_spiral(
        SMILES,
        ANIMATION_OUTPUT,
        fps=ANIMATION_FPS,
        duration_s=ANIMATION_DURATION_S,
        hold_best_s=ANIMATION_HOLD_BEST_S,
        n_spiral_samples=N_ANGLE_SAMPLES,
        max_tilt_deg=MAX_TILT_DEG,
        n_turns=N_SPIRAL_TURNS,
        method=SAMPLING_METHOD,
        halo_radius=HALO_RADIUS,
        seed=RANDOM_SEED,
        force_field=FORCE_FIELD,
    )
    print(f"wrote {path}")
