# molmugshot

### *Catch every molecule from its best angle.*
Pick a good 2D depiction of a molecule by looking at it in 3D first.

<p align="center">
<table align="center">
  <tr>
    <td align="center"><img src="data/renders/npatlas_09.png" height="130" alt="NPAtlas 9th smallest bridged"/></td>
    <td align="center"><img src="data/renders/npatlas_19.png" height="130" alt="NPAtlas 19th smallest bridged"/></td>
    <td align="center"><img src="data/renders/npatlas_20.png" height="130" alt="NPAtlas 20th smallest bridged"/></td>
    <td align="center"><img src="data/renders/npatlas_48.png" height="130" alt="NPAtlas 48th smallest bridged"/></td>
  </tr>
  <tr>
    <td align="center"><sub><a href="https://www.npatlas.org/explore/compounds/NPA031278">NPA031278</a></sub></td>
    <td align="center"><sub><a href="https://www.npatlas.org/explore/compounds/NPA013270">NPA013270</a></sub></td>
    <td align="center"><sub><a href="https://www.npatlas.org/explore/compounds/NPA006827">NPA006827</a></sub></td>
    <td align="center"><sub><a href="https://www.npatlas.org/explore/compounds/NPA031401">NPA031401</a></sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/misc/cubane.png" height="130" alt="Cubane"/></td>
    <td align="center"><img src="data/misc/adamantane.png" height="130" alt="Adamantane"/></td>
    <td align="center"><img src="data/misc/fullerene.png" height="130" alt="Fullerene (C60)"/></td>
    <td align="center"><img src="data/misc/12-helicene.png" height="130" alt="[12]-helicene"/></td>
  </tr>
  <tr>
    <td align="center"><sub><a href="https://pubchem.ncbi.nlm.nih.gov/compound/Cubane">Cubane</a></sub></td>
    <td align="center"><sub><a href="https://pubchem.ncbi.nlm.nih.gov/compound/Adamantane">Adamantane</a></sub></td>
    <td align="center"><sub><a href="https://pubchem.ncbi.nlm.nih.gov/compound/Fullerenes">Fullerene</a> (C<sub>60</sub>)</sub></td>
    <td align="center"><sub><a href="https://en.wikipedia.org/wiki/Helicene">[12]-helicene</a></sub></td>
  </tr>
</table>
</p>


https://github.com/user-attachments/assets/2a226e56-5d25-43c7-98e1-3410b0087278


<p align="center"><sub>Four bridged natural products from <a href="https://www.npatlas.org/">NPAtlas</a>, rendered straight from SMILES.</sub></p>

<p align="center">
  <a href="https://github.com/user-attachments/assets/5d0cf3b7-5ba5-4867-bf60-d67c05ba352f">
    <img src="data/molmugshot_thumb.png" width="480" alt="Click to play the molmugshot animation"/>
  </a>
</p>

<p align="center"><sub>Created using <a href="https://github.com/3b1b/manim">manim</a></sub></p>

## Why

Traditional 2D drawings of complex skeletons have two downsides:

- harder to imagine what the molecule looks like in 3D
- sometimes even hard to read, with deformed bonds

`molmugshot` flips the pipeline, by embedding the molecule in 3D using force fields, and then sweeping though up to thousands of candidate angles, it finds the best views for your molecule. The chosen view is then drawn in ACS-1996 style with depth-cued bond widths for a semi-realistic perspective.

Useful when you want to draw:

- bridged compounds, or molecules in general for which the 3D view is imporant
- anything where the canonical RDKit drawing makes you squint.

## Install

Clone the repository and `pip install` it:

```bash
git clone https://github.com/schwallergroup/MolMugshot.git molmugshot
cd molmugshot
pip install -e .
```

`pip` will pull in `rdkit`, `numpy`, `Pillow`, `cairosvg`, and `matplotlib` for you.

## Use from the terminal

After install, the `molmugshot` command is on your PATH. Run it on a SMILES.

```bash
molmugshot "CC(=O)[C@@H]1CCC[C@@H]2CC[C@H]1N2" --n-best 4
```

Without `-o/--output`, an interactive viewer opens showing the top-N views and their mirrors:

- **←** / **→** : switch between views (1..N)
- **↑** / **↓** : flip original ↔ mirror
- **q** : quit

Save to disk instead with `-o`:

```bash
molmugshot "<SMILES>" -o molecule.png --n-best 4
# writes molecule.png (best view) + molecule_grid_4.png (2 x 4 grid of views/mirrors)
```

Or also emit an animation of the candidate-view sweep:

```bash
molmugshot "<SMILES>" -o molecule.png --animation sweep.mp4
```

Useful flags:

| Flag                     | Purpose                                                |
| ------------------------ | ------------------------------------------------------ |
| `-n, --n-best`           | Number of top views to keep (default 1).               |
| `--min-separation-deg`   | Min angular gap between kept views' r3 axes.           |
| `--method`               | `fibonacci` (default) or `spiral` sampling.            |
| `--n-angle-samples`      | Candidate views to score (default 1000).               |
| `--seed`                 | RNG seed for embedding + noise.                        |
| `--animation`            | Path to save an mp4/gif of the sweep.                  |
| `-o, --output`           | Output path; omit for the interactive viewer.          |

## Tweak in code

The CLI exposes only some of the many knobs at your disposal. For more granular control, the library itself is a few small functions in `src/molmugshot/`. The end-to-end example at `notebooks/example.py` shows the full pipeline you can copy-paste into your own script:

```python
from rdkit import Chem
from molmugshot.draw_acs_rdkit import build_grid, mirrored_view, render_view
from molmugshot.principal_view import (
    embed_3d, heavy_atom_coords, heavy_atom_is_hetero,
    principal_axes, top_n_views,
)

mol_3d = embed_3d(Chem.MolFromSmiles("<SMILES>"))
heavy = heavy_atom_coords(mol_3d)
axes, _ = principal_axes(heavy)

views = top_n_views(
    heavy, axes,
    n=4,
    is_hetero=heavy_atom_is_hetero(mol_3d),
    mol=mol_3d,
    method="fibonacci",
    min_separation_deg=15.0,
)

svg, png = render_view(mol_3d, views[0])
open("molecule.svg", "w").write(svg)
open("molecule.png", "wb").write(png)
```

Each of those calls is documented in its docstring. The interesting pieces:

- `principal_axes` — inertia axes ordered `I1 < I2 < I3` (so `e3` is the long-inertia / "face-on" direction for planar molecules).
- `top_n_views` — searches Fibonacci-lattice (or spiral) tilts of `e3`, scores each by minimum pairwise 2D heavy-atom distance (with halos for hetero labels and "linear-looking" carbons), then non-max-suppresses near-duplicate *and* near-antipodal views.
- `render_view` — projects to 2D, renders in ACS-1996 style, then post-processes the SVG to give every bond a depth-cued trapezoid width.
- `mirrored_view` + `build_grid` — render the enantiomeric "view from the other side" through RDKit (so labels stay upright) and tile views + mirrors into a single PNG.
