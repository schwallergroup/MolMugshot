"""Draw a molecule in ACS style using a 3D-derived principal-axis view.

Pipeline:
    SMILES -> 3D embed + FF optimize -> principal inertia axes (heavy atoms,
    unit masses) -> view search for the (r1, r2) plane maximizing the
    minimum 2D heavy-atom distance -> in-plane rotation around r3 that
    aligns r1 with the long in-plane axis -> project (x, y, 0) and render
    in ACS style.

This module exposes the rendering primitives only. Driver scripts (e.g.
``notebooks/example.py``) supply the SMILES and all tunables.
"""

import re
from dataclasses import replace
from io import BytesIO

import cairosvg
import numpy as np
from PIL import Image
from rdkit import Chem
from rdkit.Chem import Draw

from molmugshot.principal_view import view_with_depth

_coord_re = re.compile(r"(-?\d+\.?\d*),(-?\d+\.?\d*)")
_viewbox_re = re.compile(
    r"viewBox=['\"]([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)['\"]"
)
_bond_path_re = re.compile(
    r"<path class='bond-(\d+) atom-(\d+) atom-(\d+)'\s+"
    r"d='([^']+)'\s+"
    r"style='[^']*?stroke:(#[0-9A-Fa-f]+|none)[^']*?stroke-width:([0-9.]+)px[^']*'\s*/>"
)
_joint_path_re = re.compile(
    r"<path\s+d='([^']+)'\s+" r"style='[^']*?stroke-width:([0-9.]+)px[^']*'\s*/>"
)


def render_view(
    mol_3d: Chem.Mol,
    view,
    *,
    max_thickness_zoom: float = 3.0,
    min_thickness_zoom: float = 1.0,
    noise_sigma_coeff: float = 0.0,
    random_seed: int = 22,
    additional_atom_label_padding: float = 0.02,
    dpi: int = 576,
    frame_only: bool = False,
    methyl_labels: bool = False,
) -> tuple[str, bytes]:
    """Render one ``ViewResult`` to ``(svg_text, png_bytes)`` using ACS style
    with depth-cued bond widths.

    Parameters
    ----------
    max_thickness_zoom, min_thickness_zoom
        Heavy-atom r3 (depth) is rescaled to span
        ``[1/max_thickness_zoom, 1/min_thickness_zoom]``. Bond width is
        ``base_width / depth``, so foreground bonds get thicker.
    noise_sigma_coeff
        Gaussian noise on x, y positions as a fraction of mean bond length.
    additional_atom_label_padding
        Extra whitespace between bonds and atom labels (fraction of mean
        bond length).
    dpi
        Rasterization DPI for the PNG output.
    """
    np.random.seed(random_seed)

    depth_min = 1.0 / max_thickness_zoom
    depth_scan = (1.0 / min_thickness_zoom) - depth_min

    mol_2d, depth_per_atom = view_with_depth(
        mol_3d, view.axes, depth_span=depth_scan, depth_min=depth_min
    )
    heavy_mask = np.array([a.GetAtomicNum() != 1 for a in mol_2d.GetAtoms()])
    heavy_depth = depth_per_atom[heavy_mask]
    mol_2d = Chem.RemoveHs(mol_2d)
    Chem.RemoveStereochemistry(mol_2d)

    if frame_only:
        # Demote every bond to a single bond and clear aromaticity so the
        # drawer renders a skeletal frame (no parallel double-bond lines, no
        # aromatic circles). SetNoImplicit avoids ghost-H labels on atoms
        # that become under-valent after the demotion (e.g. aromatic C).
        for bond in mol_2d.GetBonds():
            bond.SetBondType(Chem.BondType.SINGLE)
            bond.SetIsAromatic(False)
        for atom in mol_2d.GetAtoms():
            atom.SetIsAromatic(False)
            atom.SetNoImplicit(True)

    if methyl_labels:
        for atom in mol_2d.GetAtoms():
            if (
                atom.GetAtomicNum() == 6
                and atom.GetDegree() == 1
                and atom.GetTotalNumHs(includeNeighbors=True) == 3
            ):
                atom.SetProp("atomLabel", "Me")

    mean_bond_length = Draw.rdMolDraw2D.MeanBondLength(mol_2d)
    sigma = noise_sigma_coeff * mean_bond_length
    if sigma > 0:
        conf = mol_2d.GetConformer()
        for atom in mol_2d.GetAtoms():
            i = atom.GetIdx()
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(
                i,
                (
                    p.x + np.random.normal(0, sigma),
                    p.y + np.random.normal(0, sigma),
                    0.0,
                ),
            )

    draw_options = Draw.rdMolDraw2D.MolDrawOptions()
    Draw.rdMolDraw2D.SetACS1996Mode(draw_options, mean_bond_length)
    draw_options.additionalAtomLabelPadding = additional_atom_label_padding
    drawer = Draw.rdMolDraw2D.MolDraw2DSVG(-1, -1)
    drawer.SetDrawOptions(draw_options)
    drawer.DrawMolecule(mol_2d)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()

    atom_svg_xy = np.array(
        [
            [drawer.GetDrawCoords(i).x, drawer.GetDrawCoords(i).y]
            for i in range(mol_2d.GetNumAtoms())
        ]
    )

    def bond_to_trapezoid(match: re.Match) -> str:
        bond_i, a_i, b_i, d_attr, stroke, base_w_s = match.groups()
        if "Z" in d_attr or "z" in d_attr:
            return match.group(0)
        points = [(float(x), float(y)) for x, y in _coord_re.findall(d_attr)]
        if len(points) < 2:
            return match.group(0)

        base_w = float(base_w_s)
        da = heavy_depth[int(a_i)]
        db = heavy_depth[int(b_i)]
        fill = stroke if stroke != "none" else "#000000"

        if len(points) > 2:
            depth_mid = 0.5 * (da + db)
            new_w = base_w / depth_mid
            return re.sub(
                r"stroke-width:[0-9.]+px",
                f"stroke-width:{new_w:.3f}px",
                match.group(0),
                count=1,
            )

        (x1, y1), (x2, y2) = points
        half_a = 0.5 * base_w / da
        half_b = 0.5 * base_w / db
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        if length == 0:
            return match.group(0)
        nx, ny = -dy / length, dx / length
        p1 = (x1 + nx * half_a, y1 + ny * half_a)
        p2 = (x2 + nx * half_b, y2 + ny * half_b)
        p3 = (x2 - nx * half_b, y2 - ny * half_b)
        p4 = (x1 - nx * half_a, y1 - ny * half_a)
        pts = " ".join(f"{px:.2f},{py:.2f}" for px, py in (p1, p2, p3, p4))
        return (
            f"<polygon class='bond-{bond_i} atom-{a_i} atom-{b_i}' "
            f"points='{pts}' fill='{fill}' stroke='none' />"
        )

    svg = _bond_path_re.sub(bond_to_trapezoid, svg)

    def scale_joint(match: re.Match) -> str:
        d_attr, base_w_s = match.groups()
        if "Z" in d_attr or "z" in d_attr:
            return match.group(0)
        pts = [(float(x), float(y)) for x, y in _coord_re.findall(d_attr)]
        if len(pts) < 2:
            return match.group(0)
        mid = pts[len(pts) // 2]
        diffs = atom_svg_xy - np.array(mid)
        nearest = int(np.argmin(np.einsum("ij,ij->i", diffs, diffs)))
        depth = heavy_depth[nearest]
        new_w = float(base_w_s) / depth
        return re.sub(
            r"stroke-width:[0-9.]+px",
            f"stroke-width:{new_w:.3f}px",
            match.group(0),
            count=1,
        )

    svg = _joint_path_re.sub(scale_joint, svg)

    if frame_only:
        vb = _viewbox_re.search(svg)
        if vb is not None:
            vx, vy, vw, vh = (float(s) for s in vb.groups())
            pad = 0.015 * max(vw, vh)
            font_size = 0.035 * min(vw, vh)
            label = (
                f"<text x='{vx + vw - pad:.2f}' y='{vy + vh - pad:.2f}' "
                f"text-anchor='end' font-family='sans-serif' font-style='italic' "
                f"font-size='{font_size:.2f}' fill='#888888'>Frame-only</text>"
            )
            svg = svg.replace("</svg>", f"{label}</svg>", 1)

    png_buf = BytesIO()
    cairosvg.svg2png(
        bytestring=svg.encode("utf-8"),
        write_to=png_buf,
        scale=dpi / 96.0,
    )
    return svg, png_buf.getvalue()


def mirrored_view(view):
    """Return a copy of ``view`` with r1 and r3 negated. Equivalent to viewing
    the molecule from the opposite side: the 2D layout is reflected across r2
    (so atom labels redraw upright), and the depth axis flips so bonds that
    were in front of the page now go behind it. Two negations keep the frame
    right-handed.
    """
    mirrored_axes = view.axes.copy()
    mirrored_axes[0] = -mirrored_axes[0]
    mirrored_axes[2] = -mirrored_axes[2]
    return replace(view, axes=mirrored_axes)


def build_grid(original_pngs: list[bytes], mirror_pngs: list[bytes]) -> Image.Image:
    """Stack PNGs into a 2 x N grid: top row originals, bottom row mirrors.
    Cells are padded with white to a common size.
    """
    top = [Image.open(BytesIO(b)).convert("RGBA") for b in original_pngs]
    bot = [Image.open(BytesIO(b)).convert("RGBA") for b in mirror_pngs]
    cell_w = max(im.width for im in top + bot)
    cell_h = max(im.height for im in top + bot)
    n = len(top)
    grid = Image.new("RGBA", (cell_w * n, cell_h * 2), (255, 255, 255, 255))
    for i, (t, b) in enumerate(zip(top, bot, strict=True)):
        xt = i * cell_w + (cell_w - t.width) // 2
        yt = (cell_h - t.height) // 2
        grid.paste(t, (xt, yt), t)
        xb = i * cell_w + (cell_w - b.width) // 2
        yb = cell_h + (cell_h - b.height) // 2
        grid.paste(b, (xb, yb), b)
    return grid
