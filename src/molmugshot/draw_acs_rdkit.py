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

from molmugshot.liac_color_palette import atom_map_color
from molmugshot.principal_view import view_with_depth

# Atom-map halo radius as a fraction of the rendered (SVG) bond length. Sizing
# against the on-screen bond length keeps halos proportional to the drawn atoms
# regardless of molecule size, which RDKit's coordinate-space highlightRadius
# does not.
_HALO_RADIUS_FRAC = 0.48
# Same-map bond halos are the bond's own depth-cued width (base_width / depth)
# scaled by this factor (so the halo grows with the same 1/depth resize that
# fattens the bond), plus a small constant rim (a fraction of the SVG bond
# length) that keeps thin far bonds visibly highlighted.
_HALO_BOND_SCALE = 2.6
_HALO_BOND_CONST_FRAC = 0.1

# A double/triple-bond line longer than this multiple of the bond's *shortest*
# drawn line is degenerate: near an end-on view RDKit trims the offset inner line
# to its neighbor bonds, and that intersection runs off to infinity so the line
# is drawn ~10x too long. Measured: real explosions run 12-17x while legitimately
# trimmed inner lines stay under 3x, so 5x sits in the clear gap between them.
_EXPLODED_INNER_LINE_MULT = 5.0
# Pi-line offset from the main bond line, as a multiple of the bond's own
# (depth-cued) stroke width -- so it scales with the drawn bond, not the molecule
# size (an end-on bond is short in 2D; a length-proportional offset would vanish).
_PI_LINE_GAP_MULT = 3.0

_coord_re = re.compile(r"(-?\d+\.?\d*),(-?\d+\.?\d*)")


_RGB = tuple[float, float, float]


def _rgb_to_hex(rgb: _RGB) -> str:
    """Convert an (r, g, b) tuple of floats in [0, 1] to a ``#rrggbb`` string."""
    return "#{:02x}{:02x}{:02x}".format(*(round(c * 255) for c in rgb))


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


def _demote_to_single_bonds(mol: Chem.Mol) -> None:
    """Demote every bond to single and clear aromaticity so the drawer renders a
    skeletal frame (no parallel double-bond lines, no aromatic circles).
    SetNoImplicit avoids ghost-H labels on atoms that become under-valent after
    the demotion (e.g. aromatic C)."""
    for bond in mol.GetBonds():
        bond.SetBondType(Chem.BondType.SINGLE)
        bond.SetIsAromatic(False)
    for atom in mol.GetAtoms():
        atom.SetIsAromatic(False)
        atom.SetNoImplicit(True)


def _apply_methyl_labels(mol: Chem.Mol) -> None:
    """Render terminal CH3 carbons as 'Me' labels."""
    for atom in mol.GetAtoms():
        if (
            atom.GetAtomicNum() == 6
            and atom.GetDegree() == 1
            and atom.GetTotalNumHs(includeNeighbors=True) == 3
        ):
            atom.SetProp("atomLabel", "Me")


_bond_poly_re = re.compile(
    r"<polygon class='bond-\d+ atom-(\d+) atom-(\d+)' "
    r"points='([^']+)' fill='#000000' stroke='none' />"
)


def _repair_exploded_multibonds(
    svg: str,
    atom_svg_xy: np.ndarray,
    heavy_depth: np.ndarray,
    base_bond_w: float,
) -> str:
    """Repair RDKit's degenerate double/triple inner lines near end-on views.

    RDKit trims a multibond's offset inner line(s) to the neighbor bonds; when
    the bond is foreshortened (viewed near end-on) that trim intersection runs
    off to infinity and the inner line is drawn ~10x too long. The main
    (atom-to-atom) line is always fine, so within each bond we compare line
    lengths: any line longer than ``_EXPLODED_INNER_LINE_MULT`` of the bond's
    *shortest* line is degenerate. We delete it and redraw it as a clean parallel
    offset of the shortest sane line -- offset by a multiple of the stroke width
    so the pi line stays visible on a short bond. Handles one or both inner lines
    (double vs triple) by counting the exploded ones. Only touches degenerate
    lines; normal double bonds are left as RDKit drew them.
    """
    groups: dict[tuple[int, int], list[re.Match]] = {}
    for m in _bond_poly_re.finditer(svg):
        groups.setdefault((int(m.group(1)), int(m.group(2))), []).append(m)

    def line_length(pts: list[tuple[float, float]]) -> float:
        # A bond polygon is a thin quad; its length is the largest gap between
        # any two vertices (robust to point ordering and to the tiny width).
        return max(
            ((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2) ** 0.5 for p in pts for q in pts
        )

    deletions: list[str] = []
    additions: list[str] = []
    for (a, b), matches in groups.items():
        if len(matches) < 2:  # single line -- nothing to repair
            continue
        parsed = []
        for m in matches:
            pts = [(float(x), float(y)) for x, y in _coord_re.findall(m.group(3))]
            parsed.append((line_length(pts), m, pts))
        shortest = min(t[0] for t in parsed)
        if shortest <= 1e-6:
            continue
        exploded = [t for t in parsed if t[0] > _EXPLODED_INNER_LINE_MULT * shortest]
        good = [t for t in parsed if t[0] <= _EXPLODED_INNER_LINE_MULT * shortest]
        if not exploded or not good:
            continue
        # Redraw from the longest sane line (closest to the true bond length).
        main_pts = max(good, key=lambda t: t[0])[2]
        pa, pb = atom_svg_xy[a], atom_svg_xy[b]
        span = float(((pb[0] - pa[0]) ** 2 + (pb[1] - pa[1]) ** 2) ** 0.5)
        ux, uy = pb[0] - pa[0], pb[1] - pa[1]
        # Unit perpendicular to the bond (straight up if the projection is a point).
        nx, ny = (-uy / span, ux / span) if span > 1e-6 else (0.0, -1.0)
        mid_depth = 0.5 * (heavy_depth[a] + heavy_depth[b])
        gap = _PI_LINE_GAP_MULT * base_bond_w / mid_depth
        offsets = [gap] if len(exploded) == 1 else [gap, -gap]
        for off in offsets:
            shifted = " ".join(
                f"{px + nx * off:.2f},{py + ny * off:.2f}" for px, py in main_pts
            )
            additions.append(
                f"<polygon points='{shifted}' fill='#000000' stroke='none' />"
            )
        deletions.extend(t[1].group(0) for t in exploded)

    for dead in deletions:
        svg = svg.replace(dead, "", 1)
    if additions:
        svg = svg.replace("</svg>", "".join(additions) + "</svg>", 1)
    return svg


def _collect_atom_map_halos(
    mol: Chem.Mol,
) -> tuple[dict[int, _RGB], dict[tuple[int, int], _RGB]]:
    """Read atom map numbers off ``mol`` and return the LIAC highlight colors.

    Returns ``(atom_colors, bond_colors)``: atom_colors maps atom idx -> rgb,
    and bond_colors maps (begin, end) -> rgb for bonds whose two atoms share a
    map number. Also clears the map numbers so the drawer doesn't render them
    as labels.
    """
    map_nums = [atom.GetAtomMapNum() for atom in mol.GetAtoms()]
    atom_colors: dict[int, _RGB] = {}
    bond_colors: dict[tuple[int, int], _RGB] = {}
    if not any(n > 0 for n in map_nums):
        return atom_colors, bond_colors
    for atom in mol.GetAtoms():
        color = atom_map_color(atom.GetAtomMapNum())
        if color is not None:
            atom_colors[atom.GetIdx()] = color
        # Drop the map number so the drawer doesn't render it as a label.
        atom.SetAtomMapNum(0)
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if map_nums[a] > 0 and map_nums[a] == map_nums[b]:
            color = atom_map_color(map_nums[a])
            if color is not None:
                bond_colors[(a, b)] = color
    return atom_colors, bond_colors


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
        _demote_to_single_bonds(mol_2d)

    if methyl_labels:
        _apply_methyl_labels(mol_2d)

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

    # Atom-map highlighting: if the molecule carries atom map numbers, draw a
    # colored halo behind each mapped atom (and along bonds whose two atoms
    # share a map number) instead of rendering the explicit, ugly map-number
    # labels. The halos are injected as SVG post-processing further down so
    # their radius can track the rendered atom scale, which RDKit's
    # coordinate-space highlightRadius cannot.
    atom_halo_colors, bond_halo_colors = _collect_atom_map_halos(mol_2d)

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

    # Halo geometry, derived from the rendered (SVG) scale so it tracks the
    # drawn atoms. Atom discs and same-map bond bands (the latter built inside
    # bond_to_trapezoid, where depth-cued widths are known) are accumulated and
    # injected beneath the skeleton after all bond post-processing.
    has_map_halos = bool(atom_halo_colors or bond_halo_colors)
    if has_map_halos and len(atom_svg_xy) >= 2:
        d2 = np.sum((atom_svg_xy[:, None, :] - atom_svg_xy[None, :, :]) ** 2, axis=-1)
        np.fill_diagonal(d2, np.inf)
        svg_bond_len = float(np.median(np.sqrt(d2.min(axis=1))))
    else:
        svg_bond_len = 10.0
    full_halo_r = _HALO_RADIUS_FRAC * svg_bond_len
    halo_bond_const = _HALO_BOND_CONST_FRAC * svg_bond_len
    # Base bond stroke width (constant in ACS mode); used to size bare-carbon
    # discs by the same depth law as the bond halos.
    base_bw_match = re.search(r"class='bond-[^']*'[^>]*?stroke-width:([0-9.]+)px", svg)
    base_bond_w = float(base_bw_match.group(1)) if base_bw_match else 0.6
    # Atoms RDKit drew a glyph for appear as a lone class='atom-N' (bond
    # elements carry the 'bond-..' prefix); bare-vertex carbons have none.
    labeled_atoms = {int(m) for m in re.findall(r"class='atom-(\d+)'", svg)}
    bond_halo_lookup = {frozenset(k): v for k, v in bond_halo_colors.items()}
    bond_halo_parts: list[str] = []

    def halo_radius(idx: int) -> float:
        # Labeled atoms (glyphs) get a fixed atom-scale disc; bare-vertex
        # carbons instead match the depth-cued bond-halo half-width at that
        # vertex, so the highlight flows as one continuous ribbon and the disc
        # grows/shrinks with depth just like the bonds.
        if idx in labeled_atoms:
            return full_halo_r
        return (
            _HALO_BOND_SCALE * (0.5 * base_bond_w / heavy_depth[idx]) + halo_bond_const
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

        halo_color = bond_halo_lookup.get(frozenset((int(a_i), int(b_i))))

        if len(points) > 2:
            depth_mid = 0.5 * (da + db)
            new_w = base_w / depth_mid
            if halo_color is not None:
                # Trace the same multi-segment line (double-bond inner line,
                # aromatic) scaled up (plus the constant rim, applied to both
                # sides) so the color peeks around it.
                halo_w = _HALO_BOND_SCALE * new_w + 2 * halo_bond_const
                hc = _rgb_to_hex(halo_color)
                bond_halo_parts.append(
                    f"<path d='{d_attr}' fill='none' stroke='{hc}' "
                    f"stroke-width='{halo_w:.3f}' stroke-linecap='round' "
                    f"stroke-linejoin='round' />"
                )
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
        if halo_color is not None:
            # Band half-width is the bond's own depth-cued half-width scaled up
            # (so it grows by the same 1/depth resize factor that fattens the
            # bond) plus a constant rim that keeps thin far bonds visible. The
            # atom discs (drawn separately) round off the endpoints.
            ha = _HALO_BOND_SCALE * half_a + halo_bond_const
            hb = _HALO_BOND_SCALE * half_b + halo_bond_const
            corners = (
                (x1 + nx * ha, y1 + ny * ha),
                (x2 + nx * hb, y2 + ny * hb),
                (x2 - nx * hb, y2 - ny * hb),
                (x1 - nx * ha, y1 - ny * ha),
            )
            hpts = " ".join(f"{px:.2f},{py:.2f}" for px, py in corners)
            bond_halo_parts.append(
                f"<polygon points='{hpts}' fill='{_rgb_to_hex(halo_color)}' />"
            )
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

    if has_map_halos:
        # Bond bands first, then atom discs on top, all beneath the skeleton
        # (inserted right after the white background rect).
        atom_parts = [
            f"<circle cx='{atom_svg_xy[idx][0]:.2f}' cy='{atom_svg_xy[idx][1]:.2f}' "
            f"r='{halo_radius(idx):.2f}' fill='{_rgb_to_hex(color)}' />"
            for idx, color in atom_halo_colors.items()
        ]
        halo_group = (
            "<g class='atom-map-halos'>"
            + "".join(bond_halo_parts)
            + "".join(atom_parts)
            + "</g>"
        )
        svg = svg.replace("</rect>", "</rect>" + halo_group, 1)

    # Repair RDKit's degenerate double/triple inner lines near end-on views
    # (delete the exploded line, redraw a clean parallel pi line). frame_only has
    # no multibonds, so this is a no-op there.
    if not frame_only:
        svg = _repair_exploded_multibonds(svg, atom_svg_xy, heavy_depth, base_bond_w)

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


def render_image(mol_3d: Chem.Mol, view, **kwargs) -> Image.Image:
    """Like :func:`render_view` but return the rendering as a PIL ``Image``.

    Convenience wrapper for callers (e.g. notebooks) that want an image object
    to ``.save()`` or display directly, rather than ``(svg, png_bytes)``. All
    keyword arguments are forwarded to :func:`render_view`.
    """
    _svg, png = render_view(mol_3d, view, **kwargs)
    return Image.open(BytesIO(png))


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
