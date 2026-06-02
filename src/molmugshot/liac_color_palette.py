"""LIAC color palette.

Colors used for the LIAC molecule colormap, stored as ``#rrggbb`` hex strings
ready to drop into matplotlib / RDKit. ``LIAC_COLOR_PALETTE`` preserves the
original ordering (including the deliberate repeat); ``LIAC_MOLECULE_COLORMAP``
exposes just the first six colors that make up the molecule colormap.
"""

# The first six colors form the LIAC molecule colormap.
LIAC_MOLECULE_COLORMAP = [
    "#fed06a",  # 1st color in molecule colormap LIAC
    "#f7ab7f",  # 2nd color in molecule colormap LIAC
    "#e58b95",  # 3rd color in molecule colormap LIAC
    "#ce6fac",  # 4th color in molecule colormap LIAC
    "#c484d1",  # 5th color in molecule colormap LIAC
    "#a980d0",  # 6th color in molecule colormap LIAC
]

# Full palette, in original order (the molecule colormap repeats once).
LIAC_COLOR_PALETTE = [
    "#fed06a",
    "#f7ab7f",
    "#e58b95",
    "#ce6fac",
    "#c484d1",
    "#a980d0",
    "#a9c7ff",
    "#b9ffb4",
    "#e3e3e3",
    "#828282",
    "#008080",
    "#aa6e28",
    "#e6194b",  # repeat once here
    "#fed06a",
    "#f7ab7f",
    "#e58b95",
    "#ce6fac",
    "#c484d1",
    "#a980d0",
    "#a9c7ff",
    "#b9ffb4",
    "#e3e3e3",
    "#828282",
    "#008080",
    "#aa6e28",
    "#f032e6",
    "#d2f53c",
    "#fabebe",
    "#e6beff",
    "#fffac8",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#000080",
    "#808080",
    "#e3e3e3",
    "#e6194b",
    "#000000",
]


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    """Convert a ``#rrggbb`` string to an (r, g, b) tuple of floats in [0, 1]."""
    h = hex_color.lstrip("#")
    return (
        int(h[0:2], 16) / 255.0,
        int(h[2:4], 16) / 255.0,
        int(h[4:6], 16) / 255.0,
    )


# Palette as RGB floats in [0, 1], ready for RDKit highlight color dicts.
LIAC_PALETTE_RGB = [_hex_to_rgb01(h) for h in LIAC_COLOR_PALETTE]


def atom_map_color(map_num: int) -> tuple[float, float, float] | None:
    """Return the highlight color for an atom map number, or ``None`` when the
    atom is unmapped.

    Atom map ``0`` means "no mapping" and yields ``None`` (conceptually a fully
    transparent color at index 0). Map numbers ``1, 2, ...`` index into
    ``LIAC_PALETTE_RGB`` starting at its first color, wrapping around for map
    numbers larger than the palette so every mapped atom gets a color.
    """
    if map_num <= 0:
        return None
    return LIAC_PALETTE_RGB[(map_num - 1) % len(LIAC_PALETTE_RGB)]
