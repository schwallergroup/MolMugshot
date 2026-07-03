"""Principal-axis 2D views of 3D molecules.

Pipeline:
    1. Embed a 3D conformer and optimize it with a force field.
    2. Compute principal inertia axes (e1, e2, e3) over heavy atoms with
       unit mass (hydrogens excluded), ordered so I1 < I2 < I3. The view
       axis e3 is thus the direction of largest inertia, so for a quasi-flat
       molecule the default view looks down the plane's normal (face-on).
    3. Search a spiral of small tilts of e3 to find the view axis r3
       (and orthonormal r1, r2) that maximizes the minimum pairwise
       heavy-atom distance in the r1-r2 plane.
    4. Bake the (r1, r2, 0) projection into a conformer for 2D drawing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolDescriptors, rdMolTransforms

# --- 3D embedding ------------------------------------------------------------


def embed_3d(
    mol: Chem.Mol,
    seed: int = 22,
    force_field: str = "MMFF94s",
    max_iters: int = 500,
    n_confs: int = 3,
    n_retry_seeds: int = 4,
) -> Chem.Mol:
    """Return a copy of ``mol`` with one or more optimized 3D conformers.

    Strategy:
    1. Try ``EmbedMultipleConfs`` with ``n_confs`` candidates (one
       ``ETKDGv3`` call, many random tries).
    2. If that produces no conformer, retry ``EmbedMolecule`` up to
       ``n_retry_seeds`` times with progressively relaxed parameters
       (``useRandomCoords``, ``useSmallRingTorsions``, looser bounds).
    3. If everything fails, raise ``RuntimeError``.

    All conformers that survive the embedding step are kept and individually
    minimized; callers that only need one can use ``mol.GetConformer()``
    without an id (returns the first one). Downstream code can iterate over
    ``mol.GetConformers()`` to access alternates.

    Hydrogens are added before embedding (needed for sensible geometry)
    and kept on the returned molecule.
    """
    mol_h = Chem.AddHs(mol)

    # (1) Multi-conformer ETKDGv3 pass.
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    conf_ids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params))

    # (2) Single-conformer retries, progressively relaxing heuristics from
    # gentlest to harshest. Each tier costs a bit of geometric fidelity, so we
    # stop at the first one that works. The final MMFF/UFF minimization below
    # cleans up any residual buckling on unstrained rings.
    if not conf_ids:
        print(
            "Couldn't find a suitable structure with RDKit's heuristics, "
            "trying more permissive ones..."
        )
        tiers = [
            # Random coords + small-ring torsions: helps strained small rings.
            {"useRandomCoords": True, "useSmallRingTorsions": True},
            # Drop CSD-derived torsion preferences.
            {
                "useRandomCoords": True,
                "useSmallRingTorsions": True,
                "useExpTorsionAnglePrefs": False,
            },
            # Drop sp2 / aromatic-planarity "basic knowledge" — unlocks
            # helically strained PAHs like [6]helicene whose terminal rings
            # are forced close in space but far along the bond graph.
            {
                "useRandomCoords": True,
                "useSmallRingTorsions": True,
                "useExpTorsionAnglePrefs": False,
                "useBasicKnowledge": False,
            },
            # Last resort: loosen bounds smoothing and chirality enforcement.
            {
                "useRandomCoords": True,
                "useSmallRingTorsions": True,
                "useExpTorsionAnglePrefs": False,
                "useBasicKnowledge": False,
                "ignoreSmoothingFailures": True,
                "enforceChirality": False,
            },
        ]
        for k, overrides in enumerate(tiers[:n_retry_seeds]):
            params = AllChem.ETKDGv3()
            params.randomSeed = seed + 1 + k
            for attr, value in overrides.items():
                setattr(params, attr, value)
            if AllChem.EmbedMolecule(mol_h, params) == 0:
                conf_ids = [mol_h.GetConformer().GetId()]
                print(
                    f"embed_3d: succeeded on tier {k + 1}/{len(tiers)} "
                    f"(relaxed: {', '.join(overrides)})"
                )
                break

    if not conf_ids:
        raise RuntimeError(
            f"3D embedding failed after multi-conformer pass (n_confs={n_confs}) "
            f"and {n_retry_seeds} retries with relaxed parameters"
        )

    ff = force_field.upper()
    if ff.startswith("MMFF"):
        variant = "MMFF94s" if "S" in ff else "MMFF94"
        AllChem.MMFFOptimizeMoleculeConfs(
            mol_h, mmffVariant=variant, maxIters=max_iters
        )
    elif ff == "UFF":
        AllChem.UFFOptimizeMoleculeConfs(mol_h, maxIters=max_iters)
    else:
        raise ValueError(f"Unknown force field: {force_field!r}")
    return mol_h


# --- Inertia / principal axes -----------------------------------------------


def heavy_atom_coords(mol: Chem.Mol, conf_id: int = -1) -> np.ndarray:
    """Return an (N, 3) array of heavy-atom positions from a conformer."""
    conf = mol.GetConformer(conf_id)
    coords = [
        conf.GetAtomPosition(a.GetIdx())
        for a in mol.GetAtoms()
        if a.GetAtomicNum() != 1
    ]
    return np.array([[p.x, p.y, p.z] for p in coords], dtype=float)


def _heavy_index_map(mol: Chem.Mol) -> dict[int, int]:
    """Map original atom idx -> position in the heavy-only ordering used by
    ``heavy_atom_coords`` / ``heavy_atom_is_hetero``.
    """
    return {
        a.GetIdx(): k
        for k, a in enumerate(x for x in mol.GetAtoms() if x.GetAtomicNum() != 1)
    }


def linear_carbon_mask(mol: Chem.Mol, coords_2d: np.ndarray) -> np.ndarray:
    """Bool per heavy atom, True for carbons that RDKit will draw with an
    explicit "C" label in the given 2D projection.

    Mirrors RDKit's ``isLinearAtom`` (DrawMol.cpp): degree-2 (counting only
    heavy neighbors), both bonds of the same type, and the two bond vectors
    satisfy ``dot < -0.95`` (bond angle > arccos(-0.95) ~= 161.8 deg).
    """
    idx_map = _heavy_index_map(mol)
    mask = np.zeros(len(idx_map), dtype=bool)
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetIdx() not in idx_map:
            continue
        heavy_nbrs = [n for n in atom.GetNeighbors() if n.GetAtomicNum() != 1]
        if len(heavy_nbrs) != 2:
            continue
        b0 = mol.GetBondBetweenAtoms(atom.GetIdx(), heavy_nbrs[0].GetIdx())
        b1 = mol.GetBondBetweenAtoms(atom.GetIdx(), heavy_nbrs[1].GetIdx())
        if b0.GetBondType() != b1.GetBondType():
            continue
        k = idx_map[atom.GetIdx()]
        k0 = idx_map[heavy_nbrs[0].GetIdx()]
        k1 = idx_map[heavy_nbrs[1].GetIdx()]
        v0 = coords_2d[k0] - coords_2d[k]
        v1 = coords_2d[k1] - coords_2d[k]
        v0 = v0 / np.linalg.norm(v0)
        v1 = v1 / np.linalg.norm(v1)
        if float(v0 @ v1) < -0.95:
            mask[k] = True
    return mask


def terminal_methyl_mask(mol: Chem.Mol) -> np.ndarray:
    """Boolean per heavy atom (same order as ``heavy_atom_coords``), True for
    terminal CH3 carbons: a carbon with exactly one heavy neighbor and three
    hydrogens (explicit or implicit). Useful when methyls will be drawn as a
    "Me" label and therefore occupy visual space like a heteroatom.
    """
    return np.array(
        [
            a.GetAtomicNum() == 6
            and sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() != 1) == 1
            and a.GetTotalNumHs(includeNeighbors=True) == 3
            for a in mol.GetAtoms()
            if a.GetAtomicNum() != 1
        ]
    )


def heavy_atom_is_hetero(mol: Chem.Mol) -> np.ndarray:
    """Boolean array, one entry per heavy atom (same order as
    ``heavy_atom_coords``), True for non-carbon heavy atoms.
    """
    return np.array(
        [
            a.GetAtomicNum() not in (1, 6)
            for a in mol.GetAtoms()
            if a.GetAtomicNum() != 1
        ]
    )


def heavy_atom_is_terminal(mol: Chem.Mol) -> np.ndarray:
    """Boolean per heavy atom (same order as ``heavy_atom_coords``), True for
    terminal heavy atoms: those with fewer than two heavy neighbors (terminal
    methyls, carbonyl/hydroxyl oxygens, halides, ...). Excluding these from the
    score lets the view search align the molecular core, leaving the terminal
    atoms to the gradient relaxation step.
    """
    return np.array(
        [
            sum(1 for n in a.GetNeighbors() if n.GetAtomicNum() != 1) < 2
            for a in mol.GetAtoms()
            if a.GetAtomicNum() != 1
        ]
    )


def principal_axes(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Principal inertia axes with unit masses.

    Returns
    -------
    axes : (3, 3) ndarray
        Rows are e1, e2, e3 (unit, right-handed), ordered so that the
        corresponding principal moments satisfy I1 < I2 < I3. The view
        axis e3 points along the largest-inertia direction, which for a
        quasi-flat molecule is the normal to the molecular plane.
    moments : (3,) ndarray
        The principal moments (I1, I2, I3).
    """
    centered = coords - coords.mean(axis=0)
    # Inertia tensor with unit point masses: I = sum(|r|^2 I3 - r r^T)
    r2 = np.einsum("ij,ij->i", centered, centered)
    inertia = np.eye(3) * r2.sum() - centered.T @ centered

    moments, vecs = np.linalg.eigh(inertia)  # ascending: I1 < I2 < I3
    axes = vecs.T  # rows are e1, e2, e3

    # Make right-handed.
    if np.linalg.det(axes) < 0:
        axes[2] = -axes[2]
    return axes, moments


def project(coords: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """Express ``coords`` in the basis whose rows are ``axes`` (origin shifted
    to the centroid of ``coords``). Does not mutate the input.
    """
    centered = coords - coords.mean(axis=0)
    return centered @ axes.T


# --- View search -------------------------------------------------------------


def min_pairwise_distance(
    coords_2d: np.ndarray,
    halo_mask: np.ndarray | None = None,
    halo_radius: float = 0.0,
    include_mask: np.ndarray | None = None,
) -> float:
    """Smallest pairwise distance among rows of an (N, 2) array, optionally
    shrunk by per-atom halos.

    If ``halo_mask`` is given, the effective distance for each pair (i, j)
    is ``|p_i - p_j| - halo_radius * (halo_mask[i] + halo_mask[j])``. Atoms
    that get a drawn label (heteros, or carbons that would be drawn linear)
    occupy visual space; setting their mask entries to True forces the view
    search to keep them away from neighbors.

    If ``include_mask`` is given, only pairs whose *both* atoms are included
    are counted (pairs touching an excluded atom are ignored). Used to score on
    the molecular core alone by excluding terminal atoms. Ignored when fewer
    than two atoms remain.
    """
    n = coords_2d.shape[0]
    diffs = coords_2d[:, None, :] - coords_2d[None, :, :]
    d = np.sqrt(np.einsum("ijk,ijk->ij", diffs, diffs))
    if halo_mask is not None and halo_radius > 0:
        h = halo_mask.astype(float)
        d = d - halo_radius * (h[:, None] + h[None, :])
    if include_mask is not None and int(include_mask.sum()) >= 2:
        excluded = ~include_mask
        d[excluded, :] = np.inf
        d[:, excluded] = np.inf
    iu = np.triu_indices(n, k=1)
    return float(d[iu].min())


def _rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix that rotates by ``angle`` rad around unit ``axis``."""
    x, y, z = axis
    c, s = np.cos(angle), np.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ]
    )


def _tilted_frame(principal: np.ndarray, theta: float, phi: float) -> np.ndarray:
    """Tilt ``principal`` so e3 rotates by ``theta`` around the e1-e2 direction
    at azimuth ``phi`` (measured from e1 toward e2)."""
    e1, e2, e3 = principal
    if theta == 0.0:
        return principal.copy()
    tilt_dir = np.cos(phi) * e1 + np.sin(phi) * e2
    # Rotation axis = e3 x tilt_dir (lies in e1-e2 plane), angle = theta.
    axis = np.cross(e3, tilt_dir)
    axis /= np.linalg.norm(axis)
    R = _rodrigues(axis, theta)
    return np.stack([R @ e1, R @ e2, R @ e3])


def spiral_view_axes(
    principal: np.ndarray,
    max_tilt_deg: float = 60.0,
    n_samples: int = 361,
    n_turns: float = 3.0,
) -> Iterable[np.ndarray]:
    """Yield candidate (r1, r2, r3) frames spiraling out from (e1, e2, e3).

    The tilt of r3 from e3 grows linearly from 0 to ``max_tilt_deg`` while
    the azimuth around e3 winds ``n_turns`` times.
    """
    max_tilt = np.deg2rad(max_tilt_deg)
    # Always include the untilted frame as sample 0.
    yield principal.copy()
    for i in range(1, n_samples):
        t = i / (n_samples - 1)
        theta = t * max_tilt
        phi = t * n_turns * 2.0 * np.pi
        yield _tilted_frame(principal, theta, phi)


def fibonacci_view_axes(
    principal: np.ndarray,
    max_tilt_deg: float = 180.0,
    n_samples: int = 361,
) -> Iterable[np.ndarray]:
    """Yield candidate (r1, r2, r3) frames on a Fibonacci lattice inside the
    spherical cap of half-angle ``max_tilt_deg`` around e3.

    Sample 0 is the untilted frame; the remaining samples have uniform area
    density in the cap, with azimuth advancing by the golden angle.
    """
    max_tilt = np.deg2rad(max_tilt_deg)
    cos_max = np.cos(max_tilt)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    yield principal.copy()
    for i in range(1, n_samples):
        # Uniform area in the cap: cos(theta) uniform in [cos_max, 1].
        u = i / (n_samples - 1)
        cos_theta = 1.0 - u * (1.0 - cos_max)
        theta = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        phi = i * golden
        yield _tilted_frame(principal, theta, phi)


def _default_max_tilt_deg(method: str) -> float:
    """Sensible default cap half-angle by sampling method: 180 (full sphere)
    for fibonacci -- uniform density makes wide caps cheap -- and 60 for
    spiral, whose density depends on n_turns.
    """
    if method == "fibonacci":
        return 180.0
    if method == "spiral":
        return 60.0
    raise ValueError(f"Unknown sampling method: {method!r}")


def view_axes(
    principal: np.ndarray,
    max_tilt_deg: float | None = None,
    n_samples: int = 361,
    *,
    method: str = "fibonacci",
    n_turns: float = 3.0,
) -> Iterable[np.ndarray]:
    """Dispatch to ``fibonacci_view_axes`` or ``spiral_view_axes``.

    ``method`` is ``"fibonacci"`` (default) or ``"spiral"``. If
    ``max_tilt_deg`` is None, it defaults to 180 for fibonacci and 60 for
    spiral. ``n_turns`` is ignored for the Fibonacci lattice.
    """
    if max_tilt_deg is None:
        max_tilt_deg = _default_max_tilt_deg(method)
    if method == "fibonacci":
        return fibonacci_view_axes(principal, max_tilt_deg, n_samples)
    if method == "spiral":
        return spiral_view_axes(principal, max_tilt_deg, n_samples, n_turns)
    raise ValueError(f"Unknown sampling method: {method!r}")


@dataclass
class ViewResult:
    axes: np.ndarray  # (3, 3): rows r1, r2, r3
    min_distance: float  # min pairwise heavy-atom distance in r1-r2
    tilt_deg: float  # angle between r3 and e3, in degrees
    inplane_angle_deg: float  # in-plane rotation applied around r3


def align_inplane_max_inertia(
    heavy_coords: np.ndarray, frame: np.ndarray
) -> tuple[np.ndarray, float]:
    """Rotate ``frame`` around its r3 so r1 aligns with the long in-plane axis.

    The view axis r3 is fixed; we choose the in-plane rotation that aligns
    r1 with the direction of largest in-plane variance (equivalently, the
    rotation that maximizes inertia around r2). r2 is perpendicular to r1
    in the projection plane (right-handed). Downstream code maps r1 -> x
    and r2 -> y, so this gives a landscape-oriented drawing.

    Returns the new frame and the in-plane rotation angle in degrees.
    """
    proj = project(heavy_coords, frame)[:, :2]  # (N, 2) in (r1, r2)
    cov = proj.T @ proj
    _vals, vecs = np.linalg.eigh(cov)  # ascending
    # Direction of largest in-plane variance -> new r1.
    v_max = vecs[:, -1]
    alpha = np.arctan2(v_max[1], v_max[0])  # rotate (r1,r2) so r1 aligns with v_max
    c, s = np.cos(alpha), np.sin(alpha)
    r1_new = c * frame[0] - s * frame[1]
    r2_new = s * frame[0] + c * frame[1]
    new_frame = np.stack([r1_new, r2_new, frame[2]])
    return new_frame, float(np.rad2deg(alpha))


def top_n_views(
    heavy_coords: np.ndarray,
    principal: np.ndarray,
    max_tilt_deg: float | None = None,
    n: int = 1,
    n_samples: int = 361,
    n_turns: float = 3.0,
    is_hetero: np.ndarray | None = None,
    halo_radius: float = 0.0,
    mol: Chem.Mol | None = None,
    method: str = "fibonacci",
    min_separation_deg: float = 0.0,
    include_mask: np.ndarray | None = None,
) -> list[ViewResult]:
    """Return the top ``n`` views by minimum 2D heavy-atom distance, sorted
    best first. Each kept view has its in-plane rotation applied.

    If ``max_tilt_deg`` is None it defaults to 180 for fibonacci and 60 for
    spiral. ``min_separation_deg`` (alpha) requires every pair of kept
    views to have an r3-r3 angle in ``(alpha, pi - alpha)``, so neither
    near-duplicates *nor* near-antipodal views (which would just be each
    other's mirror) are picked together. Default 0 disables the filter.

    Other parameters match ``best_view``.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if max_tilt_deg is None:
        max_tilt_deg = _default_max_tilt_deg(method)
    e3 = principal[2]
    candidates: list[tuple[float, float, np.ndarray]] = []
    for frame in view_axes(
        principal, max_tilt_deg, n_samples, method=method, n_turns=n_turns
    ):
        proj = project(heavy_coords, frame)[:, :2]
        mask = None
        if halo_radius > 0:
            mask = np.zeros(proj.shape[0], dtype=bool)
            if is_hetero is not None:
                mask |= is_hetero
            if mol is not None:
                mask |= linear_carbon_mask(mol, proj)
        d = min_pairwise_distance(
            proj, halo_mask=mask, halo_radius=halo_radius, include_mask=include_mask
        )
        tilt = float(np.rad2deg(np.arccos(np.clip(np.dot(frame[2], e3), -1.0, 1.0))))
        candidates.append((d, tilt, frame))

    candidates.sort(key=lambda c: -c[0])

    cos_min = np.cos(np.deg2rad(min_separation_deg))
    kept: list[tuple[float, float, np.ndarray]] = []
    for d, tilt, frame in candidates:
        if len(kept) >= n:
            break
        if min_separation_deg > 0 and any(
            abs(float(np.dot(frame[2], k[2][2]))) > cos_min for k in kept
        ):
            continue
        kept.append((d, tilt, frame))

    results: list[ViewResult] = []
    for d, tilt, frame in kept:
        aligned, alpha = align_inplane_max_inertia(heavy_coords, frame)
        results.append(
            ViewResult(
                axes=aligned,
                min_distance=d,
                tilt_deg=tilt,
                inplane_angle_deg=alpha,
            )
        )
    return results


def find_rotatable_dihedrals(mol: Chem.Mol) -> list[tuple[int, int, int, int]]:
    """Return ``(i, j, k, l)`` atom-index quadruples for every non-terminal,
    non-ring single bond ``j-k``, with ``i`` a heavy neighbor of ``j`` (not ``k``)
    and ``l`` a heavy neighbor of ``k`` (not ``j``).

    Each bond yields TWO entries: ``(i, j, k, l)`` and ``(l, k, j, i)``. RDKit's
    ``SetDihedralDeg`` rotates the subtree on the ``l`` side around the ``j-k``
    axis while ``i``'s side stays anchored, so swapping the ordering changes
    which subtree moves in the lab frame. The two are equivalent up to a rigid
    rotation around ``j-k``, but project differently onto a fixed view axis,
    so we treat them as separate candidates.

    Bonds where either side lacks a heavy neighbor besides the bond partner
    are skipped: rotating them moves only hydrogens, which can't change
    heavy-atom 2D distances.
    """
    patt = Chem.MolFromSmarts("[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]")
    out: list[tuple[int, int, int, int]] = []
    for j, k in mol.GetSubstructMatches(patt):
        i = next(
            (
                n.GetIdx()
                for n in mol.GetAtomWithIdx(j).GetNeighbors()
                if n.GetIdx() != k and n.GetAtomicNum() != 1
            ),
            None,
        )
        l = next(
            (
                n.GetIdx()
                for n in mol.GetAtomWithIdx(k).GetNeighbors()
                if n.GetIdx() != j and n.GetAtomicNum() != 1
            ),
            None,
        )
        if i is None or l is None:
            continue
        out.append((i, j, k, l))
        out.append((l, k, j, i))
    return out


def _score_under_fixed_axes(
    mol: Chem.Mol,
    axes: np.ndarray,
    halo_radius: float,
    is_hetero: np.ndarray | None,
    include_mask: np.ndarray | None = None,
) -> float:
    """``min_pairwise_distance`` of heavy atoms projected onto a fixed lab frame."""
    heavy = heavy_atom_coords(mol)
    proj = project(heavy, axes)[:, :2]
    mask: np.ndarray | None = None
    if halo_radius > 0:
        mask = np.zeros(proj.shape[0], dtype=bool)
        if is_hetero is not None:
            mask |= is_hetero
        mask |= linear_carbon_mask(mol, proj)
    return min_pairwise_distance(
        proj, halo_mask=mask, halo_radius=halo_radius, include_mask=include_mask
    )


def refine_dihedrals_for_view(
    mol: Chem.Mol,
    axes: np.ndarray,
    *,
    halo_radius: float = 0.0,
    is_hetero: np.ndarray | None = None,
    n_iterations: int = 10,
    probe_delta_deg: float | None = None,
    n_scan_steps: int = 60,
    impact_epsilon: float = 1e-4,
    seed: int = 22,
    verbose: bool = True,
    record: list[np.ndarray] | None = None,
    include_mask: np.ndarray | None = None,
) -> float:
    """Mutate ``mol``'s conformer in place to improve the min-2D-distance score
    under a fixed ``axes`` lab frame, by rotating non-terminal, non-ring single
    bonds. Returns the final score.

    ``include_mask`` is forwarded to the scorer to restrict which atoms count
    (e.g. core-only, excluding terminal atoms).

    Each of the ``n_iterations`` rounds: probes every rotatable bond by
    +/- ``probe_delta_deg``, tags those whose score change exceeds
    ``impact_epsilon``, picks one tagged bond uniformly at random, then scans
    its dihedral over 360 degrees in ``n_scan_steps`` steps and sets it to the
    angle that maximizes the score. Stops early only if no bond is impactful.

    If ``record`` is given, a heavy-atom coordinate snapshot
    (``heavy_atom_coords``) is appended after each accepted rotation, for
    animating the refinement.
    """

    def _score() -> float:
        return _score_under_fixed_axes(mol, axes, halo_radius, is_hetero, include_mask)

    dihedrals = find_rotatable_dihedrals(mol)
    if not dihedrals:
        return _score()

    # By default align the probe step to the scan resolution: a bond is then
    # "impactful" iff the next-best scan step would improve the score.
    if probe_delta_deg is None:
        probe_delta_deg = 360.0 / n_scan_steps

    rng = np.random.default_rng(seed)
    conf = mol.GetConformer()
    score = _score()
    if verbose:
        print(
            f"  starting rotatable bonds scan: {len(dihedrals)} candidate "
            f"dihedrals (each bond counted twice for the two rotation sides), "
            f"start score={score:.4f}, up to {n_iterations} round(s)"
        )

    for it in range(n_iterations):
        # Shuffle and probe lazily: the first impactful dihedral is uniformly
        # sampled from the impactful set (same distribution as picking randomly
        # after a full probe), but we stop probing as soon as we find one.
        order = rng.permutation(len(dihedrals))
        picked: tuple[int, int, int, int] | None = None
        n_probed = 0
        for idx in order:
            dih = dihedrals[int(idx)]
            n_probed += 1
            a0 = rdMolTransforms.GetDihedralDeg(conf, *dih)
            rdMolTransforms.SetDihedralDeg(conf, *dih, a0 + probe_delta_deg)
            s_plus = _score()
            rdMolTransforms.SetDihedralDeg(conf, *dih, a0 - probe_delta_deg)
            s_minus = _score()
            rdMolTransforms.SetDihedralDeg(conf, *dih, a0)
            if (s_plus - score) > impact_epsilon or (s_minus - score) > impact_epsilon:
                picked = dih
                break

        if picked is None:
            if verbose:
                print(f"  round {it + 1}: no impactful bond, stopping")
            break

        a0 = rdMolTransforms.GetDihedralDeg(conf, *picked)
        best_a, best_s = a0, score
        for step in range(n_scan_steps):
            a = a0 + 360.0 * step / n_scan_steps
            rdMolTransforms.SetDihedralDeg(conf, *picked, a)
            s = _score()
            if s > best_s:
                best_s, best_a = s, a
        rdMolTransforms.SetDihedralDeg(conf, *picked, best_a)
        if verbose:
            print(
                f"  round {it + 1}/{n_iterations}: bond {picked[1]}-{picked[2]} "
                f"angle {a0:.1f} -> {best_a:.1f}, "
                f"score {score:.4f} -> {best_s:.4f} "
                f"(probed {n_probed}/{len(dihedrals)})"
            )
        score = best_s
        if record is not None:
            record.append(heavy_atom_coords(mol))
    return score


def closest_pair_push(
    coords_2d: np.ndarray,
    coord_count: list[int],
    halo_mask: np.ndarray | None = None,
    halo_radius: float = 0.0,
) -> list[tuple[int, np.ndarray]]:
    """Gradient-ascent push(es) on the score's closest pair.

    Finds the closest (halo-adjusted) pair among the (N, 2) points — the only
    non-zero entries of the min-distance gradient — and returns
    ``(index, move_vector)`` for *both* atoms, in opposite directions that
    increase their separation. Each move is weighted by
    ``(total - num_neighbors) / total`` (``total`` = the pair's combined
    heavy-neighbor count), so the less-connected atom moves more while both
    still move, which keeps the relaxation from stalling. The returned vector is
    the unit direction scaled by that weight; the caller multiplies by the step
    size. ``coord_count[k]`` is atom k's heavy-neighbor count.
    """
    diffs = coords_2d[:, None, :] - coords_2d[None, :, :]
    d = np.sqrt(np.einsum("ijk,ijk->ij", diffs, diffs))
    if halo_mask is not None and halo_radius > 0:
        h = halo_mask.astype(float)
        d = d - halo_radius * (h[:, None] + h[None, :])
    np.fill_diagonal(d, np.inf)
    i, j = (int(x) for x in np.unravel_index(np.argmin(d), d.shape))
    delta = coords_2d[i] - coords_2d[j]
    dist = float(np.hypot(delta[0], delta[1]))
    direction = delta / dist if dist > 1e-9 else np.array([1.0, 0.0])

    n_i, n_j = coord_count[i], coord_count[j]
    total = n_i + n_j
    # Fewer neighbors -> larger weight -> larger move. total == 0 means two
    # disconnected atoms; move both fully.
    w_i = 1.0 if total == 0 else (total - n_i) / total
    w_j = 1.0 if total == 0 else (total - n_j) / total
    moves: list[tuple[int, np.ndarray]] = []
    if w_i > 0:
        moves.append((i, direction * w_i))
    if w_j > 0:
        moves.append((j, -direction * w_j))
    return moves


def relax_layout_for_view(
    mol: Chem.Mol,
    axes: np.ndarray,
    *,
    target_min_distance: float = 0.4,
    step_size: float = 0.01,
    max_steps: int = 300,
    halo_radius: float = 0.0,
    is_hetero: np.ndarray | None = None,
    verbose: bool = True,
    record: list[np.ndarray] | None = None,
) -> float:
    """Nudge heavy atoms apart in the view plane to lift the min 2D distance.

    Gradient ascent on the score (the minimum pairwise heavy-atom distance):
    each step locates the closest pair and pushes them apart along the line
    joining them by ``step_size``, repeating until the score reaches
    ``target_min_distance`` or ``max_steps`` is hit. Only the closest pair has a
    non-zero gradient; when the two atoms differ in heavy-atom coordination only
    the less-connected one is moved (terminal atoms shift more freely than
    branch points), and on a tie both move.

    Displacements happen in the (r1, r2) plane of ``axes`` and are written back
    into ``mol``'s conformer in the lab frame with r3 (depth) untouched, so the
    re-projected drawing shows the decluttered layout while the depth cue is
    preserved. Mutates ``mol`` in place and returns the final score.

    If ``record`` is given, a heavy-atom coordinate snapshot is appended after
    each step, for animating the relaxation.
    """
    conf = mol.GetConformer()
    heavy_idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() != 1]
    coord_count = [
        sum(1 for n in mol.GetAtomWithIdx(gi).GetNeighbors() if n.GetAtomicNum() != 1)
        for gi in heavy_idx
    ]
    r1, r2 = axes[0], axes[1]

    def _proj_mask() -> tuple[np.ndarray, np.ndarray | None]:
        proj = project(heavy_atom_coords(mol), axes)[:, :2]
        mask: np.ndarray | None = None
        if halo_radius > 0:
            mask = np.zeros(proj.shape[0], dtype=bool)
            if is_hetero is not None:
                mask |= is_hetero
            mask |= linear_carbon_mask(mol, proj)
        return proj, mask

    proj, mask = _proj_mask()
    score = min_pairwise_distance(proj, halo_mask=mask, halo_radius=halo_radius)
    steps = 0
    while steps < max_steps and score < target_min_distance:
        for pos, dirn in closest_pair_push(proj, coord_count, mask, halo_radius):
            disp = step_size * (dirn[0] * r1 + dirn[1] * r2)
            p = conf.GetAtomPosition(heavy_idx[pos])
            conf.SetAtomPosition(
                heavy_idx[pos], (p.x + disp[0], p.y + disp[1], p.z + disp[2])
            )
        proj, mask = _proj_mask()
        score = min_pairwise_distance(proj, halo_mask=mask, halo_radius=halo_radius)
        steps += 1
        if record is not None:
            record.append(heavy_atom_coords(mol))

    if verbose:
        print(f"    layout relax: {steps} step(s), min 2D dist -> {score:.3f}")
    return score


def best_view(
    heavy_coords: np.ndarray,
    principal: np.ndarray,
    max_tilt_deg: float | None = None,
    n_samples: int = 361,
    n_turns: float = 3.0,
    is_hetero: np.ndarray | None = None,
    halo_radius: float = 0.0,
    mol: Chem.Mol | None = None,
    method: str = "fibonacci",
) -> ViewResult:
    """Convenience wrapper: ``top_n_views(..., n=1)[0]``."""
    return top_n_views(
        heavy_coords,
        principal,
        max_tilt_deg,
        n=1,
        n_samples=n_samples,
        n_turns=n_turns,
        is_hetero=is_hetero,
        halo_radius=halo_radius,
        mol=mol,
        method=method,
    )[0]


# --- Bake the view into a 2D-ready conformer --------------------------------


def view_with_depth(
    mol: Chem.Mol,
    axes: np.ndarray,
    depth_span: float = 1.5,
    depth_min: float = 0.5,
    conf_id: int = -1,
) -> tuple[Chem.Mol, np.ndarray]:
    """Project all atoms onto (r1, r2, r3), then apply a uniform homothety so
    the heavy-atom r3 extent equals ``depth_span``, then shift r3 so the
    heavy-atom minimum sits at ``depth_min``. The returned conformer holds
    (r1, r2, 0); the r3 (depth) coordinate per atom is returned separately
    for use as a depth cue (e.g. bond widths).
    """
    out = Chem.Mol(mol)
    conf = out.GetConformer(conf_id)

    all_xyz = np.array(
        [
            [
                conf.GetAtomPosition(a.GetIdx()).x,
                conf.GetAtomPosition(a.GetIdx()).y,
                conf.GetAtomPosition(a.GetIdx()).z,
            ]
            for a in out.GetAtoms()
        ]
    )
    heavy_mask = np.array([a.GetAtomicNum() != 1 for a in out.GetAtoms()])
    centroid = all_xyz[heavy_mask].mean(axis=0)
    proj = (all_xyz - centroid) @ axes.T  # (N, 3) in (r1, r2, r3)

    # Homothety centered at the origin so heavy-atom r3 span equals depth_span.
    heavy_r3 = proj[heavy_mask, 2]
    r3_span = heavy_r3.max() - heavy_r3.min()
    if r3_span <= 1e-9:
        # Flat view (e.g. the 2D fallback, looking straight down the plane):
        # there is no depth cue, so park every atom on the far plane. Bond
        # widths then come out uniform at the native ACS stroke (width =
        # base_width / depth, so the largest depth is the thinnest line).
        proj[:, 2] = depth_min + depth_span
    else:
        proj *= depth_span / r3_span
        # Shift along r3 so the heavy-atom minimum lands at depth_min.
        heavy_r3 = proj[heavy_mask, 2]
        proj[:, 2] += depth_min - heavy_r3.min()

    for atom in out.GetAtoms():
        i = atom.GetIdx()
        conf.SetAtomPosition(i, (float(proj[i, 0]), float(proj[i, 1]), 0.0))
    return out, proj[:, 2]


def flatten_to_view(mol: Chem.Mol, axes: np.ndarray, conf_id: int = -1) -> Chem.Mol:
    """Return a copy of ``mol`` whose conformer holds the (r1, r2, 0) view.

    All atoms (including hydrogens, if present) are projected. The origin is
    placed at the centroid of *heavy* atoms so the view is consistent with
    the inertia analysis.
    """
    out = Chem.Mol(mol)
    conf = out.GetConformer(conf_id)

    all_xyz = np.array(
        [
            [
                conf.GetAtomPosition(a.GetIdx()).x,
                conf.GetAtomPosition(a.GetIdx()).y,
                conf.GetAtomPosition(a.GetIdx()).z,
            ]
            for a in out.GetAtoms()
        ]
    )
    heavy_mask = np.array([a.GetAtomicNum() != 1 for a in out.GetAtoms()])
    centroid = all_xyz[heavy_mask].mean(axis=0)
    projected = (all_xyz - centroid) @ axes.T  # (N, 3) in (r1, r2, r3)

    for atom in out.GetAtoms():
        i = atom.GetIdx()
        conf.SetAtomPosition(i, (float(projected[i, 0]), float(projected[i, 1]), 0.0))
    return out


# --- Is a 3D-derived mugshot worth it? --------------------------------------


@dataclass
class MugshotDecision:
    """Outcome of :func:`assess_2d_depiction`.

    ``useful`` is True when the flat 2D depiction is ambiguous and a
    3D-derived view should be searched. ``reason`` is one of ``"bridged"``,
    ``"close_atoms"``, ``"long_bond"`` or ``"flat_ok"``. ``min_distance``,
    ``max_bond_ratio`` and ``n_bridgehead`` are the diagnostics behind the
    decision. ``mol_2d`` is a copy of the input carrying the freshly computed
    2D conformer. ``fallback_view`` is the flat view to forward when ``useful``
    is False: looking down +z onto the 2D coordinates, rotated in-plane so the
    long molecular axis is horizontal (maximal inertia about y).
    """

    useful: bool
    reason: str
    min_distance: float
    max_bond_ratio: float
    n_bridgehead: int
    mol_2d: Chem.Mol
    fallback_view: ViewResult


def _heavy_bond_lengths_2d(mol: Chem.Mol, coords_2d: np.ndarray) -> list[float]:
    """2D lengths of every heavy-heavy bond, in heavy-atom-index order."""
    idx_map = _heavy_index_map(mol)
    lengths: list[float] = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtom(), bond.GetEndAtom()
        if a.GetIdx() not in idx_map or b.GetIdx() not in idx_map:
            continue
        p = coords_2d[idx_map[a.GetIdx()]]
        q = coords_2d[idx_map[b.GetIdx()]]
        lengths.append(float(np.linalg.norm(p - q)))
    return lengths


def assess_2d_depiction(
    mol: Chem.Mol,
    *,
    halo_radius: float = 0.5,
    close_atom_threshold: float = 0.2,
    long_bond_ratio: float = 1.5,
) -> MugshotDecision:
    """Inspect ``mol``'s plain 2D depiction and report whether a 3D-derived
    mugshot would add value, with the diagnostics behind the call.

    Computes a fresh RDKit 2D depiction and flags it as needing a mugshot when
    any of:

    * the molecule is **bridged** -- it has at least one bridgehead atom
      (rings sharing more than one bond). Bridged ring systems are inherently
      three-dimensional, so a flat depiction loses the bridge geometry even
      when no atoms overlap and no bond is stretched; or
    * the halo-shrunk minimum pairwise heavy-atom distance drops below
      ``close_atom_threshold`` -- atoms or their drawn labels (heteroatoms and
      carbons RDKit would render with an explicit "C") collide in the flat
      drawing; or
    * some bond is longer than ``long_bond_ratio`` times the mean 2D bond
      length -- the flat layout had to stretch a bond (e.g. an awkward
      macrocycle), a hint the depiction is poor.

    When none fire, the flat depiction is unambiguous: ``useful`` is False
    and ``fallback_view`` looks straight down +z onto the 2D coordinates,
    rotated in-plane for a landscape orientation.

    The input ``mol`` is not mutated; the 2D conformer lives on the returned
    ``mol_2d`` copy.
    """
    work = Chem.Mol(mol)
    AllChem.Compute2DCoords(work)

    # Bridged ring systems are inherently 3D; a bridgehead atom is enough to
    # warrant a mugshot regardless of how clean the flat layout happens to be.
    n_bridgehead = int(rdMolDescriptors.CalcNumBridgeheadAtoms(work))
    bridged = n_bridgehead > 0

    heavy = heavy_atom_coords(work)
    coords_2d = heavy[:, :2]

    # Flat view to forward if no mugshot is needed: identity frame (looking
    # down +z) with the long axis rotated onto x (max inertia about y).
    aligned, alpha = align_inplane_max_inertia(heavy, np.eye(3))

    n_heavy = heavy.shape[0]
    if n_heavy < 2:
        # A single heavy atom can never collide, stretch a bond, or be bridged.
        view = ViewResult(
            axes=aligned,
            min_distance=float("inf"),
            tilt_deg=0.0,
            inplane_angle_deg=alpha,
        )
        return MugshotDecision(False, "flat_ok", float("inf"), 0.0, 0, work, view)

    mask = heavy_atom_is_hetero(work) | linear_carbon_mask(work, coords_2d)
    min_dist = min_pairwise_distance(coords_2d, halo_mask=mask, halo_radius=halo_radius)

    lengths = _heavy_bond_lengths_2d(work, coords_2d)
    mean_len = float(np.mean(lengths)) if lengths else 0.0
    max_ratio = (max(lengths) / mean_len) if mean_len > 0 else 0.0

    close = min_dist < close_atom_threshold
    long_bond = max_ratio > long_bond_ratio
    if bridged:
        reason = "bridged"
    elif close:
        reason = "close_atoms"
    elif long_bond:
        reason = "long_bond"
    else:
        reason = "flat_ok"

    view = ViewResult(
        axes=aligned, min_distance=min_dist, tilt_deg=0.0, inplane_angle_deg=alpha
    )
    return MugshotDecision(
        bridged or close or long_bond,
        reason,
        min_dist,
        max_ratio,
        n_bridgehead,
        work,
        view,
    )


def _coerce_mol(mol_or_smiles: Chem.Mol | str) -> Chem.Mol:
    """Accept either an RDKit ``Mol`` or a SMILES string, returning a ``Mol``.
    Raises ``ValueError`` on an unparseable SMILES.
    """
    if isinstance(mol_or_smiles, str):
        mol = Chem.MolFromSmiles(mol_or_smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES: {mol_or_smiles!r}")
        return mol
    return mol_or_smiles


def molmugshot_is_useful(
    mol: Chem.Mol | str,
    *,
    halo_radius: float = 0.5,
    close_atom_threshold: float = 0.2,
    long_bond_ratio: float = 1.5,
) -> bool:
    """True when a 3D-derived mugshot is worth computing for ``mol`` (a ``Mol``
    or a SMILES string), False when the plain 2D depiction is already
    unambiguous.

    Thin boolean wrapper over :func:`assess_2d_depiction`; use that directly
    when you also want the diagnostics or the flat fallback view.
    """
    return assess_2d_depiction(
        _coerce_mol(mol),
        halo_radius=halo_radius,
        close_atom_threshold=close_atom_threshold,
        long_bond_ratio=long_bond_ratio,
    ).useful


def molmugshot_if_useful(
    mol: Chem.Mol | str,
    *,
    halo_radius: float = 0.5,
    close_atom_threshold: float = 0.2,
    long_bond_ratio: float = 1.5,
    seed: int = 22,
    force_field: str = "MMFF94s",
    n_samples: int = 361,
    method: str = "fibonacci",
) -> tuple[Chem.Mol, ViewResult]:
    """Route ``mol`` (a ``Mol`` or a SMILES string) to the cheap 2D path or the
    full 3D path and return the ``(mol_to_draw, view)`` to hand to
    :func:`molmugshot.draw_acs_rdkit.render_view` (or
    :func:`molmugshot.draw_acs_rdkit.render_image` for a PIL image).

    * If :func:`assess_2d_depiction` deems the flat drawing unambiguous, returns
      the molecule carrying the 2D conformer and the flat fallback view (looking
      down +z, long axis horizontal) -- no 3D embedding needed.
    * Otherwise embeds a 3D conformer and searches for the best view (the normal
      3D mugshot pipeline), returning that 3D molecule and view.

    This is the basic router: the 3D branch runs a single-conformer
    :func:`best_view` search. The CLI layers a multi-conformer sweep, dihedral
    refinement and gradient relaxation on top; see ``cli._compute_views``.
    """
    mol = _coerce_mol(mol)
    decision = assess_2d_depiction(
        mol,
        halo_radius=halo_radius,
        close_atom_threshold=close_atom_threshold,
        long_bond_ratio=long_bond_ratio,
    )
    if not decision.useful:
        return decision.mol_2d, decision.fallback_view

    mol_3d = embed_3d(mol, seed=seed, force_field=force_field)
    heavy = heavy_atom_coords(mol_3d)
    principal, _moments = principal_axes(heavy)
    view = best_view(
        heavy,
        principal,
        n_samples=n_samples,
        is_hetero=heavy_atom_is_hetero(mol_3d),
        halo_radius=halo_radius,
        mol=mol_3d,
        method=method,
    )
    return mol_3d, view
