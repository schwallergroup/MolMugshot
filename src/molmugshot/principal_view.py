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
from rdkit.Chem import AllChem, rdMolTransforms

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
) -> float:
    """Smallest pairwise distance among rows of an (N, 2) array, optionally
    shrunk by per-atom halos.

    If ``halo_mask`` is given, the effective distance for each pair (i, j)
    is ``|p_i - p_j| - halo_radius * (halo_mask[i] + halo_mask[j])``. Atoms
    that get a drawn label (heteros, or carbons that would be drawn linear)
    occupy visual space; setting their mask entries to True forces the view
    search to keep them away from neighbors.
    """
    n = coords_2d.shape[0]
    diffs = coords_2d[:, None, :] - coords_2d[None, :, :]
    d = np.sqrt(np.einsum("ijk,ijk->ij", diffs, diffs))
    if halo_mask is not None and halo_radius > 0:
        h = halo_mask.astype(float)
        d = d - halo_radius * (h[:, None] + h[None, :])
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
        d = min_pairwise_distance(proj, halo_mask=mask, halo_radius=halo_radius)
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
    return min_pairwise_distance(proj, halo_mask=mask, halo_radius=halo_radius)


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
) -> float:
    """Mutate ``mol``'s conformer in place to improve the min-2D-distance score
    under a fixed ``axes`` lab frame, by rotating non-terminal, non-ring single
    bonds. Returns the final score.

    Each of the ``n_iterations`` rounds: probes every rotatable bond by
    +/- ``probe_delta_deg``, tags those whose score change exceeds
    ``impact_epsilon``, picks one tagged bond uniformly at random, then scans
    its dihedral over 360 degrees in ``n_scan_steps`` steps and sets it to the
    angle that maximizes the score. Stops early only if no bond is impactful.
    """
    dihedrals = find_rotatable_dihedrals(mol)
    if not dihedrals:
        return _score_under_fixed_axes(mol, axes, halo_radius, is_hetero)

    # By default align the probe step to the scan resolution: a bond is then
    # "impactful" iff the next-best scan step would improve the score.
    if probe_delta_deg is None:
        probe_delta_deg = 360.0 / n_scan_steps

    rng = np.random.default_rng(seed)
    conf = mol.GetConformer()
    score = _score_under_fixed_axes(mol, axes, halo_radius, is_hetero)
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
            s_plus = _score_under_fixed_axes(mol, axes, halo_radius, is_hetero)
            rdMolTransforms.SetDihedralDeg(conf, *dih, a0 - probe_delta_deg)
            s_minus = _score_under_fixed_axes(mol, axes, halo_radius, is_hetero)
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
            s = _score_under_fixed_axes(mol, axes, halo_radius, is_hetero)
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
    if r3_span <= 0:
        raise ValueError("degenerate r3 span; cannot apply depth scaling")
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
