"""Unit cell: lattice matrices, lattice parameters, crystal systems."""
from __future__ import annotations

import numpy as np

_SG_TO_CRYSTAL_SYSTEM: list[tuple[range, str]] = [
    (range(1, 3), 'triclinic'),
    (range(3, 16), 'monoclinic'),
    (range(16, 75), 'orthorhombic'),
    (range(75, 143), 'tetragonal'),
    (range(143, 168), 'trigonal'),
    (range(168, 195), 'hexagonal'),
    (range(195, 231), 'cubic'),
]


def crystal_system_from_space_group(sg: int) -> str:
    """Crystal system of a space-group number (1-230)."""
    for rng, name in _SG_TO_CRYSTAL_SYSTEM:
        if sg in rng:
            return name
    raise ValueError(f"Space group number {sg} is outside the valid range 1–230.")


def infer_crystal_system(a: float, b: float, c: float, alpha: float, beta: float, gamma: float,
                         tol: float = 5e-2) -> str:
    """Crystal system from the metric (angles in degrees): the most symmetric system the cell fits."""
    def eq(x: float, y: float) -> bool:
        return abs(x - y) < tol

    all90 = eq(alpha, 90.) and eq(beta, 90.) and eq(gamma, 90.)
    if eq(a, b) and eq(b, c) and all90:
        return 'cubic'
    if eq(a, b) and eq(alpha, 90.) and eq(beta, 90.) and eq(gamma, 120.):
        return 'hexagonal'
    if eq(a, b) and all90:
        return 'tetragonal'
    if eq(a, b) and eq(b, c) and eq(alpha, beta) and eq(beta, gamma) and not eq(alpha, 90.):
        return 'trigonal'
    if all90:
        return 'orthorhombic'
    if eq(alpha, 90.) and eq(gamma, 90.):
        return 'monoclinic'
    return 'triclinic'


def lattice_matrix(a: float, b: float, c: float, alpha: float, beta: float, gamma: float) -> np.ndarray:
    """3×3 direct lattice matrix A whose column i is the i-th lattice vector (Å); angles in degrees.

    Crystal Cartesian frame of ImageD11 (Busing & Levy 1967, eq. 3; ImageD11.unitcell.B):
        a* (reciprocal) along x
        b* in the xy-plane
        c along z
    so orientation matrices U (crystal -> sample) are the same as ImageD11's. For a cell with all angles 90°
    this is a along x, b along y, c along z.
    """
    if alpha == 90.0 and beta == 90.0 and gamma == 90.0:
        ar = np.deg2rad(alpha)
        br = np.deg2rad(beta)
        gr = np.deg2rad(gamma)
        A = np.zeros((3, 3))
        A[:, 0] = [a, 0.0, 0.0]
        A[:, 1] = [b * np.cos(gr), b * np.sin(gr), 0.0]
        cx = c * np.cos(br)
        cy = c * (np.cos(ar) - np.cos(br) * np.cos(gr)) / np.sin(gr)
        A[:, 2] = [cx, cy, np.sqrt(max(0.0, c * c - cx * cx - cy * cy))]
        return A
    ca, cb, cg = (np.cos(np.deg2rad(x)) for x in (alpha, beta, gamma))
    g = np.array([[a * a, a * b * cg, a * c * cb],
                  [a * b * cg, b * b, b * c * ca],
                  [a * c * cb, b * c * ca, c * c]])                 # metric tensor
    gi = np.linalg.inv(g)
    astar, bstar, cstar = np.sqrt(np.diag(gi))
    cos_bs = gi[0, 2] / (astar * cstar)
    cos_gs = gi[0, 1] / (astar * bstar)
    B = np.array([[astar, bstar * cos_gs, cstar * cos_bs],
                  [0.0, bstar * np.sqrt(1 - cos_gs ** 2), -cstar * np.sqrt(1 - cos_bs ** 2) * ca],
                  [0.0, 0.0, 1.0 / c]])                           # columns a*, b*, c* (no 2 pi)
    return np.linalg.inv(B).T


def lattice_parameters_from_rows(M: np.ndarray):
    """(a, b, c, alpha, beta, gamma) of a matrix whose ROWS are the lattice vectors (angles in degrees)."""
    M = np.asarray(M, dtype=float)
    a_v, b_v, c_v = M[0], M[1], M[2]
    a = np.linalg.norm(a_v)
    b = np.linalg.norm(b_v)
    c = np.linalg.norm(c_v)
    alpha = float(np.degrees(np.arccos(np.clip(np.dot(b_v, c_v) / (b * c), -1., 1.))))
    beta = float(np.degrees(np.arccos(np.clip(np.dot(a_v, c_v) / (a * c), -1., 1.))))
    gamma = float(np.degrees(np.arccos(np.clip(np.dot(a_v, b_v) / (a * b), -1., 1.))))
    return float(a), float(b), float(c), alpha, beta, gamma


def reciprocal_lattice(A):
    """Reciprocal lattice matrix B = 2π (A⁻¹)ᵀ (columns a*, b*, c*, with the 2π) of a direct matrix A (columns)."""
    return 2 * np.pi * np.linalg.inv(A).T
