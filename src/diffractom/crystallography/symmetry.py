"""Crystal symmetry: space-group operations in Miller-index space and as Cartesian Laue rotations."""
from __future__ import annotations

import numpy as np

from .cif_parser import _parse_sym_op
from . import point_groups

# Integer HKL-space operations of each crystal system's point group (used without space-group operations)
_HKL_OPERATIONS = {
    'triclinic': point_groups.trivial_permutation,
    'monoclinic': point_groups.cyclic_2_permutation,
    'orthorhombic': point_groups.orthorhombic_permutation,
    'tetragonal': point_groups.tetragonal_permutation,
    'trigonal': point_groups.trigonal_permutation,
    'hexagonal': point_groups.hexagonal_permutation,
    'cubic': point_groups.cubic_permutation,
}


def normalize_crystal_system(system: str | None) -> str:
    """Lower case; 'rhombohedral' -> 'trigonal'; None -> 'triclinic'."""
    s = (system or 'triclinic').lower()
    return 'trigonal' if 'rhombohedral' in s else s


def hkl_operations_for_system(system: str | None) -> list[np.ndarray]:
    """Integer 3×3 operations on Miller indices of a crystal system's point group."""
    ops = _HKL_OPERATIONS.get(normalize_crystal_system(system), point_groups.trivial_permutation)
    return [np.rint(p.astype(int)) for p in ops]


def hkl_operations(sym_op_strings: list[str]) -> list[np.ndarray]:
    """Unique integer operations on Miller indices from space-group operation strings ('x,y,z', ...).

    A direct-space operation W (fractional coordinates) acts on Miller indices as (W⁻¹)ᵀ; space-group
    rotations have det ±1, so W⁻¹ is an integer matrix.
    """
    hkl_ops: list[np.ndarray] = []
    seen: set[tuple] = set()
    for op_str in sym_op_strings:
        rows = _parse_sym_op(op_str)          # 3 rows [cx, cy, cz, offset]
        W = np.array([[r[0], r[1], r[2]] for r in rows], dtype=float)
        if np.max(np.abs(W - np.rint(W))) > 0.1:   # not an integer matrix (malformed operation)
            continue
        W_int = np.rint(W).astype(int)
        det = int(round(np.linalg.det(W_int)))
        if abs(det) != 1:
            continue
        W_hkl = np.rint(np.linalg.inv(W)).astype(int).T
        key = tuple(W_hkl.ravel())
        if key not in seen:
            seen.add(key)
            hkl_ops.append(W_hkl)
    if not hkl_ops:
        hkl_ops.append(np.eye(3, dtype=int))
    return hkl_ops


def equivalent_hkls(hkl: tuple, ops: list[np.ndarray]) -> list[tuple]:
    """All Miller indices equivalent to hkl under the operations and Friedel's law, without duplicates."""
    v = np.asarray(hkl, dtype=int)
    seen: set[tuple] = set()
    result: list[tuple] = []
    for R in ops:
        w = tuple(int(x) for x in R @ v)
        for candidate in (w, tuple(-x for x in w)):
            if candidate not in seen:
                seen.add(candidate)
                result.append(candidate)
    return result


def laue_rotations_cartesian(sym_op_strings: list[str], A: np.ndarray) -> np.ndarray | None:
    """Proper rotations of the Laue group of a space group, as Cartesian matrices in the frame of the direct lattice
    matrix A (columns = lattice vectors): R = A W A^-1 for every operation W (fractional), with -W for improper ones.
    Returns (G, 3, 3), or None if the operations do not give orthogonal matrices (inconsistent cell)."""
    Ainv = np.linalg.inv(A)
    out, seen = [], set()
    for op_str in sym_op_strings:
        W = np.array([r[:3] for r in _parse_sym_op(op_str)], dtype=float)
        if np.max(np.abs(W - np.rint(W))) > 0.1 or abs(abs(np.linalg.det(W)) - 1) > 1e-6:
            continue
        W = np.rint(W)
        if np.linalg.det(W) < 0:
            W = -W
        R = A @ W @ Ainv
        u, _, vt = np.linalg.svd(R)
        Rc = u @ vt                                       # nearest orthogonal matrix (rounding in the cell)
        if np.max(np.abs(R - Rc)) > 1e-3:
            return None
        key = tuple(np.round(Rc, 6).ravel())
        if key not in seen:
            seen.add(key)
            out.append(Rc)
    return np.array(out) if out else None
