"""Material: a crystal phase (unit cell, symmetry, atoms or neutron sites) and its powder reflections.

The pieces live in their own modules: cell.py (lattice matrices, crystal systems), symmetry.py (space-group operations
in Miller-index space, Laue rotations), scattering.py (X-ray and neutron structure factors), cif_parser.py. Material
holds a phase and the arrays the operators read: ``reflections`` (one row per reflection family), ``h_vecs`` /
``h_vecs_normed`` (reciprocal vectors of the families) and ``point_group_matrices`` (the proper rotations of the
Laue group).
"""

from __future__ import annotations

import warnings
from typing import Sequence

import numpy as np

from . import point_groups
from .cell import (crystal_system_from_space_group, infer_crystal_system, lattice_matrix,
                   lattice_parameters_from_rows, reciprocal_lattice)
from .cif_parser import parse_cif, _ops_from_space_group, expand_asymmetric_unit
from .form_factors import element_symbol
from .scattering import neutron_sf_squared, xray_structure_factor
from .space_group_centering import resolve_space_group, centering_of, satisfies_centering_condition
from .symmetry import (equivalent_hkls, hkl_operations, hkl_operations_for_system, laue_rotations_cartesian,
                       normalize_crystal_system)

HC_KEV_A = 12.39842  # h c in keV Å: wavelength (Å) = HC_KEV_A / energy (keV)

REFLECTION_DTYPE = np.dtype([
    ('hkl', 'i4', (3,)),
    ('multiplicity', 'i4'),
    ('d_spacing', 'f8'),
    ('two_theta', 'f8'),     # radians (0 if no wavelength was given)
    ('sf_squared', 'f8'),    # |F|^2 of one reflection of the family, electrons^2, with Debye-Waller; NaN if no atoms
])


def _order_reflections(key, hkl, rel_tol=1e-9):
    """Sort order by key (2θ, or -d), deterministic across machines: keys equal to rel_tol (families with the same
    d-spacing that are not symmetry-equivalent, e.g. hkl / khl in 6/m, 4/m, -3) are ordered by hkl instead of by
    last-bit float noise, which differs between CPUs (index files made on one machine picked other reflections on
    another, 2026-12-07)."""
    key = np.asarray(key, dtype=float)
    order = np.argsort(key, kind="stable")
    if key.size < 2:
        return order
    tol = rel_tol * max(float(np.abs(key).max()), 1e-300)
    ks = key[order]
    start = 0
    for i in range(1, key.size + 1):
        if i == key.size or ks[i] - ks[start] > tol:
            if i - start > 1:
                grp = order[start:i]
                h = hkl[grp]
                order[start:i] = grp[np.lexsort((h[:, 2], h[:, 1], h[:, 0]))]
            start = i
    return order


def _resolve_inputs(*, wavelength_A=None, energy_keV=None, min_two_theta=None, max_two_theta=None, q_min=None,
                    q_max=None, hkl_list=None) -> tuple:
    """(q_min, q_max, wavelength_A) from the reflection-selection arguments of the factories."""
    if wavelength_A is not None and energy_keV is not None:
        raise ValueError("Give wavelength_A or energy_keV, not both.")
    lam = None
    if wavelength_A is not None:
        lam = float(wavelength_A)
    elif energy_keV is not None:
        lam = HC_KEV_A / float(energy_keV)
    if q_min is not None and q_max is not None:
        return float(q_min), float(q_max), lam
    if min_two_theta is not None and max_two_theta is not None and lam is not None:
        q_lo = (4.0 * np.pi / lam) * np.sin(float(min_two_theta) / 2.0)
        q_hi = (4.0 * np.pi / lam) * np.sin(float(max_two_theta) / 2.0)
        return max(0.0, q_lo), q_hi, lam
    if hkl_list is not None:
        return 0.0, np.inf, lam
    raise ValueError("Insufficient input: provide q_min+q_max, or (wavelength/energy + two-theta range), or an "
                     "explicit hkl_list.")


class Material:
    """A crystal phase for powder (ring) diffraction and Bragg-edge imaging.

    Build it with a factory (from_cif, from_sites, from_lattice_parameters, from_neutron_sites) or incrementally
    (set_space_group, set_lattice, load_cif, set_neutron_sites, then compute_reflections).

    Attributes
    ----------
    name, crystal_system, space_group_number, space_group_symbol, lattice_params ({a, b, c, alpha, beta, gamma},
    Å and degrees).
    direct_lattice : (3, 3) direct lattice matrix A, columns = lattice vectors (Å), ImageD11's crystal frame.
    reciprocal_lattice : (3, 3) B = 2π (A⁻¹)ᵀ, columns a*, b*, c* (Å⁻¹).
    basis_frac, elements, occupancies, uiso : all atoms of the cell (fractional coordinates, element symbols,
        occupancies, isotropic U in Å², NaN: unknown); None without an atomic basis. anomalous {element: (f', f'')}.
    sym_ops : the space-group operations ('x,y,z' strings) if known; hkl_operations: their action on Miller indices.
    laue_rotations : (G, 3, 3) Cartesian proper rotations of the Laue group (from sym_ops) or None.
    neutron_sites : (M, 5) [x, y, z, b_coh (fm), u² (Å²)] or None.
    reflections : structured array (REFLECTION_DTYPE), one row per reflection family, sorted by 2θ.
    hkl, h_vecs, h_vecs_normed, point_group_matrices : the arrays the operators read (Miller indices, B h, unit
        vectors, (G, 9) float32 rotations).
    """

    def __init__(self, name: str = ''):
        self.name: str = name
        self.crystal_system: str | None = None
        self.space_group_number: int | None = None
        self.space_group_symbol: str | None = None
        self.lattice_params: dict | None = None
        self.direct_lattice: np.ndarray | None = None
        self.reciprocal_lattice: np.ndarray | None = None
        self.basis_frac: np.ndarray | None = None
        self.elements: list | None = None
        self.occupancies: np.ndarray | None = None
        self.uiso: np.ndarray | None = None
        self.anomalous: dict | None = None
        self.sym_ops: list[str] | None = None
        self.hkl_operations: list[np.ndarray] | None = None
        self.laue_rotations: np.ndarray | None = None
        self.neutron_sites: np.ndarray | None = None
        self.reflections: np.ndarray | None = None
        self.wavelength_A: float | None = None     # the wavelength of compute_reflections (the operators' default)
        self.hkl: np.ndarray | None = None
        self.h_vecs: np.ndarray | None = None
        self.h_vecs_normed: np.ndarray | None = None
        self.point_group_matrices: np.ndarray | None = None

    def __repr__(self) -> str:
        sg = f", {self.space_group_symbol} ({self.space_group_number})" if self.space_group_symbol else ""
        return f"Material({self.name!r}, {self.crystal_system}{sg}, {len(self)} reflection families)"

    # ------------------------------------------------------------------ setters
    def set_space_group(self, number: int | None = None, symbol: str | None = None) -> None:
        """Set the space group by number or Hermann-Mauguin symbol (the other one is looked up)."""
        number, symbol = resolve_space_group(number=number, symbol=symbol)
        self.space_group_number = number
        self.space_group_symbol = symbol
        self.crystal_system = crystal_system_from_space_group(number)

    def set_lattice(self, a: float, b: float, c: float, alpha: float = 90.0, beta: float = 90.0,
                    gamma: float = 90.0) -> None:
        """Set the cell (Å, degrees) and its lattice matrices. The crystal system comes from the space group if set,
        else from the metric."""
        a, b, c, alpha, beta, gamma = (float(v) for v in (a, b, c, alpha, beta, gamma))
        self.lattice_params = dict(a=a, b=b, c=c, alpha=alpha, beta=beta, gamma=gamma)
        if self.space_group_number is not None:
            self.crystal_system = crystal_system_from_space_group(self.space_group_number)
        else:
            self.crystal_system = infer_crystal_system(a, b, c, alpha, beta, gamma)
        self.direct_lattice = lattice_matrix(a, b, c, alpha, beta, gamma)
        self.reciprocal_lattice = reciprocal_lattice(self.direct_lattice)
        if self.sym_ops:                       # a new cell: the Laue rotations in its frame
            self.laue_rotations = laue_rotations_cartesian(self.sym_ops, self.direct_lattice)

    def set_symmetry_operations(self, sym_op_strings: list[str]) -> None:
        """Space-group operations ('x,y,z' strings): reflection families group by their action on Miller indices, and
        the pole-figure symmetry uses their Cartesian Laue rotations (instead of the crystal-system table)."""
        self.sym_ops = list(sym_op_strings)
        self.hkl_operations = hkl_operations(sym_op_strings)
        if self.direct_lattice is not None:
            self.laue_rotations = laue_rotations_cartesian(sym_op_strings, self.direct_lattice)

    def load_cif(self, cif_path) -> None:
        """Read cell, space group, atoms and symmetry operations from a CIF (reflections: compute_reflections)."""
        cif = parse_cif(cif_path)
        self.name = cif['name']
        self.space_group_number = cif['space_group_number']
        self.space_group_symbol = cif['space_group_symbol']
        self.set_lattice(cif['a'], cif['b'], cif['c'], cif['alpha'], cif['beta'], cif['gamma'])
        if len(cif['basis']) > 0:
            self.basis_frac = cif['basis']
            self.elements = cif['elements']
            self.occupancies = cif['occupancies']
            self.uiso = cif.get('uiso')
            if self.uiso is not None and np.any(np.isnan(self.uiso)):
                warnings.warn(f"{cif_path}: no displacement parameter (U/B) for some sites; their Debye-Waller "
                              "factor is set to 1. Set Material.set_displacement() to override.", stacklevel=2)
        if cif.get('sym_ops'):
            self.set_symmetry_operations(cif['sym_ops'])

    def set_displacement(self, U: float | dict | None = None, B: float | dict | None = None) -> None:
        """Isotropic displacement parameters (Å²): one value for all sites, or {element: value}; give U or B
        (B = 8 pi^2 U). Recompute the reflections afterwards (compute_reflections)."""
        if (U is None) == (B is None):
            raise ValueError("Give exactly one of U and B.")
        val, scale = (U, 1.0) if U is not None else (B, 1.0 / (8.0 * np.pi ** 2))
        n = 0 if self.elements is None else len(self.elements)
        if isinstance(val, dict):
            val = {element_symbol(k): v for k, v in val.items()}
            self.uiso = np.array([val.get(element_symbol(e), np.nan) * scale for e in self.elements])
        else:
            self.uiso = np.full(n, float(val) * scale)

    def set_neutron_sites(self, sites) -> None:
        """Neutron scattering sites, rows [x, y, z, b_coh, u²]: fractional coordinates, coherent scattering length
        (fm), isotropic mean-square displacement (Å², Debye-Waller factor exp(-|G|² u²/2)). The column layout of the
        MATLAB atomos_*.txt files without the atom index. Can be added to a material built from a CIF."""
        arr = np.asarray(sites, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[1] != 5:
            raise ValueError(f"sites must have shape (N_atoms, 5): [x, y, z, b_coh_fm, u2_A2], got {arr.shape}")
        self.neutron_sites = arr

    # ------------------------------------------------------------------ factories
    @classmethod
    def from_cif(cls, cif_path, *, wavelength_A: float | None = None, energy_keV: float | None = None,
                 min_two_theta: float | None = None, max_two_theta: float | None = None, q_min: float | None = None,
                 q_max: float | None = None, hkl_list: Sequence | None = None, intensity_cutoff_fraction: float = 0.0,
                 name: str | None = None) -> 'Material':
        """A material from a CIF file, with its X-ray reflections.

        Wavelength: wavelength_A (Å) or energy_keV (λ = 12.39842 / E). Reflections: q_min + q_max (Å⁻¹, q = 2π/d),
        or min_two_theta + max_two_theta (radians) with a wavelength, or hkl_list. intensity_cutoff_fraction: drop
        families with m |F|² below this fraction of the strongest.
        """
        mat = cls()
        mat.load_cif(cif_path)
        if name is not None:
            mat.name = name
        q_lo, q_hi, lam = _resolve_inputs(wavelength_A=wavelength_A, energy_keV=energy_keV,
                                          min_two_theta=min_two_theta, max_two_theta=max_two_theta, q_min=q_min,
                                          q_max=q_max, hkl_list=hkl_list)
        mat.compute_reflections(q_min=q_lo, q_max=q_hi, wavelength_A=lam, hkl_list=hkl_list,
                                intensity_cutoff_fraction=intensity_cutoff_fraction)
        return mat

    @classmethod
    def from_sites(cls, sites, *, a: float, b: float | None = None, c: float | None = None, alpha: float = 90.0,
                   beta: float = 90.0, gamma: float = 90.0, space_group: str | int | None = None,
                   sym_ops: Sequence[str] | None = None, name: str = 'material', wavelength_A: float | None = None,
                   energy_keV: float | None = None, min_two_theta: float | None = None,
                   max_two_theta: float | None = None, q_min: float | None = None, q_max: float | None = None,
                   hkl_list: Sequence | None = None, intensity_cutoff_fraction: float = 0.0) -> 'Material':
        """A material from its asymmetric unit, as a CIF would describe it.

        sites : list of (element, x, y, z) or (element, x, y, z, occupancy) or (element, x, y, z, occupancy, U),
            fractional coordinates, U the isotropic displacement in Å² (default 0: no Debye-Waller factor).
        space_group : Hermann-Mauguin symbol (e.g. 'P 63/m m c', 'R -3 m:H') or number; its operations come from
            gemmi (optional dependency). Or give sym_ops, a list of 'x,y,z' operation strings (incl. centering).
        The reflection arguments are those of from_cif.
        """
        if sym_ops is None:
            if space_group is None:
                raise ValueError("Give space_group or sym_ops.")
            symbol = space_group if isinstance(space_group, str) else None
            number = space_group if not isinstance(space_group, str) else None
            sym_ops = _ops_from_space_group(symbol, number)
        mat = cls(name=name)
        if isinstance(space_group, int):
            mat.set_space_group(number=space_group)
        elif isinstance(space_group, str):
            mat.space_group_symbol = space_group
        mat.set_lattice(a, a if b is None else b, a if c is None else c, alpha, beta, gamma)
        asym = []
        for site in sites:
            elem, x, y, z = site[:4]
            occ = float(site[4]) if len(site) > 4 else 1.0
            u = float(site[5]) if len(site) > 5 else 0.0
            asym.append({'sym': element_symbol(elem), 'fx': float(x), 'fy': float(y), 'fz': float(z), 'occ': occ,
                         'uiso': u, 'label': elem})
        basis, elements, occ, uiso, _ = expand_asymmetric_unit(asym, list(sym_ops))
        mat.basis_frac = np.array(basis, dtype=float)
        mat.elements = elements
        mat.occupancies = np.array(occ, dtype=float)
        mat.uiso = np.array(uiso, dtype=float)
        mat.set_symmetry_operations(list(sym_ops))
        q_lo, q_hi, lam = _resolve_inputs(wavelength_A=wavelength_A, energy_keV=energy_keV,
                                          min_two_theta=min_two_theta, max_two_theta=max_two_theta, q_min=q_min,
                                          q_max=q_max, hkl_list=hkl_list)
        mat.compute_reflections(q_min=q_lo, q_max=q_hi, wavelength_A=lam, hkl_list=hkl_list,
                                intensity_cutoff_fraction=intensity_cutoff_fraction)
        return mat

    @classmethod
    def from_lattice_parameters(cls, *, a: float | None = None, b: float | None = None, c: float | None = None,
                                alpha: float = 90.0, beta: float = 90.0, gamma: float = 90.0,
                                lattice_matrix: np.ndarray | None = None, lattice_matrix_kind: str = 'direct',
                                reciprocal_has_2pi: bool = False, crystal_system: str | None = None,
                                space_group_number: int | None = None, space_group_symbol: str | None = None,
                                wavelength_A: float | None = None, energy_keV: float | None = None,
                                min_two_theta: float | None = None, max_two_theta: float | None = None,
                                q_min: float | None = None, q_max: float | None = None,
                                hkl_list: Sequence | None = None, name: str = 'custom_lattice') -> 'Material':
        """A material from its cell alone (no atoms: no structure factors, sf_squared is NaN).

        a, b, c : Å (b, c default to a); alpha, beta, gamma : degrees. Or lattice_matrix (3, 3): ROWS are the
            direct lattice vectors (lattice_matrix_kind 'direct') or the reciprocal ones ('reciprocal', with the 2π
            if reciprocal_has_2pi).
        crystal_system : the point group of the reflection families and of the pole figures (default: from the space
            group, else from the metric). space_group_number / space_group_symbol: also removes the reflections the
            lattice centering forbids.
        The reflection arguments are those of from_cif.
        """
        mat = cls(name=name)
        if lattice_matrix is not None:
            M = np.asarray(lattice_matrix, dtype=float)
            if M.shape != (3, 3):
                raise ValueError(f"lattice_matrix must be (3, 3), got {M.shape}")
            if lattice_matrix_kind == 'direct':
                cell = lattice_parameters_from_rows(M)
            elif lattice_matrix_kind == 'reciprocal':
                rec = M / (2.0 * np.pi) if reciprocal_has_2pi else M
                try:
                    direct_rows = np.linalg.inv(rec).T
                except np.linalg.LinAlgError:
                    raise ValueError("Reciprocal lattice matrix is singular.")
                cell = lattice_parameters_from_rows(direct_rows)
            else:
                raise ValueError(f"Unknown lattice_matrix_kind: {lattice_matrix_kind!r}")
        elif a is not None:
            cell = (float(a), float(a if b is None else b), float(a if c is None else c), alpha, beta, gamma)
        else:
            raise ValueError("Provide 'lattice_matrix' or 'a' (and optionally b, c, angles).")
        mat.space_group_number = space_group_number
        if space_group_number is not None or space_group_symbol is not None:
            mat.set_space_group(number=space_group_number, symbol=space_group_symbol)
        mat.set_lattice(*cell)
        if crystal_system is not None and space_group_number is None:   # overrides the metric, not the space group
            mat.crystal_system = crystal_system.lower()
        q_lo, q_hi, lam = _resolve_inputs(wavelength_A=wavelength_A, energy_keV=energy_keV,
                                          min_two_theta=min_two_theta, max_two_theta=max_two_theta, q_min=q_min,
                                          q_max=q_max, hkl_list=hkl_list)
        mat.compute_reflections(q_min=q_lo, q_max=q_hi, wavelength_A=lam, hkl_list=hkl_list)
        if mat.space_group_symbol is not None:
            mat.filter_extinct()
        return mat

    @classmethod
    def from_neutron_sites(cls, sites, *, a: float, b: float | None = None, c: float | None = None,
                           alpha: float = 90.0, beta: float = 90.0, gamma: float = 90.0,
                           space_group_number: int | None = None, name: str = 'material') -> 'Material':
        """A material from neutron scattering sites (set_neutron_sites), for neutron_bragg_table; no X-ray
        reflections. E.g. 316L steel as four identical fcc sites with an averaged b_coh and u²::

            Material.from_neutron_sites([[0, 0, 0, 9.2, 0.0083], [0.5, 0.5, 0, 9.2, 0.0083],
                                         [0, 0.5, 0.5, 9.2, 0.0083], [0.5, 0, 0.5, 9.2, 0.0083]],
                                        a=3.596, space_group_number=225, name='316L')
        """
        mat = cls(name=name)
        if space_group_number is not None:
            mat.set_space_group(number=space_group_number)
        mat.set_lattice(a, a if b is None else b, a if c is None else c, alpha, beta, gamma)
        mat.set_neutron_sites(sites)
        return mat

    # ------------------------------------------------------------------ structure factors
    @property
    def volume(self) -> float:
        """Unit-cell volume in Å³."""
        self._require_lattice()
        return float(abs(np.linalg.det(self.direct_lattice)))

    def _require_lattice(self):
        if self.reciprocal_lattice is None:
            raise RuntimeError("Lattice not set. Call set_lattice() or load_cif() first.")

    def structure_factors(self, hkl, debye_waller: bool = True) -> np.ndarray:
        """Complex X-ray structure factors F(hkl) of the unit cell (electrons), with the Debye-Waller factor of the
        displacement parameters and the anomalous dispersion in self.anomalous. hkl: (N, 3)."""
        if self.basis_frac is None or self.elements is None or len(self.elements) == 0:
            raise RuntimeError("No atomic basis: build the material from a CIF (Material.from_cif) or with "
                               "Material.from_sites to compute structure factors.")
        self._require_lattice()
        hkl = np.atleast_2d(np.asarray(hkl, dtype=float))
        q = np.linalg.norm(self.reciprocal_lattice @ hkl.T, axis=0)
        return xray_structure_factor(hkl, q, self.basis_frac, self.elements, self.occupancies,
                                     self.uiso if debye_waller else None, self.anomalous)

    def neutron_sf_squared(self, hkl) -> np.ndarray:
        """Neutron |F_hkl|² (barns) of the neutron sites, for Miller indices hkl (N, 3) (scattering.neutron_sf_squared)."""
        if self.neutron_sites is None:
            raise RuntimeError("Neutron sites not set. Call set_neutron_sites() or use Material.from_neutron_sites().")
        self._require_lattice()
        return neutron_sf_squared(self.reciprocal_lattice, hkl, self.neutron_sites)

    def neutron_bragg_table(self, lam_min: float, lam_max: float, h_max: int = 10, threshold: float = 1e-3) -> dict:
        """Neutron Bragg reflections that can be active in the wavelength window [lam_min, lam_max] (Å): every
        (h, k, l) in [-h_max, h_max]³ (MATLAB genera_indices_2022: 10) with 2d >= lam_min and |F|² > threshold
        (barns). The input of the Bragg-edge matrix builders (which select lam_min <= λ₀ <= lam_max per orientation
        and beam direction).

        Returns {'g_vecs': (N, 3) reciprocal vectors A⁻ᵀ h without 2π (Å⁻¹), 'd': (N,) d-spacings (Å),
        'F2': (N,) |F|² (barns), 'V': cell volume (Å³)}.
        """
        if self.neutron_sites is None:
            raise RuntimeError("Neutron sites not set. Call set_neutron_sites() or use Material.from_neutron_sites().")
        self._require_lattice()
        B_no2pi = self.reciprocal_lattice / (2.0 * np.pi)
        r = np.arange(-h_max, h_max + 1, dtype=np.float64)
        hh, kk, ll = np.meshgrid(r, r, r, indexing='ij')
        hkl = np.column_stack([hh.ravel(), kk.ravel(), ll.ravel()])
        hkl = hkl[np.any(hkl != 0, axis=1)]
        G = B_no2pi @ hkl.T
        d = 1.0 / np.sqrt(np.einsum('ij,ij->j', G, G))
        mask_d = (2.0 * d) >= lam_min                 # can contribute at some wavelength in the window
        hkl, G, d = hkl[mask_d], G[:, mask_d], d[mask_d]
        F2 = self.neutron_sf_squared(hkl)
        mask_F = F2 > threshold
        return {'g_vecs': G[:, mask_F].T, 'd': d[mask_F], 'F2': F2[mask_F], 'V': self.volume}

    # ------------------------------------------------------------------ reflections
    def compute_reflections(self, *, q_min: float = 0.0, q_max: float, wavelength_A: float | None = None,
                            hkl_list: Sequence | None = None, intensity_cutoff_fraction: float = 0.0) -> None:
        """Enumerate the reflection families in q_min <= q <= q_max (Å⁻¹, q = 2π/d) or of hkl_list, with their
        multiplicity, d-spacing, 2θ (radians; 0 without wavelength_A) and |F|² (NaN without atoms). Families the
        wavelength cannot reach, systematic absences (|F|² ~ 0) and, with intensity_cutoff_fraction, families whose
        m |F|² is below that fraction of the strongest are dropped. Sorted by 2θ (by decreasing d without a
        wavelength). Updates the operator arrays (h_vecs, point_group_matrices)."""
        self._require_lattice()
        self.wavelength_A = None if wavelength_A is None else float(wavelength_A)
        B = self.reciprocal_lattice
        # 1. candidate hkl
        if hkl_list is not None:
            raw_hkls = [tuple(int(x) for x in h) for h in hkl_list]
        else:
            if not np.isfinite(q_max) or q_max <= 0:
                raise ValueError("q_max must be a positive finite number.")
            n = [int(np.ceil(q_max / L)) + 1 for L in np.linalg.norm(B, axis=0)]   # per-axis bounds from |a*|, ...
            hh, kk, ll = np.meshgrid(np.arange(-n[0], n[0] + 1), np.arange(-n[1], n[1] + 1),
                                     np.arange(-n[2], n[2] + 1), indexing='ij')
            all_hkl = np.stack([hh.ravel(), kk.ravel(), ll.ravel()], axis=1)
            all_hkl = all_hkl[np.any(all_hkl != 0, axis=1)]
            q_all = np.linalg.norm(B @ all_hkl.T, axis=0)
            raw_hkls = [tuple(int(x) for x in h) for h in all_hkl[(q_all >= q_min) & (q_all <= q_max)]]
        if not raw_hkls:
            raise ValueError("No reflections found in the specified q range.")
        # 2. families: the space-group operations if known, else the crystal system's point group
        ops = self.hkl_operations if self.hkl_operations is not None else \
            hkl_operations_for_system(self.crystal_system)
        families, mult_list, seen = [], [], set()
        for hkl_t in raw_hkls:
            if hkl_t in seen:
                continue
            equivs = equivalent_hkls(hkl_t, ops)
            seen.update(equivs)
            families.append(min(equivs))
            mult_list.append(len(equivs))
        hkl_arr = np.array(families, dtype=np.int32)
        mults = np.array(mult_list, dtype=np.int32)
        # 3. d-spacing and 2θ
        q_fam = np.linalg.norm(B @ hkl_arr.T, axis=0)
        d_fam = 2.0 * np.pi / q_fam
        if wavelength_A is not None:
            sin_theta = q_fam * float(wavelength_A) / (4.0 * np.pi)
            accessible = sin_theta <= 1.0
            two_theta = np.where(accessible, 2.0 * np.arcsin(np.clip(sin_theta, 0., 1.)), 0.0)
        else:
            accessible = np.ones(len(hkl_arr), dtype=bool)
            two_theta = np.zeros(len(hkl_arr))
        # 4. structure factors and selection
        mask = accessible
        if self.basis_frac is not None and len(self.basis_frac) > 0 and self.elements is not None \
                and len(self.elements) > 0:
            sf_sq = np.abs(xray_structure_factor(hkl_arr, q_fam, self.basis_frac, self.elements, self.occupancies,
                                                 self.uiso, self.anomalous)) ** 2
            raw_I = mults.astype(float) * sf_sq
            if intensity_cutoff_fraction > 0:
                mask = mask & (raw_I >= intensity_cutoff_fraction * (raw_I.max() if raw_I.size else 0.0))
            mask = mask & (sf_sq > 1e-8 * max(float(sf_sq.max()), 1e-300))   # systematic absences are no rings
        else:
            sf_sq = np.full(len(hkl_arr), np.nan)
        if not np.any(mask):
            raise ValueError("All reflections were filtered out. Check intensity_cutoff_fraction, q range, or crystal "
                             "system.")
        sel = np.flatnonzero(mask)
        sel = sel[_order_reflections(two_theta[sel] if wavelength_A is not None else -d_fam[sel], hkl_arr[sel])]
        self.reflections = np.empty(len(sel), dtype=REFLECTION_DTYPE)
        self.reflections['hkl'] = hkl_arr[sel]
        self.reflections['multiplicity'] = mults[sel]
        self.reflections['d_spacing'] = d_fam[sel]
        self.reflections['two_theta'] = two_theta[sel]
        self.reflections['sf_squared'] = sf_sq[sel]
        self._update_operator_arrays()

    def reflection_index(self, hkl) -> int | np.ndarray:
        """Position of the family of hkl (any member, e.g. as stored with a window or ring list) in self.reflections;
        one hkl -> int, an (n, 3) array -> int array. Raises KeyError if the family is not among the reflections.
        Store hkl rather than positions: the positions change with the q range and the intensity cut."""
        ops = self.hkl_operations if self.hkl_operations is not None else hkl_operations_for_system(self.crystal_system)
        pos = {tuple(int(v) for v in h): i for i, h in enumerate(self.reflections['hkl'])}
        h = np.asarray(hkl, dtype=int)
        one = h.ndim == 1
        out = []
        for row in np.atleast_2d(h):
            key = min(equivalent_hkls(tuple(int(v) for v in row), ops))
            if key not in pos:
                raise KeyError(f"reflection {tuple(int(v) for v in row)} is not among the reflections of {self.name!r}")
            out.append(pos[key])
        return out[0] if one else np.array(out)

    def filter_extinct(self, rhombohedral_axes: str = "hexagonal") -> None:
        """Drop the reflections the lattice centering forbids (integral extinctions; glide and screw extinctions
        are not handled). Needs space_group_symbol."""
        if self.space_group_symbol is None:
            raise RuntimeError("space_group_symbol is not set; call set_space_group() first.")
        keep = satisfies_centering_condition(self.reflections['hkl'], centering_of(self.space_group_symbol),
                                             rhombohedral_axes=rhombohedral_axes)
        self.reflections = self.reflections[keep]
        self._update_operator_arrays()

    def filter_by_two_theta(self, tth_min: float, tth_max: float) -> None:
        """Keep the reflections with tth_min <= 2θ <= tth_max (radians)."""
        tt = self.reflections['two_theta']
        self.reflections = self.reflections[(tt >= tth_min) & (tt <= tth_max)]
        self._update_operator_arrays()

    def hkls(self) -> np.ndarray:
        """Miller indices of the families, (N, 3)."""
        return self.reflections['hkl']

    def multiplicities(self) -> np.ndarray:
        return self.reflections['multiplicity']

    def two_theta(self) -> np.ndarray:
        """2θ of the families, radians."""
        return self.reflections['two_theta']

    def d_spacings(self) -> np.ndarray:
        return self.reflections['d_spacing']

    def __len__(self) -> int:
        return 0 if self.reflections is None else len(self.reflections)

    # ------------------------------------------------------------------ operator arrays
    def _update_operator_arrays(self) -> None:
        """hkl, h_vecs = B h, h_vecs_normed, and point_group_matrices (G, 9) float32: the Laue rotations of the
        space group if known, else the crystal system's proper point group."""
        h_vecs = (self.reciprocal_lattice @ self.reflections['hkl'].astype(float).T).T
        self.hkl = self.reflections['hkl'].copy()
        self.h_vecs = h_vecs
        self.h_vecs_normed = h_vecs / (np.linalg.norm(h_vecs, axis=1, keepdims=True) + 1e-12)
        if self.laue_rotations is not None:
            mats = [r.astype(np.float32).reshape(-1) for r in self.laue_rotations]
        else:
            system = normalize_crystal_system(self.crystal_system)
            if system not in point_groups.CRYSTAL_SYSTEMS:
                raise ValueError(f"No point group defined for crystal system '{system}'.")
            mats = [r.as_matrix().astype(np.float32).reshape(-1) for r in point_groups.CRYSTAL_SYSTEMS[system]]
        self.point_group_matrices = np.stack(mats, axis=0)
