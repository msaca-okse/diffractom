"""Structure factors: X-ray (form factors, Debye-Waller, anomalous dispersion) and neutron (scattering lengths)."""
from __future__ import annotations

import numpy as np

from .form_factors import element_symbol, form_factor_array


def xray_structure_factor(hkl_arr: np.ndarray, q_vals: np.ndarray, basis_frac: np.ndarray, elements: list,
                          occupancies: np.ndarray, uiso: np.ndarray | None = None,
                          anomalous: dict | None = None) -> np.ndarray:
    """Complex X-ray structure factor F(hkl) of the unit cell, in electrons.

        F(h) = sum_j occ_j (f0_j(s) + f'_j + i f''_j) exp(-8 pi^2 U_j s^2) exp(2 pi i h . x_j),   s = sin(theta)/lambda

    hkl_arr (N, 3); q_vals (N,) = |G| in Å⁻¹ (with 2π); basis_frac (M, 3) all sites of the cell; elements (M,);
    occupancies (M,); uiso (M,) isotropic displacement U in Å² (NaN or None: no Debye-Waller factor);
    anomalous {element: (f', f'')} (default none).
    """
    hkl_arr = np.asarray(hkl_arr, dtype=float)
    q_vals = np.asarray(q_vals, dtype=float)
    occupancies = np.asarray(occupancies, dtype=float)
    s2 = (q_vals / (4.0 * np.pi)) ** 2
    u = np.zeros(len(elements)) if uiso is None else np.nan_to_num(np.asarray(uiso, dtype=float), nan=0.0)
    F = np.zeros(len(hkl_arr), dtype=complex)
    if len(hkl_arr) == 0 or len(elements) == 0:
        return F
    anomalous = {} if anomalous is None else {element_symbol(k): v for k, v in anomalous.items()}
    f_cache: dict = {}
    for j, elem in enumerate(elements):
        key = element_symbol(elem)
        if key not in f_cache:
            fp, fpp = anomalous.get(key, (0.0, 0.0))
            f_cache[key] = form_factor_array(key, q_vals) + fp + 1j * fpp
        phase = np.exp(2j * np.pi * (hkl_arr @ basis_frac[j]))
        F += occupancies[j] * f_cache[key] * np.exp(-8.0 * np.pi ** 2 * u[j] * s2) * phase
    return F


def neutron_sf_squared(B: np.ndarray, hkl_arr, sites: np.ndarray) -> np.ndarray:
    """Neutron |F_hkl|² in barns: F = Σ_j b_j exp(-|G|² u²_j / 2) exp(2πi h·x_j), G = B h (Å⁻¹, with 2π).

    B: reciprocal lattice matrix (columns, with 2π); hkl_arr (N, 3); sites (M, 5) rows [x, y, z, b_coh (fm), u² (Å²)].
    0.01 converts fm² to barns.
    """
    hkl = np.asarray(hkl_arr, dtype=np.float64)
    G = B @ hkl.T                                         # (3, N)
    q2 = np.einsum('ij,ij->j', G, G)                      # |G|²
    xyz, b_coh, u2 = sites[:, :3], sites[:, 3], sites[:, 4]
    phases = 2.0 * np.pi * (hkl @ xyz.T)                  # (N, M)
    w = b_coh * np.exp(-np.outer(q2, u2) / 2.0)           # with the Debye-Waller factor
    F_re = (w * np.cos(phases)).sum(axis=1)
    F_im = (w * np.sin(phases)).sum(axis=1)
    return (F_re**2 + F_im**2) * 0.01
