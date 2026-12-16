"""Experiment configuration (cfg) shared by the operators: its keys, their checks, and the names of diffractom <= 0.3.

The frame: by default the beam runs along +x and the sample turns about +z (a positive rotation angle turns it
counterclockwise seen from +z); the translation index runs along the image's y (docs: Geometry and the scan). beam_direction and
rotation_axis describe another frame (a beamline's axes, or the sample's RD/TD/ND at rotation angle 0): the eta
directions and every orientation given to or returned by the operators are then in that frame. Internally the
operators keep the default frame (Scan.frame converts). The cfg can be written before any data are loaded:

    Nx, Ny                  reconstruction grid (voxels)
    translations            (My,) positions of the translation scan, equally spaced, any length unit
    rotation_axis_position  where the beam crosses the rotation axis, same unit (default: the middle of translations)
    voxel_size              voxel edge, same unit (default: one translation step)
    rotation_angles         (N_Omega,) rotation angle of every data bin (its center), radians, any spacing
    rotation_motion         "continuous" (the sample turns during the exposure of a bin) or "step" (it stands still)
    rotation_bin_width      continuous only: the rotation each bin covers, radians, scalar or (N_Omega,)
                            (default: the spacing of equally spaced rotation_angles)
    eta_angles              (N_eta,) azimuth of every azimuthal bin (its center), radians, equally spaced
    eta_0_direction         direction of azimuth 0 (perpendicular to the beam; sample frame at rotation angle 0).
                            eta is right-handed about the beam: eta = pi / 2 lies along beam_direction x eta_0_direction
    eta_sign                optional, +1 (default) or -1: -1 for data whose eta runs the other way (left-handed about
                            the beam: eta = pi / 2 lies along eta_0_direction x beam_direction), such as pyFAI's chi on
                            a detector whose stored image starts at the bottom left (geometry_from_pyfai gives it)
    wavelength or energy    X-ray wavelength (Angstrom) or energy (keV; wavelength = 12.398 / energy); default: the
                            material's
    beam_direction          optional, default [1, 0, 0]: the beam, in the frame of the cfg and the orientations
    rotation_axis           optional, default [0, 0, 1]: the rotation axis (perpendicular to the beam), same frame

Optional: N_Omega_subdivisions, N_eta_subdivisions (quadrature nodes per bin with quadrature="midpoint").

Angles are in radians since diffractom 0.4 (before: degrees); a cfg whose angles exceed 4 pi in magnitude raises a
ValueError (they look like degrees). The keys of diffractom <= 0.3 (OLD_KEYS: angle_range, eta_angle_range in degrees)
still work, with a DeprecationWarning, and give the same results to the last bit. resolve_cfg() turns either form into
a Scan, which is what the operators use.
"""
from __future__ import annotations

import os
import sys
import warnings
from dataclasses import dataclass

import numpy as np

from ..utils.angles import check_radians

HC_KEV_A = 12.398           # wavelength (Angstrom) = HC_KEV_A / energy (keV), as in all earlier versions

# Every cfg key an operator reads. A keyword argument of an operator that is neither a named parameter nor a cfg key
# is a typo: it raises instead of being kept unused. So does an unknown key in a cfg with the new keys.
CFG_KEYS = frozenset({
    "Nx", "Ny", "translations", "rotation_axis_position", "voxel_size",
    "rotation_angles", "rotation_motion", "rotation_bin_width",
    "eta_angles", "eta_0_direction", "eta_sign", "wavelength", "energy",
    "N_Omega_subdivisions", "N_eta_subdivisions", "beam_direction", "rotation_axis",
})
# keys of the 0.4 development versions that are gone, with what to do instead
REMOVED_KEYS = {
    "eta_90_direction": "eta is right-handed about beam_direction: eta = 90 deg lies along beam_direction x "
                        "eta_0_direction. Drop eta_90_direction; if it pointed the other way, set eta_sign=-1 "
                        "instead",
}
# the keys of diffractom <= 0.3 and what replaced them
OLD_KEYS = {
    "My": "translations",
    "cor_offset": "rotation_axis_position",
    "N_Omega": "rotation_angles",
    "angle_range": "rotation_angles and rotation_motion='continuous'",
    "N_eta": "eta_angles",
    "eta_angle_range": "eta_angles",
    "detector_direction_origin": "eta_0_direction",
    "detector_direction_positive_90": "nothing (eta is right-handed about the beam; upgrade_cfg negates eta_angles "
                                      "if it pointed the other way)",
    "k_direction_0": "nothing (the rotation axis is +z)",
    "p_direction_0": "nothing (the beam runs along +x)",
    "j_direction_0": "nothing (never used)",
}
ALL_KEYS = CFG_KEYS | frozenset(OLD_KEYS)
# keys of the new form only (a cfg with old keys must not mix them in)
_NEW_ONLY = frozenset({"translations", "rotation_axis_position", "rotation_angles", "rotation_motion",
                       "rotation_bin_width", "eta_angles", "eta_0_direction", "eta_sign", "wavelength",
                       "beam_direction", "rotation_axis"})
MOTIONS = ("continuous", "step")
BEAM_DIRECTION = (1.0, 0.0, 0.0)
ROTATION_AXIS = (0.0, 0.0, 1.0)
SCAN_LIMIT = 4 * np.pi      # |angle| above this in a cfg: given in degrees (a ValueError)
UNIFORM_RTOL = 1e-9         # bins equally wide and contiguous to this precision: computed as in diffractom <= 0.3
SPACING_RTOL = 0.01         # translations, and rotation angles without widths: equal steps to this precision


def merge_cfg(cfg, kwargs, owner):
    """cfg with the keyword overrides (e.g. Nx=64 overrides cfg['Nx']); unknown keywords raise TypeError."""
    _check_removed(kwargs)
    unknown = sorted(set(kwargs) - ALL_KEYS)
    if unknown:
        raise TypeError(f"{owner}: unknown argument(s) {', '.join(map(repr, unknown))} (neither a parameter nor a "
                        f"cfg key: {', '.join(sorted(CFG_KEYS))})")
    return {**cfg, **kwargs}


def _check_removed(keys):
    gone = [k for k in keys if k in REMOVED_KEYS]
    if gone:
        raise ValueError("; ".join(f"cfg key {k} was removed: {REMOVED_KEYS[k]}" for k in gone))


def eta_90_of(beam, eta_0_direction):
    """The direction of eta = pi / 2: beam x eta_0_direction (eta is right-handed about the beam)."""
    return np.cross(np.asarray(beam, np.float64), np.asarray(eta_0_direction, np.float64))


def cfg_overrides(kwargs):
    """The cfg keys among an operator's keyword arguments."""
    return {k: v for k, v in kwargs.items() if k in ALL_KEYS}


@dataclass(frozen=True, eq=False)
class Scan:
    """A cfg resolved into what the operators use (angles in radians, lengths in translation steps).

    angles: (N_Omega,) projection angle of every rotation bin (its center); rotation_widths: (N_Omega,) the rotation
    each bin covers (0 in a step scan); angle_range: the outer edges [a0, a1] if the bins are equally wide and
    contiguous (the bins are then computed with the expressions of diffractom <= 0.3), else None. eta_angles and
    eta_angle_range likewise (azimuthal bins are always equally wide). voxel_size: in translation steps (None: the
    image is Nx detector bins wide, as before). cor_offset: the rotation axis projects to detector bin
    (My - 1) / 2 - cor_offset.
    """
    Nx: int
    Ny: int
    My: int
    voxel_size: float | None
    cor_offset: float
    rotation_motion: str
    angles: np.ndarray
    rotation_widths: np.ndarray
    angle_range: np.ndarray | None
    eta_angles: np.ndarray
    eta_angle_range: np.ndarray
    eta_0_direction: np.ndarray
    eta_90_direction: np.ndarray
    wavelength: float
    old_keys: tuple = ()
    # the wavelength as diffractom <= 0.3 computed it for the Bragg angles (12.398 / energy without float(): a float32
    # energy gave a float32 wavelength there)
    wavelength_two_theta: float | None = None
    # the cfg's frame: columns = its beam direction, rotation_axis x beam, rotation axis (the default frame's x, y, z
    # in the cfg's frame); None: the default frame. Directions: d_cfg = frame @ d; orientations: U_cfg = frame @ U.
    frame: np.ndarray | None = None

    @property
    def N_Omega(self):
        return len(self.angles)

    @property
    def N_eta(self):
        return len(self.eta_angles)

    @property
    def image_width(self):
        """Width of the image in detector bins."""
        return float(self.Nx) if self.voxel_size is None else float(self.voxel_size) * max(self.Nx, self.Ny)


def _package_stacklevel():
    """stacklevel for a warning issued by the caller of this function: the first frame outside diffractom."""
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep
    f, level = sys._getframe(2), 2
    while f is not None and os.path.abspath(f.f_code.co_filename).startswith(pkg):
        f, level = f.f_back, level + 1
    return level


def wavelength_of(cfg):
    """The wavelength (Angstrom) of a cfg: cfg['wavelength'], or 12.398 / cfg['energy'] (keV)."""
    has_w, has_e = cfg.get("wavelength") is not None, cfg.get("energy") is not None
    if has_w == has_e:
        raise ValueError("cfg needs exactly one of 'wavelength' (Angstrom) and 'energy' (keV), or a material made "
                         "with a wavelength (Material.from_cif(..., wavelength_A=...)), whose wavelength is then used")
    return float(cfg["wavelength"]) if has_w else HC_KEV_A / float(cfg["energy"])


def _unit(v, name):
    d = np.asarray(v, dtype=np.float64).reshape(-1)
    if d.shape != (3,) or not np.all(np.isfinite(d)):
        raise ValueError(f"{name} must be a 3-vector")
    if abs(np.linalg.norm(d) - 1.0) > 1e-6:
        raise ValueError(f"{name} must be a unit vector, not {list(d)}")
    return d


def _direction(v, name, beam=BEAM_DIRECTION):
    d = _unit(v, name)
    if abs(d @ np.asarray(beam, np.float64)) > 1e-6:
        raise ValueError(f"{name} must be perpendicular to the beam ({list(np.asarray(beam, float))}): {list(d)}")
    return d


def frame_of(cfg):
    """The frame of a cfg (Scan.frame): None for the default frame (no beam_direction and rotation_axis, or the
    default ones), else the rotation whose columns are the beam, rotation_axis x beam and the rotation axis, in the
    cfg's frame."""
    if cfg.get("beam_direction") is None and cfg.get("rotation_axis") is None:
        return None
    beam = _unit(cfg.get("beam_direction", BEAM_DIRECTION), "beam_direction")
    axis = _unit(cfg.get("rotation_axis", ROTATION_AXIS), "rotation_axis")
    if abs(beam @ axis) > 1e-6:
        raise ValueError(f"rotation_axis {list(axis)} must be perpendicular to beam_direction {list(beam)}")
    F = np.column_stack([beam, np.cross(axis, beam), axis])
    return None if np.array_equal(F, np.eye(3)) else F


def _uniform_range(c, w):
    """[a0, a1] if the bins with centers c and widths w are equally wide and contiguous (else None)."""
    n = len(c)
    if n == 1:
        return np.array([c[0] - w[0] / 2, c[0] + w[0] / 2])
    d = (c[-1] - c[0]) / (n - 1)
    if d == 0 or np.any(np.abs(np.diff(c) - d) > UNIFORM_RTOL * abs(d)):
        return None
    if np.any(np.abs(w - abs(d)) > UNIFORM_RTOL * abs(d)):
        return None
    return np.array([c[0] - d / 2, c[-1] + d / 2])


def _equal_steps(t, name, rtol=SPACING_RTOL):
    """The mean step (signed) of the equally spaced values t."""
    d = (t[-1] - t[0]) / (len(t) - 1)
    if d == 0 or np.any(np.abs(np.diff(t) - d) > rtol * abs(d)):
        raise ValueError(f"{name} must be equally spaced (steps {np.diff(t).min():g} .. {np.diff(t).max():g})")
    return float(d)


def with_material_wavelength(cfg, material):
    """cfg with the material's wavelength when it gives none (neither 'wavelength' nor 'energy'); a warning when both
    give one and they differ (by more than 1e-4 relative: the two conversions from keV differ by 3e-5)."""
    lam_m = getattr(material, "wavelength_A", None)
    if cfg.get("wavelength") is None and cfg.get("energy") is None:
        return cfg if lam_m is None else {**cfg, "wavelength": lam_m}
    if lam_m is not None:
        lam_c = wavelength_of(cfg)
        if abs(lam_c - lam_m) > 1e-4 * lam_m:
            warnings.warn(f"the cfg wavelength ({lam_c:.6g} A) differs from the material's ({lam_m:.6g} A); the "
                          f"operator uses the cfg's (give the wavelength in one place only)", stacklevel=3)
    return cfg


def _resolve_old(cfg):
    """The Scan of a cfg with the keys of diffractom <= 0.3, computed exactly as those versions did."""
    for key, axis in (("k_direction_0", ROTATION_AXIS), ("p_direction_0", BEAM_DIRECTION)):
        if key in cfg:
            v = np.asarray(cfg[key], np.float64)
            if v.shape != (3,) or not np.allclose(v / np.linalg.norm(v), axis, atol=1e-9):
                raise ValueError(f"{key} = {list(v)} is not supported: diffractom's frame has the rotation axis "
                                 f"along +z and the beam along +x (negate the rotation angles for the other sense "
                                 f"of rotation)")
    missing = [k for k in ("Nx", "Ny", "My", "N_Omega", "N_eta", "angle_range", "cor_offset",
                           "detector_direction_origin", "detector_direction_positive_90") if k not in cfg]
    if missing:
        raise KeyError(f"cfg (keys of diffractom <= 0.3) misses {', '.join(missing)}")
    n_om, n_eta = int(cfg["N_Omega"]), int(cfg["N_eta"])
    angle_range = np.array(cfg["angle_range"]) / 180 * np.pi
    delta = (angle_range[1] - angle_range[0]) / n_om
    angles = np.linspace(angle_range[0], angle_range[1], n_om, endpoint=False) + delta / 2
    eta_angle_range = np.array(cfg.get("eta_angle_range", [0, 360])) / 180 * np.pi
    eta_delta = (eta_angle_range[1] - eta_angle_range[0]) / n_eta
    eta_angles = np.linspace(eta_angle_range[0], eta_angle_range[1], n_eta, endpoint=False) + eta_delta / 2
    vs = cfg.get("voxel_size")
    return Scan(Nx=int(cfg["Nx"]), Ny=int(cfg["Ny"]), My=int(cfg["My"]),
                voxel_size=None if vs is None else float(vs), cor_offset=float(cfg["cor_offset"]),
                rotation_motion="continuous", angles=angles, rotation_widths=np.full(n_om, abs(delta)),
                angle_range=angle_range, eta_angles=eta_angles, eta_angle_range=eta_angle_range,
                eta_0_direction=_direction(cfg["detector_direction_origin"], "detector_direction_origin"),
                eta_90_direction=_direction(cfg["detector_direction_positive_90"], "detector_direction_positive_90"),
                wavelength=wavelength_of(cfg), old_keys=tuple(sorted(k for k in cfg if k in OLD_KEYS)),
                wavelength_two_theta=(HC_KEV_A / cfg["energy"] if cfg.get("energy") is not None else None))


def _resolve_new(cfg):
    missing = [k for k in ("Nx", "Ny", "translations", "rotation_angles", "rotation_motion", "eta_angles",
                           "eta_0_direction") if k not in cfg]
    if missing:
        raise KeyError(f"cfg misses {', '.join(missing)} (the keys: docs, Geometry and the scan; or the docstring of "
                       f"diffractom.operators._cfg)")
    # translations
    t = np.asarray(cfg["translations"], np.float64).reshape(-1)
    if len(t) == 0 or not np.all(np.isfinite(t)):
        raise ValueError("translations must hold at least one finite position")
    My = len(t)
    step = 1.0 if My == 1 else _equal_steps(t, "translations")
    vs = cfg.get("voxel_size")
    voxel_size = None if vs is None else float(vs) / abs(step)
    pos = cfg.get("rotation_axis_position")
    cor_offset = 0.0 if pos is None else (My - 1) / 2 - (float(pos) - t[0]) / step
    # rotation
    motion = cfg["rotation_motion"]
    if motion not in MOTIONS:
        raise ValueError(f"rotation_motion must be 'continuous' or 'step', not {motion!r}")
    c = np.asarray(cfg["rotation_angles"], np.float64).reshape(-1)
    if len(c) == 0 or not np.all(np.isfinite(c)):
        raise ValueError("rotation_angles must hold at least one finite angle (radians)")
    check_radians(c, "rotation_angles", SCAN_LIMIT)
    width = cfg.get("rotation_bin_width")
    if motion == "step":
        if width is not None and np.any(np.asarray(width) != 0):
            raise ValueError("rotation_bin_width is for rotation_motion='continuous' (in a step scan the sample does "
                             "not turn during an exposure)")
        w = np.zeros(len(c))
    elif width is None:
        if len(c) == 1:
            raise ValueError("one rotation bin: give its rotation_bin_width (radians)")
        w = np.full(len(c), abs(_equal_steps(c, "rotation_angles (without rotation_bin_width)")))
    else:
        w = np.broadcast_to(np.abs(np.asarray(check_radians(width, "rotation_bin_width", SCAN_LIMIT), np.float64)),
                            c.shape).astype(np.float64)
    rng = _uniform_range(c, w) if motion == "continuous" else None
    if rng is not None:                     # equally wide contiguous bins: the expressions of diffractom <= 0.3
        angle_range = rng
        delta = (angle_range[1] - angle_range[0]) / len(c)
        angles = np.linspace(angle_range[0], angle_range[1], len(c), endpoint=False) + delta / 2
        widths = np.full(len(c), abs(delta))
    else:
        angle_range, angles, widths = None, c, w
    # azimuth
    e = np.asarray(cfg["eta_angles"], np.float64).reshape(-1)
    if len(e) < 2:
        raise ValueError("eta_angles: at least two azimuthal bins (their centers, radians)")
    check_radians(e, "eta_angles", SCAN_LIMIT)
    d_eta = (e[-1] - e[0]) / (len(e) - 1)
    if d_eta == 0 or np.any(np.abs(np.diff(e) - d_eta) > 1e-6 * abs(d_eta)):
        raise ValueError("eta_angles must be equally spaced (the centers of equally wide azimuthal bins)")
    eta_angle_range = np.array([e[0] - d_eta / 2, e[-1] + d_eta / 2])
    eta_delta = (eta_angle_range[1] - eta_angle_range[0]) / len(e)
    eta_angles = np.linspace(eta_angle_range[0], eta_angle_range[1], len(e), endpoint=False) + eta_delta / 2
    frame = frame_of(cfg)
    beam = BEAM_DIRECTION if frame is None else frame[:, 0]
    d0 = _direction(cfg["eta_0_direction"], "eta_0_direction", beam)
    d90 = eta_90_of(beam, d0)               # eta is right-handed about the beam
    if _eta_sign(cfg) < 0:                  # unless eta_sign = -1
        d90 = -d90
    if frame is not None:                   # into the default frame of the operators
        d0, d90 = frame.T @ d0, frame.T @ d90
    return Scan(Nx=int(cfg["Nx"]), Ny=int(cfg["Ny"]), My=My, voxel_size=voxel_size, cor_offset=float(cor_offset),
                rotation_motion=motion, angles=angles, rotation_widths=widths, angle_range=angle_range,
                eta_angles=eta_angles, eta_angle_range=eta_angle_range, eta_0_direction=d0, eta_90_direction=d90,
                wavelength=wavelength_of(cfg), frame=frame)


def _eta_sign(cfg):
    s = cfg.get("eta_sign", 1)
    if isinstance(s, (bool, np.bool_)) or not isinstance(s, (int, float, np.integer, np.floating)) or s not in (1, -1):
        raise ValueError(f"eta_sign must be +1 (eta right-handed about the beam) or -1 (left-handed), not {s!r}")
    return int(s)


def resolve_cfg(cfg, warn=True) -> Scan:
    """The Scan of a cfg (new keys; or the keys of diffractom <= 0.3, with a DeprecationWarning). Unknown keys raise
    in a cfg with the new keys; a cfg with the old keys ignores them, as those versions did."""
    _check_removed(cfg)
    unknown = sorted(set(cfg) - ALL_KEYS)
    old = sorted(k for k in cfg if k in OLD_KEYS)
    if not old:
        if unknown:
            raise ValueError(f"unknown cfg key(s) {', '.join(map(repr, unknown))}; the keys are "
                             f"{', '.join(sorted(CFG_KEYS))}")
        return _resolve_new(cfg)
    new = sorted(set(cfg) & _NEW_ONLY)
    if new:
        raise ValueError(f"cfg mixes keys of diffractom <= 0.3 ({', '.join(old)}) with new ones ({', '.join(new)}); "
                         f"use the new ones only")
    if warn:
        names = "; ".join(f"{k} -> {OLD_KEYS[k]}" for k in old)
        extra = f"; ignored: {', '.join(unknown)}" if unknown else ""
        warnings.warn(f"cfg keys of diffractom <= 0.3 are deprecated and will be removed in a future version: {names}{extra} (docs: Geometry and the scan; "
                      f"diffractom.upgrade_cfg(cfg) converts a cfg). Results are unchanged.", DeprecationWarning,
                      stacklevel=_package_stacklevel())
    return _resolve_old(cfg)


def uses_old_keys(cfg):
    return any(k in OLD_KEYS for k in cfg)


def single_pixel_cfg(cfg):
    """cfg for one voxel on one translation (the bulk operator), in the form of cfg (new or old keys): the rotation
    axis on the voxel, the voxel size in translation steps kept."""
    if uses_old_keys(cfg):
        return {**cfg, "Nx": 1, "Ny": 1, "My": 1, "cor_offset": 0}
    scan = resolve_cfg(cfg, warn=False)
    out = {k: v for k, v in cfg.items() if k not in ("rotation_axis_position", "voxel_size")}
    out.update(Nx=1, Ny=1, translations=[0.0])
    if scan.voxel_size is not None:         # one translation: lengths in translation steps
        out["voxel_size"] = scan.voxel_size
    return out


def upgrade_cfg(cfg):
    """The new-key form of a cfg with the keys of diffractom <= 0.3 (e.g. one stored in an old reconstruction file).
    Lengths come out in translation steps (translations = 0, 1, ..., My - 1), angles in radians."""
    if not uses_old_keys(cfg):
        return dict(cfg)
    scan = resolve_cfg(cfg, warn=False)            # checks the old keys
    out = {k: v for k, v in cfg.items() if k in CFG_KEYS}
    out["translations"] = np.arange(scan.My, dtype=np.float64)
    if scan.cor_offset != 0:
        out["rotation_axis_position"] = (scan.My - 1) / 2 - scan.cor_offset
    a0, a1 = (float(v) for v in np.deg2rad(cfg["angle_range"]))          # old keys: degrees
    n = scan.N_Omega
    out["rotation_angles"] = a0 + (np.arange(n) + 0.5) * (a1 - a0) / n
    out["rotation_motion"] = "continuous"
    e0, e1 = (float(v) for v in np.deg2rad(cfg.get("eta_angle_range", [0, 360])))
    eta = e0 + (np.arange(scan.N_eta) + 0.5) * (e1 - e0) / scan.N_eta
    # eta is right-handed about the beam now: an old pair that ran the other way gives the same directions
    # cos(eta) d0 + sin(eta) d90 with eta negated
    left = float(scan.eta_90_direction @ eta_90_of(BEAM_DIRECTION, scan.eta_0_direction)) < 0
    out["eta_angles"] = -eta if left else eta
    out["eta_0_direction"] = [float(v) for v in scan.eta_0_direction]
    return out
