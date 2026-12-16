"""Helpers that fill the cfg from what an experiment records: the pyFAI geometry and the frames' rotation angles.

diffractom's default frame: the beam runs along +x, the sample turns about +z (a positive rotation angle turns it
counterclockwise seen from +z), and the translation index runs along the image's y (docs: Geometry and the scan). The cfg keys
beam_direction and rotation_axis choose another frame.
"""
from __future__ import annotations

import warnings

import numpy as np

from .angles import check_radians

LABELS = ("start", "center", "end")
_AXES = {"up": (0.0, 1.0, 0.0), "down": (0.0, -1.0, 0.0)}


# the directions on the detector seen from the sample (looking downstream), in the laboratory: x along the beam,
# z up, y = z x x (to the left seen from the sample)
_READOUT = {"up": (0.0, 0.0, 1.0), "down": (0.0, 0.0, -1.0), "left": (0.0, 1.0, 0.0), "right": (0.0, -1.0, 0.0)}


# where pixel (0, 0) is, seen from the sample (0.5.0's origin) -> (rows, columns)
_ORIGINS = {"top left": ("down", "right"), "top right": ("down", "left"),
            "bottom left": ("up", "right"), "bottom right": ("up", "left")}


def _chi_radians(chi):
    """chi of the 0.5.0 call: an Integrate2dResult (its azimuthal in its unit) or radians."""
    if hasattr(chi, "azimuthal"):
        unit = str(getattr(chi, "azimuthal_unit", "chi_deg"))
        values = np.asarray(chi.azimuthal, np.float64)
        if "deg" in unit:
            return np.deg2rad(values)
        if "rad" not in unit:
            raise ValueError(f"chi: unknown azimuthal unit {unit!r} (chi_deg or chi_rad)")
        return values
    return np.asarray(check_radians(chi, "chi", 2 * np.pi + 1e-9), np.float64)


_CHI_FOLLOWS = []


def _pyfai_chi_follows_orientation():
    """True when the installed pyFAI's chi follows the detector's orientation flag (2026.9; up to 2026.1 chi was the
    angle in the stored image whatever the orientation). Measured on a small detector, not read from the version."""
    if not _CHI_FOLLOWS:
        from pyFAI.detectors import Detector
        try:
            from pyFAI.integrator.azimuthal import AzimuthalIntegrator
        except ImportError:
            from pyFAI.azimuthalIntegrator import AzimuthalIntegrator
        det = Detector(pixel1=1e-4, pixel2=1e-4, max_shape=(20, 20), orientation=1)
        p1, p2, _ = det.calc_cartesian_positions(d1=np.array([10.0]), d2=np.array([10.0]))
        ai = AzimuthalIntegrator(dist=0.1, poni1=float(p1[0]), poni2=float(p2[0]), detector=det, wavelength=1e-10)
        chi = float(ai.chi(np.array([10.0]), np.array([15.0]))[0])           # along the columns: 0, or pi
        _CHI_FOLLOWS.append(abs(np.cos(chi) + 1.0) < 0.1)
    return _CHI_FOLLOWS[0]


def _chi_axis_signs(ai):
    """(s_row, s_col): the installed pyFAI's chi = atan2(s_row * rows, s_col * columns) in the stored image of ai."""
    orientation = int(getattr(getattr(ai, "detector", None), "orientation", 3) or 3)
    if orientation == 3 or not _pyfai_chi_follows_orientation():
        return 1, 1
    return (-1 if orientation in (1, 2) else 1), (-1 if orientation in (1, 4) else 1)


def geometry_from_pyfai(ai, rotation_axis, chi=None, origin=None, frame=None, *, rows=None, columns=None):
    """eta_0_direction, eta_sign and wavelength for data integrated with pyFAI: pyFAI's chi goes into eta_angles as is.

        res = ai.integrate2d(...)
        cfg.update(geometry_from_pyfai(ai, "up", rows="down", columns="right"))
        cfg["eta_angles"] = np.deg2rad(res.azimuthal)

    ai : a pyFAI AzimuthalIntegrator (or anything with a .wavelength in meters), or the path of a .poni file.
    rotation_axis : the direction about which a positive rotation angle turns the sample counterclockwise (right-hand
        rule): "up" or "down" for a vertical axis, or a 3-vector (h, v, b) with h horizontal to the right seen from the
        sample, v vertical up, b along the beam. No default: state it.
    rows, columns : how the detector reads out its image, seen from the sample (looking downstream): the direction
        in which the row index (the first index of a frame) and the column index grow on the detector, each "up",
        "down", "left" or "right" (perpendicular to each other). No defaults: state them. DanMAX's Pilatus:
        rows="down", columns="right" (pixel (0, 0) top left); pyFAI's native orientation (3) and ESRF ID11:
        rows="up", columns="right" (bottom left). They describe the stored image, whatever the poni's orientation.
    frame : None (diffractom's default frame) or a cfg (or dict) with beam_direction and rotation_axis: the eta
        directions are returned in that frame.

    pyFAI's chi is the angle in the stored image from its column axis (chi = 0) towards its row axis (chi = 90 deg).
    So chi = 0 points along the columns, and chi turns right-handed about the beam (eta_sign = +1) when columns x
    rows points along the beam, left-handed (eta_sign = -1) otherwise. Detector orientations other than 3 (pyFAI's
    default): up to pyFAI 2026.1 the same; pyFAI 2026.9 counts the rows backwards for orientations 1 and 2 and the
    columns for 1 and 4. The installed pyFAI's rule is measured and used, so integrate the data with the same pyFAI
    and the same poni (ai) as are used here.

    Returns {"eta_0_direction": [...], "eta_sign": +1 or -1, "wavelength": Angstrom}, to merge into cfg.

    Deprecated: the call of 0.5.0, geometry_from_pyfai(ai, rotation_axis, chi, origin), with origin = where pixel
    (0, 0) is seen from the sample ("top left" = rows="down", columns="right"; "top right" = "down", "left";
    "bottom left" = "up", "right"; "bottom right" = "up", "left"). It returns what 0.5.0 returned: eta_angles (chi or
    -chi, radians) instead of eta_sign. The geometry is the same.
    """
    old = chi is not None or origin is not None
    if old:
        if rows is not None or columns is not None:
            raise TypeError("give rows and columns, or the deprecated chi and origin, not both")
        if chi is None or origin is None:
            raise TypeError("the deprecated call needs both chi and origin; use rows= and columns= instead")
        if origin not in _ORIGINS:
            raise ValueError(f"origin must be one of {tuple(_ORIGINS)} (where pixel (0, 0) is, seen from the "
                             f"sample), not {origin!r}")
        rows, columns = _ORIGINS[origin]
        warnings.warn(f"geometry_from_pyfai(ai, rotation_axis, chi, origin) is deprecated: use rows={rows!r}, "
                      f"columns={columns!r} and put pyFAI's chi into cfg['eta_angles'] as is", DeprecationWarning,
                      stacklevel=2)
        chi = _chi_radians(chi)
    if rows is None or columns is None or not isinstance(rows, str) or not isinstance(columns, str):
        raise TypeError("geometry_from_pyfai(ai, rotation_axis, rows=..., columns=...): state how the detector "
                        "reads out its image, seen from the sample (rows='down', columns='right' for pixel (0, 0) at "
                        "the top left), and put pyFAI's chi into cfg['eta_angles'] as is")
    for name, d in (("rows", rows), ("columns", columns)):
        if d not in _READOUT:
            raise ValueError(f"{name} must be 'up', 'down', 'left' or 'right' (seen from the sample), not {d!r}")
    row_axis, col_axis = np.array(_READOUT[rows]), np.array(_READOUT[columns])
    if row_axis @ col_axis != 0:
        raise ValueError(f"rows={rows!r} and columns={columns!r} must be perpendicular")
    if isinstance(ai, (str, bytes)) or hasattr(ai, "__fspath__"):
        import pyFAI
        ai = pyFAI.load(str(ai))
    s_row, s_col = _chi_axis_signs(ai)
    row_axis, col_axis = s_row * row_axis, s_col * col_axis      # the directions of chi = 90 deg and chi = 0
    if isinstance(rotation_axis, str):
        if rotation_axis not in _AXES:
            raise ValueError(f"rotation_axis must be 'up', 'down' or a 3-vector, not {rotation_axis!r}")
        rotation_axis = _AXES[rotation_axis]
    h, v, b = np.asarray(rotation_axis, np.float64).reshape(3)
    # the laboratory: x along the beam, z up, y = z x x (to the left seen from the sample)
    z = np.array([b, -h, v]) / np.linalg.norm([h, v, b])
    beam = np.array([1.0, 0.0, 0.0])
    if abs(z @ beam) > 1e-6:
        raise ValueError("rotation_axis must be perpendicular to the beam")
    to_model = np.stack([beam, np.cross(z, beam), z])    # rows: diffractom's x, y, z (a proper rotation)
    sign = int(np.sign(np.cross(col_axis, row_axis) @ beam))                       # +1: chi right-handed
    clean = lambda u: [float(a) + 0.0 for a in np.round(u, 12)]
    from ..operators._cfg import frame_of
    F = None if frame is None else frame_of(frame)
    to_cfg = (lambda u: u) if F is None else (lambda u: F @ u)
    out = {"eta_0_direction": clean(to_cfg(to_model @ col_axis)), "wavelength": float(ai.wavelength) * 1e10}
    return {**out, "eta_angles": float(sign) * chi} if old else {**out, "eta_sign": sign}


def rotation_angles_from_frames(omega, label: str, frames_per_bin: int = 1, n_frames: int | None = None,
                                rtol: float = 0.05):
    """cfg["rotation_angles"] (radians, the bin centers) of a continuous scan whose frames recorded their angles.

    omega : (n,) recorded rotation angle of every frame (radians: np.deg2rad of a motor in degrees), equally spaced,
        increasing or decreasing; a wrap at +-2 pi (encoder readback) is unwrapped.
    label : "start", "center" or "end": which point of the frame's rotation the recorded angle is ("start" is where
        the exposure begins, in the direction of rotation). No default: state it. An angle recorded at the start but
        used as the center turns every reconstructed orientation by half a frame.
    frames_per_bin : frames summed into one data bin (consecutive, starting at frame 0).
    n_frames : frames used (default: the largest multiple of frames_per_bin <= len(omega)); e.g. 3000 of a
        3001-point continuous scan whose last point repeats the first interval.
    rtol : allowed relative deviation of the steps from their median.

    The frames are taken as contiguous and equally wide (the readback jitter is averaged out); use with
    rotation_motion="continuous". Examples: DanMAX continuous scans (Al1050, 2025) record tom_ry = the encoder
    minimum over the exposure, i.e. label="start" for an increasing rotation.
    """
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS} (where in its rotation interval a frame's angle was "
                         f"recorded), not {label!r}")
    om = np.unwrap(np.asarray(check_radians(omega, "omega", 4 * np.pi), np.float64))
    if om.ndim != 1 or len(om) < 2:
        raise ValueError("omega: at least two frame angles")
    steps = np.diff(om)
    step = float(np.median(steps))
    if step == 0 or np.any(np.abs(steps - step) > rtol * abs(step)):
        raise ValueError(f"omega: the steps are not uniform (median {step:g}, range {steps.min():g} .. "
                         f"{steps.max():g} rad)")
    fpb = int(frames_per_bin)
    if n_frames is None:
        n_frames = len(om) // fpb * fpb
    if n_frames % fpb or n_frames > len(om) or n_frames < fpb:
        raise ValueError("n_frames must be a positive multiple of frames_per_bin, at most len(omega)")
    shift = {"start": 0.0, "center": 0.5, "end": 1.0}[label]
    # the interval of frame j is [s_j, s_j + step]; s_0 fitted to all frames (robust to readback jitter)
    j = np.arange(n_frames)
    s0 = float(np.mean(om[:n_frames] - shift * step - j * step))
    n_bins = n_frames // fpb
    d = n_frames * step / n_bins
    return s0 + (np.arange(n_bins) + 0.5) * d
