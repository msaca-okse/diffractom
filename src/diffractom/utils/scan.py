"""Helpers that fill the cfg from what an experiment records: the pyFAI geometry and the frames' rotation angles.

diffractom's default frame: the beam runs along +x, the sample turns about +z (a positive rotation angle turns it
counterclockwise seen from +z), and the translation index runs along the image's y (docs: Geometry and the scan). The cfg keys
beam_direction and rotation_axis choose another frame.
"""
from __future__ import annotations

import numpy as np

from .angles import check_radians

LABELS = ("start", "center", "end")
_AXES = {"up": (0.0, 1.0, 0.0), "down": (0.0, -1.0, 0.0)}


_ORIGINS = ("top left", "top right", "bottom left", "bottom right")


def geometry_from_pyfai(ai, rotation_axis, chi, origin, frame=None):
    """eta_0_direction, eta_angles and wavelength of data integrated with pyFAI.

    ai : a pyFAI AzimuthalIntegrator (or anything with a .wavelength in meters), or the path of a .poni file.
    rotation_axis : the direction about which a positive rotation angle turns the sample counterclockwise (right-hand
        rule): "up" or "down" for a vertical axis, or a 3-vector (h, v, b) with h horizontal to the right seen from the
        sample, v vertical up, b along the beam. No default: state it.
    chi : the azimuthal bin centers of the integration: the result of ai.integrate2d (its .azimuthal in its unit,
        chi_deg or chi_rad), or pyFAI's chi in radians (np.deg2rad(result.azimuthal)).
    origin : where the stored image's first pixel (row 0, column 0) is on the detector, seen from the sample (looking
        downstream): "top left", "top right", "bottom left" or "bottom right". No default: state it. pyFAI's
        orientations 2 and 3 are "top left" and "bottom left" (1: "top right", 4: "bottom right"), but pyFAI's chi does
        not depend on the orientation in the poni: give the detector's real one here. DanMAX's Pilatus: "top left".
    frame : None (diffractom's default frame) or a cfg (or dict) with beam_direction and rotation_axis: the eta
        directions are returned in that frame.

    pyFAI's chi is the angle in the stored image from its column axis (chi = 0) towards its row axis (chi = 90 deg),
    whatever the poni's orientation. Whether that turns right- or left-handed about the beam depends on how the
    detector stores its image: right-handed for "top left" and "bottom right", left-handed for "bottom left" (pyFAI's
    native orientation) and "top right". diffractom's eta turns right-handed, so eta = chi or eta = -chi, and
    eta = 0 points along the column axis.

    Returns {"eta_0_direction": [...], "eta_angles": +-chi (radians), "wavelength": Angstrom}, to merge into cfg.
    With eta = -chi the eta_angles run the other way than the chi bins; the data keep their order.
    """
    if isinstance(ai, (str, bytes)) or hasattr(ai, "__fspath__"):
        import pyFAI
        ai = pyFAI.load(str(ai))
    if origin not in _ORIGINS:
        raise ValueError(f"origin must be one of {_ORIGINS} (where pixel (0, 0) is, seen from the sample), "
                         f"not {origin!r}")
    if hasattr(chi, "azimuthal"):                         # an Integrate2dResult
        unit = str(getattr(chi, "azimuthal_unit", "chi_deg"))
        values = np.asarray(chi.azimuthal, np.float64)
        if "deg" in unit:
            values = np.deg2rad(values)
        elif "rad" not in unit:
            raise ValueError(f"chi: unknown azimuthal unit {unit!r} (chi_deg or chi_rad)")
    else:
        values = np.asarray(check_radians(chi, "chi", 2 * np.pi + 1e-9), np.float64)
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
    row_axis = np.array([0.0, 0.0, -1.0 if origin.startswith("top") else 1.0])     # rows grow down / up
    col_axis = np.array([0.0, -1.0 if origin.endswith("left") else 1.0, 0.0])     # columns grow right / left
    sense = float(np.sign(np.cross(col_axis, row_axis) @ beam))                     # +1: chi right-handed
    clean = lambda u: [float(a) + 0.0 for a in np.round(u, 12)]
    from ..operators._cfg import frame_of
    F = None if frame is None else frame_of(frame)
    to_cfg = (lambda u: u) if F is None else (lambda u: F @ u)
    return {"eta_0_direction": clean(to_cfg(to_model @ col_axis)),
            "eta_angles": sense * values,
            "wavelength": float(ai.wavelength) * 1e10}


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
