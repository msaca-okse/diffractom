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


def geometry_from_pyfai(ai, rotation_axis, frame=None):
    """eta_0_direction and wavelength of data integrated with pyFAI, with eta = pyFAI's chi.

    ai : a pyFAI AzimuthalIntegrator (or anything with a .wavelength in meters), or the path of a .poni file.
    rotation_axis : the direction about which a positive rotation angle turns the sample counterclockwise (right-hand
        rule), in pyFAI's laboratory frame: "up" or "down" for a vertical axis, or a 3-vector (x, y, z) of that
        frame (x horizontal, y vertical up, z along the beam). No default: state it (see below).
    frame : None (diffractom's default frame) or a cfg (or dict) with beam_direction and rotation_axis: the eta
        directions are returned in that frame.

    pyFAI's chi is the angle atan2(y, x) in its laboratory frame. diffractom's z is the rotation axis and x the beam,
    so chi = 0 points along pyFAI's x expressed in diffractom's frame (rotation angle 0); chi is right-handed about the
    beam (chi = 90 deg along pyFAI's y = beam x x), as diffractom's eta is. Use
    the result with eta_angles = the chi bin centers of the integration in radians
    (np.deg2rad(integrate2d(...).azimuthal)) and rotation_angles in the sense of rotation_axis. It is only as right as the poni's detector orientation (how the
    frames are stored; pyFAI's ``orientation``) and the stated rotation_axis: if a fit is much worse than expected,
    try the other rotation_axis or negated rotation angles (several such conventions can describe bulk data equally
    well; a spatially resolved fit tells them apart).

    Returns {"eta_0_direction": [...], "wavelength": Angstrom}, to merge into cfg.
    """
    if isinstance(ai, (str, bytes)) or hasattr(ai, "__fspath__"):
        import pyFAI
        ai = pyFAI.load(str(ai))
    if isinstance(rotation_axis, str):
        if rotation_axis not in _AXES:
            raise ValueError(f"rotation_axis must be 'up', 'down' or a 3-vector, not {rotation_axis!r}")
        rotation_axis = _AXES[rotation_axis]
    z = np.asarray(rotation_axis, np.float64).reshape(3)
    z = z / np.linalg.norm(z)
    beam = np.array([0.0, 0.0, 1.0])                     # pyFAI's beam direction
    if abs(z @ beam) > 1e-6:
        raise ValueError("rotation_axis must be perpendicular to the beam")
    y = np.cross(z, beam)                                # diffractom's frame in pyFAI's coordinates
    to_model = np.stack([beam, y, z])                    # rows: diffractom's x, y, z
    clean = lambda v: [float(a) + 0.0 for a in np.round(v, 12)]
    from ..operators._cfg import frame_of
    F = None if frame is None else frame_of(frame)
    to_cfg = (lambda v: v) if F is None else (lambda v: F @ v)
    # chi = 90 deg (pyFAI's y) is diffractom's beam x eta_0_direction: to_model is a proper rotation
    return {"eta_0_direction": clean(to_cfg(to_model @ [1.0, 0.0, 0.0])),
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
