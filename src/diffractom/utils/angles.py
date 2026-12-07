"""Angles in diffractom are in radians (since 0.4; only the lattice angles alpha, beta, gamma of a unit cell stay in
degrees, as in CIF files). Helpers that catch values given in degrees and keyword names of earlier versions.

check_radians(value, name, limit): a ValueError when |value| exceeds a limit no sensible value in radians reaches
(e.g. a kernel width or grid spacing above pi / 4, a scan angle above 4 pi): such a value was almost certainly meant
in degrees. Small values in degrees (a spacing of 0.5 deg passed as 0.5) cannot be told apart; the renamed keywords
(renamed_degree_keywords) catch scripts that used the old names.
"""
import functools

import numpy as np

ORIENTATION_LIMIT = np.pi / 4    # kernel widths, grid spacings, tolerances and distances in orientation space


def check_radians(value, name, limit=ORIENTATION_LIMIT):
    """value (scalar or array) unchanged; ValueError if some |value| > limit (it looks like degrees)."""
    if value is None:
        return value
    a = np.abs(np.asarray(value, dtype=np.float64))
    if a.size and np.nanmax(a) > limit:
        v = float(np.nanmax(a))
        raise ValueError(f"{name} is in radians (diffractom >= 0.4); {v:g} looks like degrees: pass "
                         f"np.deg2rad({v:g}) = {np.deg2rad(v):.6g}")
    return value


def renamed_degree_keywords(**renames):
    """Decorator: calling with an old keyword (in degrees, e.g. spacing_deg) raises a TypeError that names the new
    keyword (in radians, e.g. spacing): @renamed_degree_keywords(spacing_deg="spacing")."""
    def wrap(f):
        @functools.wraps(f)
        def inner(*args, **kwargs):
            old = [k for k in kwargs if k in renames]
            if old:
                k = old[0]
                raise TypeError(f"{f.__qualname__}: {k} (degrees) was replaced by {renames[k]} in radians in "
                                f"diffractom 0.4: {renames[k]}=np.deg2rad({kwargs[k]!r})")
            return f(*args, **kwargs)
        return inner
    return wrap
