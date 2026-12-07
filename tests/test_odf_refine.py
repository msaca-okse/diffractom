"""refine_orientations (CPU only): kept parents, children per parent, keep_mass."""
import numpy as np
from scipy.spatial.transform import Rotation

from diffractom.odf_basis import nearest_misorientation, refine_orientations, symmetry_rotations, to_fundamental_zone


def test_refine_orientations_children_and_keep_mass():
    sym = symmetry_rotations("cubic")
    q = to_fundamental_zone(Rotation.random(50, random_state=0).as_quat(), sym)
    w = np.zeros(50)
    w[:3] = [3.0, 2.0, 1.0]
    # n_sub = 2: 8 children per kept parent at (+-1, +-1, +-1) deg rotation-vector offsets (spacing 4 deg), 2 deg
    # apart, so none is removed by the thinning at 0.7 x 2 deg
    kids = refine_orientations(q, w, np.deg2rad(4.0), "cubic", n_sub=2)
    assert len(kids) == 24
    assert nearest_misorientation(kids, q[:3], sym).max() < np.deg2rad(2.0)
    # keep_mass 0.5: only the strongest parent (3 of the total 6)
    assert len(refine_orientations(q, w, np.deg2rad(4.0), "cubic", n_sub=2, keep_mass=0.5)) == 8
