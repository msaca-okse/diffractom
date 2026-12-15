"""diffractom — GPU-accelerated texture tomography reconstruction for diffraction data."""

__version__ = "0.5.0.post1"  # the single source: pyproject.toml reads it (dynamic version)

from .crystallography.material import Material
from .crystallography.intensity import IntensityModel
from .utils.orientations import OrientationSet
from .utils.support import fov_support_mask
from .utils.counting import pyfai_gain, gain_from_pairs
from .utils.scan import geometry_from_pyfai, rotation_angles_from_frames
from .detector.rings import RingTable, RingBinner
from .operators.single_phase_forward_operator import SinglePhaseForwardOperator
from .operators._cfg import upgrade_cfg
from .operators.quadrature import QuadratureRule
from .operators.matrix_tomographic_operator import MatrixTomographicOperator
from .operators.sum_operator import SumOperator
from .operators.ray_factors import RayFactorOperator
from .operators.eta_binning import EtaBinnedOperator, eta_binned_cfg
from .operators.bragg_edge_tomographic_operator import BraggEdgeTomographicOperator, bragg_edge_matrix
from .optimization.losses import LeastSquares, Huber, Poisson
from .optimization.regularizers import L1, TV, TreeTV
from .optimization.solvers import FISTA, PDHG, SPDHG, OSEM
from .optimization import FISTAHuber, FISTAPoisson, PDHGPoisson, SPDHGPoisson, OSEMPoisson  # deprecated
from .optimization.em_scales import em_scales
from .optimization.orientation_tree import OrientationTree
from .optimization.fista_sum import FISTASum
from .utils.provenance import provenance
from .memory import estimate_memory

__all__ = [
    "IntensityModel",
    "Material",
    "OrientationSet",
    "fov_support_mask",
    "pyfai_gain",
    "gain_from_pairs",
    "geometry_from_pyfai",
    "RingTable",
    "RingBinner",
    "rotation_angles_from_frames",
    "SinglePhaseForwardOperator",
    "upgrade_cfg",
    "QuadratureRule",
    "LeastSquares",
    "Huber",
    "Poisson",
    "L1",
    "TV",
    "TreeTV",
    "FISTA",
    "PDHG",
    "SPDHG",
    "OSEM",
    "FISTAHuber",
    "FISTAPoisson",
    "PDHGPoisson",
    "SPDHGPoisson",
    "OSEMPoisson",
    "em_scales",
    "OrientationTree",
    "FISTASum",
    "provenance",
    "estimate_memory",
    "MatrixTomographicOperator",
    "SumOperator",
    "RayFactorOperator",
    "EtaBinnedOperator",
    "eta_binned_cfg",
    "BraggEdgeTomographicOperator",
    "bragg_edge_matrix",
]

# moved out of the top level; the old names work with a warning: the local basis (still being tested), the step-size
# estimators (the solvers estimate L themselves, L="auto") and the SO(3)/S2 reinterpolation helpers
_MOVED = {"LocalSinglePhaseForwardOperator": "diffractom.experimental", "LocalSupport": "diffractom.experimental",
          "estimate_L_power": "diffractom.operators.power", "estimate_L_sum": "diffractom.optimization.fista_sum",
          "estimate_L_power_streamed": "diffractom.optimization.streaming",
          **{n: "diffractom.utils.reinterpolation" for n in ("build_so3_interpolation_kernel", "interpolate_so3",
                                                             "build_s2_interpolation_kernel", "interpolate_s2",
                                                             "project_rotations_to_s2")}}


def __getattr__(name):
    if name in _MOVED:
        import importlib
        import warnings
        warnings.warn(f"diffractom.{name} moved to {_MOVED[name]} (from {_MOVED[name]} import {name})",
                      DeprecationWarning, stacklevel=2)
        return getattr(importlib.import_module(_MOVED[name]), name)
    raise AttributeError(f"module 'diffractom' has no attribute {name!r}")
