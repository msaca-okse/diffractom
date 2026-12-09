"""Forward and adjoint operators for pole-figure texture tomography."""

from ._cfg import Scan, resolve_cfg, upgrade_cfg
from .single_phase_forward_operator import SinglePhaseForwardOperator
from .power import estimate_L_power
from .local_forward_operator import LocalSinglePhaseForwardOperator
from .local_support import LocalSupport
from .quadrature import QuadratureRule
from .matrix_tomographic_operator import MatrixTomographicOperator
from .sum_operator import SumOperator
from .ray_factors import RayFactorOperator
from .eta_binning import EtaBinnedOperator, eta_binned_cfg
from .bragg_edge_tomographic_operator import (
    BraggEdgeTomographicOperator,
    bragg_edge_matrix,
    build_bragg_matrix_gpu,
    build_bragg_matrix_cpu,
)

__all__ = [
    "Scan",
    "resolve_cfg",
    "upgrade_cfg",
    "SinglePhaseForwardOperator",
    "LocalSinglePhaseForwardOperator",
    "LocalSupport",
    "estimate_L_power",
    "QuadratureRule",
    "MatrixTomographicOperator",
    "SumOperator",
    "RayFactorOperator",
    "EtaBinnedOperator",
    "eta_binned_cfg",
    "BraggEdgeTomographicOperator",
    "bragg_edge_matrix",
    "build_bragg_matrix_gpu",
    "build_bragg_matrix_cpu",
]
