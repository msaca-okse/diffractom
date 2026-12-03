"""Solvers: Poisson (FISTA, PDHG, SPDHG, OSEM), least squares / Huber (FISTA), proximal operators, TV, EM scale factors."""

from .fista_huber import FISTAHuber as _FISTAHuber
from .fista_poisson import FISTAPoisson as _FISTAPoisson
from .pdhg_poisson import PDHGPoisson as _PDHGPoisson
from .spdhg_poisson import SPDHGPoisson as _SPDHGPoisson
from .osem_poisson import OSEMPoisson as _OSEMPoisson
from .em_scales import em_scales
from .poisson_term import PoissonTerm
from .streaming import estimate_L_power_streamed
from .fista_sum import FISTASum, estimate_L_sum
from .orientation_tree import OrientationTree

__all__ = ["FISTA", "PDHG", "SPDHG", "OSEM", "LeastSquares", "Huber", "Poisson", "L1", "TV", "TreeTV",
           "FISTAHuber", "FISTAPoisson", "PDHGPoisson", "SPDHGPoisson", "OSEMPoisson", "em_scales", "PoissonTerm", "estimate_L_power_streamed",
           "FISTASum", "estimate_L_sum", "OrientationTree"]

# the solver API: losses, regularizers, algorithms
from .losses import Huber, LeastSquares, Poisson
from .regularizers import L1, TV, TreeTV
from .solvers import FISTA, OSEM, PDHG, SPDHG

# the engines under their old public names: deprecated (they warn), still working
from ._deprecated import deprecated as _deprecated
FISTAHuber = _deprecated(_FISTAHuber)
FISTAPoisson = _deprecated(_FISTAPoisson)
PDHGPoisson = _deprecated(_PDHGPoisson)
SPDHGPoisson = _deprecated(_SPDHGPoisson)
OSEMPoisson = _deprecated(_OSEMPoisson)
