"""Regularizers of a reconstruction, added to the loss. The coefficients are always non-negative (and zero outside the
solver's `support`, by default the field of view): that constraint needs no regularizer object::

    L1(weight)            weight * sum(x)                    (x >= 0: the total volume; favours few orientations)
    TV(weight)            weight * sum_k TV(x_k)             (total variation of every orientation's image)
    TreeTV(tree, weight)  hierarchical total variation over nested orientation cells (optimization.orientation_tree;
                          local coefficient layout, SPDHG)

The weight is in the units of the loss (photons for Poisson, squared data units for LeastSquares) per coefficient
unit. Which solver supports which regularizer: diffractom.optimization.solvers (a combination that is not available
raises an error that says so).
"""
from __future__ import annotations


class Regularizer:
    def __init__(self, weight):
        self.weight = float(weight)
        if self.weight < 0:
            raise ValueError(f"{type(self).__name__}: the weight must be >= 0")

    def __repr__(self):
        return f"{type(self).__name__}({self.weight:g})"


class L1(Regularizer):
    """weight * sum(x) for x >= 0."""


class TV(Regularizer):
    """weight * sum_k TV(x_k): the total variation of every orientation's image."""


class TreeTV(Regularizer):
    """The hierarchical total variation over an OrientationTree's nested cells (weight per degree)."""

    def __init__(self, tree, weight):
        super().__init__(weight)
        self.tree = tree


def as_list(regularizer):
    if regularizer is None:
        return []
    regs = list(regularizer) if isinstance(regularizer, (list, tuple)) else [regularizer]
    for r in regs:
        if not isinstance(r, Regularizer):
            raise TypeError(f"not a regularizer: {r!r} (use L1, TV or TreeTV)")
    kinds = [type(r) for r in regs]
    if len(set(kinds)) != len(kinds):
        raise ValueError("each kind of regularizer at most once")
    return regs
