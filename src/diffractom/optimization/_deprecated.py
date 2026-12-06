"""Deprecated public names of the solver engines (the old API keeps working, with a DeprecationWarning)."""
import warnings

REPLACEMENTS = {
    "FISTAHuber": "FISTA(op, LeastSquares(b, weights)) or FISTA(op, Huber(b, delta, weights)), regularizers L1 / TV",
    "FISTAPoisson": "FISTA(op, Poisson(b, gain=..., weights=..., background=...))",
    "PDHGPoisson": "PDHG(op, Poisson(b, gain=..., weights=...))",
    "SPDHGPoisson": "SPDHG(op, Poisson(b, gain=..., weights=...), subsets=8)",
    "OSEMPoisson": "OSEM(op, Poisson(b, gain=..., weights=...), subsets=8)",
}


def deprecated(cls):
    """A subclass of the engine class that warns once per construction."""
    hint = REPLACEMENTS[cls.__name__]

    class Deprecated(cls):
        def __init__(self, *args, **kwargs):
            warnings.warn(f"diffractom.{cls.__name__} is deprecated and will be removed in a future version; use {hint} "
                          "(see the README, Basic usage)", DeprecationWarning, stacklevel=2)
            super().__init__(*args, **kwargs)

    Deprecated._legacy = True     # engines that changed in 0.4 keep the old behavior under the old name
    Deprecated.__name__, Deprecated.__qualname__, Deprecated.__module__ = cls.__name__, cls.__qualname__, cls.__module__
    Deprecated.__doc__ = f"Deprecated: use {hint}.\n\n" + (cls.__doc__ or "")
    return Deprecated
