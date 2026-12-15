"""Data terms of a reconstruction (losses): the measured data, their noise model and which data points are fitted.

A loss holds the data b, shaped as the operator's data_shape (N_Omega, My, N_eta, N_rings), and compares a prediction
mu = A x with them. It is given to a solver together with the operator (FISTA, PDHG, SPDHG, OSEM in
diffractom.optimization.solvers), and it scores a prediction: ``loss(op.direct(x), rows=held)``::

    Huber(b, delta, weights)            sum_i w_i h_delta(mu_i - b_i)   (quadratic below delta, linear above)
    LeastSquares(b, weights)            1/2 sum_i w_i (mu_i - b_i)^2    (= Huber with delta = inf)
    Poisson(b, gain, weights, background)
                                        sum_i w_i / g_i [mu_i' - b_i + b_i log(b_i / mu_i')],
                                        mu_i' = max(mu_i, 0) + bg_i + eps_counts g_i
                                        (the Poisson deviance in photons: zero at a perfect fit)

The arguments::

    weights : per ring (N_rings,), per segment (N_eta, N_rings), per (translation, segment) (My, N_eta, N_rings) or
        data-shaped; 0 leaves a data point out. None: all 1.
    gain : Poisson only. Data units per photon (var / mean), shaped as the weights; a scalar broadcasts; None: the data
        are photon counts. See diffractom.utils.counting (pyfai_gain, gain_from_pairs).
    background : Poisson only. A fixed additive prediction (data units), shaped as the gain; None: none.
    rows : the rotation angles that are fitted, a bool mask (N_Omega,) or indices; None: all. The other angles are held
        out (e.g. evaluation.block_split): the solvers do not use them, and loss(mu, rows=...) scores a prediction there.
"""
from __future__ import annotations

import numpy as np

from ..evaluation import poisson_deviance


def _host(a):
    if a is None:
        return None
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _broadcast(a, dshape, name):
    """A per-segment, per-(translation, segment) or data-shaped array as a data-shaped view."""
    from ..utils.arrays import flat_data_shape, per_point_host
    h = per_point_host(a, dshape, name)
    n_omega, my, n_seg = flat_data_shape(dshape)
    if h.size == n_seg:
        return np.broadcast_to(h.reshape(1, 1, n_seg), (n_omega, my, n_seg)).reshape(dshape)
    if h.size == my * n_seg:
        return np.broadcast_to(h.reshape(1, my, n_seg), (n_omega, my, n_seg)).reshape(dshape)
    return h.reshape(dshape)


def _row_index(rows, n_omega):
    if rows is None:
        return np.arange(n_omega)
    r = np.asarray(rows)
    return np.flatnonzero(r) if r.dtype == bool else r.astype(np.int64)


class Loss:
    """Base class: the data b, weights and the fitted rows (see the module docstring)."""

    def __init__(self, b, weights=None, rows=None):
        self.b = b
        self.weights = weights
        self.rows = rows

    @property
    def data_shape(self):
        return tuple(self.b.shape)

    def fitted_rows(self):
        """Indices of the fitted angles."""
        return _row_index(self.rows, self.data_shape[0])

    def solver_weights(self):
        """The weights a solver without angle subsets uses: as given if all angles are fitted, else data-shaped with
        the held-out angles at 0."""
        if self.rows is None:
            return self.weights
        dshape = self.data_shape
        w = np.zeros(dshape, np.float32)
        idx = self.fitted_rows()
        w[idx] = 1.0 if self.weights is None else _broadcast(_host(self.weights), dshape, "weights")[idx]
        return w

    def _rows_for(self, rows):
        if isinstance(rows, str):
            if rows == "fitted":
                return self.fitted_rows()
            if rows == "all":
                return np.arange(self.data_shape[0])
            raise ValueError("rows: 'fitted', 'all', a bool mask or indices")
        return _row_index(rows, self.data_shape[0])


class Huber(Loss):
    """sum_i w_i h_delta(mu_i - b_i): h(r) = r^2 / 2 for |r| <= delta, delta (|r| - delta / 2) above (module
    docstring). delta in data units; the default np.inf is least squares (LeastSquares)."""

    def __init__(self, b, delta=np.inf, weights=None, rows=None):
        super().__init__(b, weights, rows)
        self.huber_delta = float(delta)
        if not self.huber_delta > 0:
            raise ValueError("Huber: delta must be > 0 (np.inf: least squares)")

    def __call__(self, prediction, rows="fitted"):
        b, mu = _host(self.b), _host(prediction).reshape(self.data_shape)
        w = None if self.weights is None else _broadcast(_host(self.weights), self.data_shape, "weights")
        d = self.huber_delta
        total = 0.0
        for a in self._rows_for(rows):
            r = np.abs((mu[a] - b[a]).astype(np.float64))
            h = np.where(r <= d, 0.5 * r * r, d * (r - 0.5 * d))
            total += float(np.sum(h if w is None else w[a] * h))
        return total


class LeastSquares(Huber):
    """1/2 sum_i w_i (mu_i - b_i)^2: Huber with delta = inf (module docstring)."""

    def __init__(self, b, weights=None, rows=None):
        super().__init__(b, np.inf, weights, rows)

    def __call__(self, prediction, rows="fitted"):
        """The loss of a prediction (data shape) over `rows` ("fitted", "all", a bool mask or indices)."""
        b, mu = _host(self.b), _host(prediction).reshape(self.data_shape)
        w = None if self.weights is None else _broadcast(_host(self.weights), self.data_shape, "weights")
        total = 0.0
        for a in self._rows_for(rows):
            r = (mu[a] - b[a]).astype(np.float64)
            total += 0.5 * float(np.sum(r * r if w is None else w[a] * r * r))
        return total


class Poisson(Loss):
    """The Poisson deviance in photons (module docstring): the likelihood of photon-counting data."""

    def __init__(self, b, gain=None, weights=None, background=None, rows=None, eps_counts=1e-3):
        super().__init__(b, weights, rows)
        self.gain = gain
        self.background = background
        self.eps_counts = float(eps_counts)

    def __call__(self, prediction, rows="fitted", per_point=False):
        """The deviance (photons) of a prediction over `rows` ("fitted", "all", a bool mask or indices); per_point:
        divided by the number of counted data points there (the held-out deviance per point of model comparisons)."""
        return poisson_deviance(self.b, prediction, gain=self.gain, weights=self.weights, background=self.background,
                                rows=self._rows_for(rows), eps_counts=self.eps_counts, per_point=per_point)

    def best_scale(self, prediction, rows="fitted"):
        """The global scale s that minimizes this deviance of s * prediction over `rows` (default: the fitted
        angles; evaluation.poisson_best_scale). After a solve: ``x *= loss.best_scale(op.direct(x))``."""
        from ..evaluation import poisson_best_scale
        return poisson_best_scale(self.b, prediction, gain=self.gain, weights=self.weights,
                                  background=self.background, rows=self._rows_for(rows), eps_counts=self.eps_counts)
