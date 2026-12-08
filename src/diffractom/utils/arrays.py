"""Shape, dtype and layout checks for the arrays passed to the operators and solvers.

Conventions (all C-contiguous float32):
  coefficients  (K, Ny, Nx): coeffs[k] is the image of orientation k, rows y, columns x
  data          (N_Omega, My, N_eta, N_rings): data[a, s, e, r] is rotation bin a, translation s, azimuthal bin e,
                ring r. The flat form (N_Omega, My, N_seg), N_seg = N_eta * N_rings (the layout in memory: segment
                j = eta_bin * N_rings + ring), is still accepted with a DeprecationWarning (the same array reshaped).
  weights       per ring (N_rings,), per segment (N_eta, N_rings), per (translation, segment) (My, N_eta, N_rings)
                or the data shape (one per data point); likewise gain and background
  support       (Ny, Nx) boolean
"""
import warnings

import numpy as np
import pyopencl.array as clarray

from .transfer import to_device as _to_device


_FLAT_DATA = False


def use_flat_data(flag=True):
    """Transition aid for scripts written for diffractom <= 0.3: with use_flat_data(), the operators' data_shape and
    outputs keep the flat form (N_Omega, My, N_eta * N_rings), as before, and flat inputs give no warning. It holds
    for the whole process. It will be removed together with the old cfg keys; new code uses the 4D shape."""
    global _FLAT_DATA
    if flag:
        warnings.warn("use_flat_data() is a transition aid for scripts written for diffractom <= 0.3 and will be "
                      "removed; data are shaped (N_Omega, My, N_eta, N_rings)", DeprecationWarning, stacklevel=2)
    _FLAT_DATA = bool(flag)


def data_shape_of(n_omega, my, n_eta, n_rings):
    """The data shape of an operator: (N_Omega, My, N_eta, N_rings), or (N_Omega, My, N_eta * N_rings) after
    use_flat_data(). my may be -1 (for reshapes)."""
    if _FLAT_DATA:
        return (int(n_omega), int(my), int(n_eta) * int(n_rings))
    return (int(n_omega), int(my), int(n_eta), int(n_rings))


def flat_data_shape(shape):
    """(N_Omega, My, N_seg) of a data shape (N_Omega, My, N_eta, N_rings); other shapes as they are."""
    t = tuple(int(v) for v in shape)
    return t if len(t) <= 3 else (t[0], t[1], int(np.prod(t[2:])))


def _accepts_flat(got, shape):
    """got is the other form of the data shape: flat for a 4D shape, or (after use_flat_data) 4D for a flat one."""
    if len(shape) == 4:
        return tuple(got) == flat_data_shape(shape)
    return _FLAT_DATA and len(shape) == 3 and len(got) == 4 and flat_data_shape(got) == tuple(shape)


def _flat_warning(name, shape):
    warnings.warn(f"{name}: data shaped (N_Omega, My, N_eta * N_rings) are deprecated and will be removed in a future "
                  f"version; pass them shaped "
                  f"{tuple(shape)} = (N_Omega, My, N_eta, N_rings) (the same array, reshaped)", DeprecationWarning,
                  stacklevel=4)


def per_point_host(a, dshape, name):
    """A weight-like array (weights, gain, background) as a flat float32 NumPy array whose length is a period of the
    data: N_seg (one per segment; a scalar or one value per ring (4D data shape) is repeated), My * N_seg (one per
    translation and segment) or the data size (one per data point). Data point i then has the value a[i % len(a)]."""
    n_om, my, n_seg = flat_data_shape(dshape)
    h = np.ascontiguousarray(a, dtype=np.float32).ravel()
    if h.size == 1:
        h = np.full(n_seg, float(h[0]), np.float32)
    elif len(dshape) == 4 and h.size == dshape[-1] and h.size != n_seg:
        h = np.tile(h, n_seg // h.size)                     # one value per ring, the same in every azimuthal bin
    if h.size not in (n_seg, my * n_seg, n_om * my * n_seg):
        raise ValueError(f"{name} must have N_rings = {dshape[-1]} elements (one per ring), N_seg = {n_seg} (one per "
                         f"segment, e.g. shaped (N_eta, N_rings)), My * N_seg = {my * n_seg} (one per translation "
                         f"and segment) or the data size {n_om * my * n_seg}; got shape {np.shape(a)}")
    return h


def check_device(a, shape, name):
    """A pyopencl array of the given shape, float32 and C-contiguous; raises otherwise."""
    if not isinstance(a, clarray.Array):
        raise TypeError(f"{name} must be a pyopencl array (or a NumPy array where accepted), not {type(a).__name__}")
    if a.dtype != np.float32:
        raise TypeError(f"{name} must be float32, not {a.dtype}")
    if not a.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous (e.g. clarray.to_device(queue, np.ascontiguousarray(a)))")
    if tuple(a.shape) != tuple(shape):
        if not _accepts_flat(a.shape, shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, not {tuple(a.shape)}")
        if len(shape) == 4:
            _flat_warning(name, shape)
        a = a.reshape(tuple(shape))                         # a view of the same buffer
    return a


def as_host(a, shape, name):
    """A C-contiguous float32 NumPy array of the given shape: a itself if it already is one,
    otherwise a converted copy."""
    out = np.ascontiguousarray(a, dtype=np.float32)
    if out.shape != tuple(shape):
        if not _accepts_flat(out.shape, shape):
            raise ValueError(f"{name} must have shape {tuple(shape)}, not {out.shape}")
        if len(shape) == 4:
            _flat_warning(name, shape)
        out = out.reshape(tuple(shape))                     # a view: in-place updates reach the caller's array
    return out


def to_device(queue, a, shape, name):
    """A device array from a NumPy array (converted to C-contiguous float32 and uploaded) or a
    pyopencl array (checked)."""
    if isinstance(a, clarray.Array):
        return check_device(a, shape, name)
    return _to_device(queue, as_host(a, shape, name))


def supports_streaming(op):
    """Whether the solvers can stream the coefficients of this operator from host memory (batched
    operators with the fused adjoint update, e.g. SinglePhaseForwardOperator)."""
    return (hasattr(op, "adjoint_batches_cl") and hasattr(op, "batches")
            and getattr(op, "coefficient_layout", "dense") == "dense")


def prepare_inputs(op, queue, x0, b, weights):
    """
    The inputs of a solver's run(): returns (streamed, x0, b, weights, uploaded, host_x0, w_period).

    x0: a NumPy array or a pyopencl array (checked). A NumPy array is streamed (converted to
    C-contiguous float32 if needed, else used as is, so it is updated in place) if the operator
    supports streaming; otherwise it is uploaded, the solver runs on the GPU and copies the result
    back into host_x0 (the converted array) at the end. b and weights: NumPy arrays are converted and
    uploaded (listed in uploaded, for release after the run), pyopencl arrays are checked. Shapes
    are those of the operator's coeff_shape and data_shape where it has them.

    weights: one per segment (N_seg elements, shared by all rotations and translations) or one per
    data point (the data shape); w_period is the number of weights, so that data point i has the
    weight weights[i % w_period].
    """
    uploaded = []
    host_x0 = None
    cshape = getattr(op, "coeff_shape", None) or tuple(np.shape(x0))
    streamed = not isinstance(x0, clarray.Array) and supports_streaming(op)
    if streamed:
        x0 = as_host(x0, cshape, "x0")
    elif not isinstance(x0, clarray.Array):
        host_x0 = as_host(x0, cshape, "x0")
        x0 = _to_device(queue, host_x0)
    else:
        check_device(x0, cshape, "x0")
    dshape = getattr(op, "data_shape", None) or tuple(b.shape)
    if not isinstance(b, clarray.Array):
        b = _to_device(queue, as_host(b, dshape, "b"))
        uploaded.append(b)
    else:
        b = check_device(b, dshape, "b")
    n_seg, n_all = flat_data_shape(dshape)[2], int(np.prod(dshape))
    w_period = n_seg
    if weights is not None:
        if not isinstance(weights, clarray.Array):
            w = per_point_host(weights, dshape, "weights")
            if w.size not in (n_seg, n_all):
                raise ValueError(f"weights must have N_rings, N_seg = {n_seg} elements (one per segment) or the "
                                 f"data shape {tuple(dshape)} (one per data point), not shape {np.shape(weights)}")
            weights = _to_device(queue, w)
            uploaded.append(weights)
        elif weights.dtype != np.float32 or weights.size not in (n_seg, n_all) or not weights.flags.c_contiguous:
            raise ValueError(f"weights must be C-contiguous float32 with N_seg = {n_seg} elements (one per "
                             f"segment) or {n_all} (one per data point); got shape {weights.shape}, {weights.dtype}")
        w_period = int(weights.size)
    return streamed, x0, b, weights, uploaded, host_x0, w_period
