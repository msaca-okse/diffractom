"""
Orientation basis from the sample's ODF, without peak indexing.

Summed over the translations, the texture-tomography data become a bulk measurement, data = PF @ w,
where w_k is the volume of the sample with orientation k (the ODF): the operator is the texture
operator on a single pixel (1 x 1 grid, one translation), so all its PF machinery (sparse or
generated matrix, batching) applies, and the problem is small in data and coefficients. The ODF
is reconstructed coarse to fine: a uniform grid of the fundamental zone at spacing h0, then
refinements at half the spacing around the orientations with weight. A TT basis is then the
support of the fine ODF (thinned to a minimum distance) or a sample drawn from it.

Orientations are rotation matrices U (crystal -> sample frame) as OrientationSet holds them, or their unit
quaternions (x, y, z, w); the crystal symmetry acts from the right (U and U S are the same). Angles (spacings, kernel
widths, distances, misorientations) are in radians.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
import pyopencl.array as clarray
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .crystallography import point_groups
from .operators._cfg import resolve_cfg, single_pixel_cfg, upgrade_cfg, uses_old_keys, with_material_wavelength
from .operators.pf_generate import SparsePFGenerator
from .operators.single_phase_forward_operator import SinglePhaseForwardOperator
from .optimization.fista_huber import FISTAHuber
from .optimization.streaming import estimate_L_power_streamed
from .utils.arrays import data_shape_of
from .utils.angles import check_radians, renamed_degree_keywords
from .utils.orientations import OrientationSet

POINT_GROUPS = {
    "triclinic": point_groups.trivial,
    "monoclinic": point_groups.cyclic_2,
    "orthorhombic": point_groups.orthorhombic,
    "tetragonal": point_groups.tetragonal,
    "trigonal": point_groups.trigonal,
    "hexagonal": point_groups.hexagonal,
    "cubic": point_groups.cubic,
}


# --------------------------------------------------------------------------- symmetry and distances

def symmetry_rotations(symmetry) -> Rotation:
    """The proper rotations of the point group: from a crystal system name ("cubic", ...), a Material
    (its point_group_matrices) or a Rotation."""
    if isinstance(symmetry, Rotation):
        return symmetry
    if isinstance(symmetry, str):
        return Rotation.concatenate(POINT_GROUPS[symmetry])
    mats = getattr(symmetry, "point_group_matrices", None)
    if mats is None:
        raise ValueError("symmetry: a crystal system name, a Material with a point group or a Rotation")
    return Rotation.from_matrix(np.asarray(mats, dtype=np.float64).reshape(-1, 3, 3))


def chord(theta):
    """Quaternion distance |q1 - q2| of two rotations theta (radians) apart: 2 sin(theta / 4)."""
    return 2.0 * np.sin(np.asarray(theta) / 4.0)


def chord_to_angle(d):
    """The rotation angle (radians) between two rotations whose quaternions are d apart (the inverse of chord)."""
    return 4.0 * np.arcsin(np.clip(d / 2.0, 0.0, 1.0))


def equivalents(q, sym: Rotation):
    """(2 G N, 4): the symmetric equivalents of q (N, 4), both signs; row j belongs to q[j % N]."""
    R = Rotation.from_quat(q)
    out = np.concatenate([(R * s).as_quat() for s in sym])
    return np.concatenate([out, -out])


def to_fundamental_zone(q, sym: Rotation, chunk=500_000):
    """The equivalent of each orientation with the smallest rotation angle (largest |w|), w >= 0."""
    out = np.empty((len(q), 4))
    for a in range(0, len(q), chunk):
        R = Rotation.from_quat(q[a:a + chunk])
        eq = np.stack([(R * s).as_quat() for s in sym], axis=1)  # (n, G, 4)
        out[a:a + chunk] = eq[np.arange(len(eq)), np.argmax(np.abs(eq[..., 3]), axis=1)]
    return out * np.where(out[:, 3:4] < 0, -1.0, 1.0)


def thin(q, min_distance, sym: Rotation, order=None):
    """Greedy thinning with symmetry: visit q in `order` (default: as given) and keep an orientation
    unless it is within min_distance (radians) of one already kept. Returns the kept indices."""
    check_radians(min_distance, "min_distance")
    N = len(q)
    order = np.arange(N) if order is None else np.asarray(order)
    tree = cKDTree(equivalents(q, sym))
    used = np.zeros(N, bool)
    keep = []
    r = chord(min_distance)
    for i in order:
        if used[i]:
            continue
        keep.append(i)
        used[np.asarray(tree.query_ball_point(q[i], r), dtype=np.int64) % N] = True
    return np.asarray(keep, dtype=np.int64)


def thin_cells(q, cell, order=None):
    """Approximate thinning for large sets (memory linear in N): bin the rotation vectors (q in the
    fundamental zone) into cubic cells of size cell (radians) and keep the first orientation of every cell
    in `order`. Kept orientations average one per cell; neighbours across a cell face can be close,
    and equivalents across the zone boundary are not merged (both harmless for a basis)."""
    order = np.arange(len(q)) if order is None else np.asarray(order)
    keys = np.floor(Rotation.from_quat(q[order]).as_rotvec() / check_radians(cell, "cell")).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return order[np.sort(first)]


def nearest_misorientation(q_query, q_set, sym: Rotation):
    """Misorientation (radians) from every q_query to the nearest orientation of q_set."""
    d, _ = cKDTree(equivalents(q_set, sym)).query(q_query)
    return chord_to_angle(d)


@renamed_degree_keywords(spacing_deg="spacing")
def uniform_fundamental_zone(spacing, symmetry, method="cubochoric", seed=0):
    """Near-uniform orientations of the fundamental zone at a spacing (radians), as quaternions (N, 4).
    method "cubochoric" (orix.sampling.get_sample_fundamental; its `resolution` = the spacing in degrees) or
    "random" (uniform random rotations, mapped into the zone, thinned to 0.7 spacing)."""
    check_radians(spacing, "spacing")
    sym = symmetry_rotations(symmetry)
    if method == "cubochoric":
        from orix.sampling import get_sample_fundamental
        for group in _orix_groups(len(sym)):                # e.g. order 6: 32 (D3) or 6 (C6)
            try:
                C = _frame_rotation(group, sym)
            except ValueError:
                continue
            r = get_sample_fundamental(resolution=float(np.rad2deg(spacing)), point_group=group, method="cubochoric")
            q = Rotation.from_quat(np.ascontiguousarray(r.data[:, [1, 2, 3, 0]]))
            # orix's hexagonal/trigonal groups are set up with a along x, diffractom's (ImageD11's) frame has a* along x:
            # if sym = Rz(phi) G_orix Rz(phi)^T, the orix samples U_o (covering with G_orix) map to U_o Rz(phi)^T
            return np.ascontiguousarray((q * C.inv()).as_quat())
        raise ValueError("the point group is not orix's group in any rotated setting; use method='random'")
    if method == "random":
        n = int(3 * 8 * np.pi ** 2 / spacing ** 3 / len(sym))
        q = to_fundamental_zone(Rotation.random(n, random_state=seed).as_quat(), sym)
        return q[thin(q, 0.7 * spacing, sym)]
    raise ValueError(f"unknown method {method!r}")


def _frame_rotation(orix_group, sym: Rotation) -> Rotation:
    """C with sym = C G_orix C^T: a rotation of the cube group combined with a step of 15 deg about z (orix sets its
    hexagonal/trigonal groups up with a along x, its monoclinic ones with the 2-fold along z; diffractom's (ImageD11's)
    frame has a* along x and, for b-unique monoclinic cells, the 2-fold along y). The identity if the groups agree."""
    g = Rotation.from_quat(np.asarray(orix_group.data)[:, [1, 2, 3, 0]]).as_matrix()
    ours = {tuple(np.round(m, 6).ravel()) for m in sym.as_matrix()}
    for c in Rotation.create_group("O"):
        for phi in np.arange(0, 90, 15):
            C = c * Rotation.from_euler("z", phi, degrees=True)
            Cm = C.as_matrix()
            if {tuple(np.round(Cm @ m @ Cm.T, 6).ravel()) for m in g} == ours:
                return C
    raise ValueError("the point group is not orix's group in any rotated setting; use method='random'")


def _orix_groups(order):
    """orix's proper point groups with this many rotations (1; 2; 3; 222, 4; 32, 6; 422; 622, 23; 432)."""
    from orix.quaternion import symmetry as S
    groups = {1: [S.C1], 2: [S.C2], 3: [S.C3], 4: [S.D2, S.C4], 6: [S.D3, S.C6], 8: [S.D4], 12: [S.D6, S.T], 24: [S.O]}
    if order not in groups:
        raise ValueError(f"no cubochoric sampling for a point group of order {order}; use method='random'")
    return groups[order]


# --------------------------------------------------------------------------- the bulk problem

def bulk_data(data):
    """The data summed over translations: (N_Omega, My, N_eta, N_rings) -> (N_Omega, 1, N_eta, N_rings)."""
    return np.ascontiguousarray(np.asarray(data, dtype=np.float32).sum(axis=1, keepdims=True))


def _bulk_problem(cfg, material, data, weights):
    """Bulk data (N_Omega, 1, N_eta, N_rings) from data of either shape (4D or the flat (N_Omega, My, N_seg)) and
    the weights as (N_eta, N_rings) (from one per segment, in any shape, or one per ring), or None. After
    use_flat_data() both come in the operators' flat layout: (N_Omega, 1, N_seg) and (N_seg,)."""
    b = bulk_data(data)
    n_eta = len(resolve_cfg(with_material_wavelength(cfg, material), warn=False).eta_angles)
    if b[0, 0].size % n_eta:
        raise ValueError(f"data with {b[0, 0].size} values per rotation angle and translation do not fit "
                         f"{n_eta} eta bins")
    n_rings = b[0, 0].size // n_eta
    shape = data_shape_of(b.shape[0], 1, n_eta, n_rings)
    b = b.reshape(shape)
    if weights is None:
        return b, None
    w = np.asarray(weights, np.float32)
    if w.size == n_eta * n_rings:
        w = w.reshape(n_eta, n_rings)
    elif w.shape == (n_rings,):
        w = np.broadcast_to(w, (n_eta, n_rings))
    else:
        raise ValueError(f"weights for the bulk ODF: one per segment ({n_eta}, {n_rings}) or one per ring "
                         f"({n_rings},); got shape {w.shape}")
    return b, np.ascontiguousarray(w.reshape(shape[2:]))


def bin_rotations(cfg, data, k, material=None):
    """
    Coarser rotation bins: the mean of k consecutive rotation bins of the data, and the cfg of the coarse bins.

    data: (N_Omega, ...), any trailing shape (the TT data, flat or 4D, or the bulk data). Coarse bin j is the mean of
    the data bins jk ... jk + k - 1; when N_Omega is not a multiple of k, the last coarse bin is the mean of the
    N_Omega % k bins left (kept: no data are dropped). The cfg of the coarse bins has rotation_motion "continuous",
    rotation_angles = their centers and rotation_bin_width = their widths: a coarse bin covers the rotation from the
    start of its first data bin to the end of its last, so the operators' bin average models the mean of the data. A
    step-scan bin counts as one step of rotation around its angle (the mean of k steps ~ the average over k steps).
    A cfg with the keys of diffractom <= 0.3 is converted (upgrade_cfg); material: its wavelength if the cfg has none.
    k = 1 returns the cfg and data as they are.

    Returns (cfg, data, n): the coarse cfg, the coarse data (float32) and n (N_coarse,), the number of data bins in
    each coarse bin. Means of photon counts with gain g (data units per photon) have the gain g / n.
    """
    k = int(k)
    d = np.asarray(data)
    if k == 1:
        return dict(cfg), np.ascontiguousarray(d, dtype=np.float32), np.ones(d.shape[0], np.int64)
    c = with_material_wavelength(cfg, material) if material is not None else cfg
    if uses_old_keys(c):
        c = upgrade_cfg(c)
    scan = resolve_cfg(c, warn=False)
    a = np.asarray(scan.angles, np.float64)
    N = len(a)
    if d.shape[0] != N:
        raise ValueError(f"data with {d.shape[0]} rotation bins for a cfg with {N}")
    if not 1 <= k <= N:
        raise ValueError(f"rotation binning: k from 1 to N_Omega ({N}), not {k}")
    if scan.rotation_motion == "step":
        w = np.abs(np.gradient(a))
    else:
        w = np.asarray(scan.rotation_widths, np.float64)
    starts = np.arange(0, N, k)
    n = np.diff(np.append(starts, N))
    lo = np.minimum.reduceat(a - w / 2, starts)
    hi = np.maximum.reduceat(a + w / 2, starts)
    out = {key: v for key, v in c.items() if key not in ("rotation_angles", "rotation_bin_width", "rotation_motion")}
    out.update(rotation_angles=(lo + hi) / 2, rotation_bin_width=hi - lo, rotation_motion="continuous")
    shape = (-1,) + (1,) * (d.ndim - 1)
    mean = np.add.reduceat(d.astype(np.float32, copy=False), starts, axis=0) / n.reshape(shape).astype(np.float32)
    return out, np.ascontiguousarray(mean, dtype=np.float32), n


AUTO_BINNING_MAX_WIDTH = np.deg2rad(10.0)  # rotation_binning="auto" averages at most this rotation into one bin


def _smallest_fitting_k(fits, k_max):
    """The smallest k in 1 ... k_max with fits(k) (assumed monotone: doubling, then bisection); k_max if none fits."""
    if k_max <= 1 or fits(1):
        return 1
    lo, k = 1, 2                          # lo: the largest k known not to fit
    while True:
        k = min(k, k_max)
        if fits(k):
            break
        if k == k_max:
            return k_max
        lo, k = k, 2 * k
    hi = k
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(mid):
            hi = mid
        else:
            lo = mid
    return hi


def _auto_rotation_binning(problem, material, q, sigma, max_gb, ctx, queue, n_probe=512, verbose=0, budget_gb=None):
    """rotation_binning="auto" for one ODF level: the smallest k whose bulk PF matrix is stored whole as a sparse
    matrix (both CSR copies within the operator's sparse budget, fill fraction <= 30 %), at most
    AUTO_BINNING_MAX_WIDTH of rotation per bin. The size is estimated from a fixed sample of n_probe orientations
    (an operator in pf_mode "generated": nothing stored). problem(k) -> (cfg, data, ...) of binning k; budget_gb:
    instead of the operator's default sparse budget. Returns (k, ctx, queue)."""
    cfg = problem(1)[0]
    scan = resolve_cfg(upgrade_cfg(with_material_wavelength(cfg, material)), warn=False)
    a = np.asarray(scan.angles, np.float64)
    w = np.abs(np.gradient(a)) if scan.rotation_motion == "step" else np.asarray(scan.rotation_widths)
    k_max = int(np.clip(AUTO_BINNING_MAX_WIDTH // max(float(np.max(w)), 1e-12), 1, len(a)))
    K = len(q)
    sub = q if K <= n_probe else q[np.sort(np.random.default_rng(0).choice(K, n_probe, replace=False))]
    state = {"ctx": ctx, "queue": queue, "budget": None if budget_gb is None else budget_gb * 1024**3}
    memo = {}

    def fits(k):
        if k not in memo:
            probe = bulk_operator(problem(k)[0], material, sub, sigma, max_gb=max_gb, normalized=True,
                                  pf_mode="generated", ctx=state["ctx"], queue=state["queue"])
            state["ctx"], state["queue"] = probe.ctx, probe.queue
            if state["budget"] is None:     # the operator's default sparse budget (free device memory)
                state["budget"] = probe._pf_build["max_gb"] * 1024**3
            R, CP, nb = probe.N_Omega, probe.N_seg, -(-K // 65536)
            need = 12 * probe.sparse_nnz * K / len(sub) + 4 * (R * K + nb) + 4 * nb * (R * CP + 1)
            memo[k] = probe.sparse_fill <= 0.3 and need <= 0.9 * state["budget"]
            probe.free_memory()
            if verbose > 1:
                print(f"  rotation binning {k}: fill {100 * probe.sparse_fill:.2f} %, PF ~{need / 1024**3:.2f} GB "
                      f"of {state['budget'] / 1024**3:.2f} GB", flush=True)
        return memo[k]

    # kernels too wide for the PF generator (bulk_operator's default pf_cutoff_sigma 4): no binning
    if not SparsePFGenerator.usable(SimpleNamespace(pf_cutoff_sigma=4.0, sigma_cpu=np.array([sigma]))):
        return 1, ctx, queue
    return _smallest_fitting_k(fits, k_max), state["ctx"], state["queue"]


@renamed_degree_keywords(sigma_deg="sigma")
def bulk_operator(cfg, material, orientations, sigma, max_gb=4.0, sparse_batch_max=65536, **kwargs):
    """The texture operator on one pixel and one translation (bulk data = PF @ w) for the given
    orientations (rotation matrices (K, 3, 3) or quaternions (K, 4)) with kernels of width sigma (radians, the
    standard deviation; scalar or (K,)); kwargs go to
    SinglePhaseForwardOperator (normalized=..., ctx=..., queue=...). With one pixel a batch of
    orientations is tiny, so the sparse batches are made much larger than for TT (sparse_batch_max)."""
    o = np.asarray(orientations)
    mats = Rotation.from_quat(o).as_matrix() if o.shape[-1] == 4 else o
    grid = OrientationSet(mats, check_radians(sigma, "sigma"))
    # one pixel on one detector bin: no centre-of-rotation offset (the sum over translations removes it)
    return SinglePhaseForwardOperator(cfg=single_pixel_cfg(with_material_wavelength(cfg, material)), material=material,
                                      grid=grid,
                                      max_gb=max_gb, sparse_batch_max=sparse_batch_max, **kwargs)


@dataclass
class ODFLevel:
    """One level of the coarse-to-fine ODF: orientations (quaternions), their weights w (the bulk
    coefficients: volume per basis function), the grid spacing and kernel width (radians)."""
    q: np.ndarray
    w: np.ndarray
    spacing: float
    sigma: float
    residual: float = float("nan")  # || w (A x - b) || / || w b || of the bulk fit (reconstruct_odf)
    seconds: float = float("nan")
    objective: list = field(default_factory=list)
    rotation_binning: int = 1  # the data's rotation bins averaged into one bin of this level's fit (reconstruct_odf)

    @property
    def matrices(self):
        return Rotation.from_quat(self.q).as_matrix()

    def support(self, rel=1e-2):
        """Indices of the orientations with weight above rel * max, by decreasing weight."""
        s = np.flatnonzero(self.w > rel * self.w.max())
        return s[np.argsort(-self.w[s], kind="stable")]


def _children(q, spacing, n_sub, sym):
    """A local n_sub^3 lattice of rotation-vector offsets at half the spacing around each orientation
    (n_sub = 4: offsets {-3/4, -1/4, 1/4, 3/4} spacing, the parent's cell and half of each neighbour;
    n_sub = 2: {-1/4, 1/4} spacing), mapped into the fundamental zone. Row p * n_sub^3 + o: parent p."""
    h = float(spacing)
    t = (np.arange(n_sub) - (n_sub - 1) / 2) * h / 2
    off = Rotation.from_rotvec(np.stack(np.meshgrid(t, t, t, indexing="ij"), -1).reshape(-1, 3))
    R = Rotation.from_quat(q)
    kids = np.stack([(R * o).as_quat() for o in off], axis=1).reshape(-1, 4)
    return to_fundamental_zone(kids, sym)


@renamed_degree_keywords(spacing_deg="spacing")
def refine_orientations(q, w, spacing, symmetry, keep_rel=1e-3, keep_mass=None, n_sub=4,
                        exact_thinning_max=1_000_000, verbose=0):
    """The orientations of the next level of a coarse-to-fine ODF, from the orientations q (quaternions (N, 4)) of a
    level with grid spacing `spacing` (radians) and their fitted weights w (N,).

    Kept: the orientations with weight above keep_rel x max, and of those (by decreasing weight) the strongest that
    hold the fraction keep_mass of the weight (None: all). Around every kept orientation: a local n_sub^3 lattice of
    rotation-vector offsets (n_sub = 4: {-3/4, -1/4, 1/4, 3/4} x spacing / 2, the parent's cell and half of each
    neighbour's), mapped into the fundamental zone and thinned greedily to 0.7 x the new spacing, children of the
    strongest parents first (exactly, with symmetry, up to exact_thinning_max children; beyond that by cell
    hashing, thin_cells with cells of 0.8 x the new spacing). Returns the quaternions of the next level (spacing
    spacing / 2)."""
    check_radians(spacing, "spacing")
    sym = symmetry_rotations(symmetry)
    w = np.asarray(w).ravel()
    keep = np.flatnonzero(w > keep_rel * w.max())
    keep = keep[np.argsort(-w[keep], kind="stable")]  # by decreasing weight
    if keep_mass is not None:
        cum = np.cumsum(w[keep], dtype=np.float64)
        keep = keep[:int(np.searchsorted(cum, keep_mass * w.sum())) + 1]
    h = float(spacing)
    kids = _children(np.asarray(q)[keep], h, n_sub, sym)
    # rows are parent-major: strong parents' children first
    sel = thin(kids, 0.7 * h / 2, sym) if len(kids) <= exact_thinning_max else thin_cells(kids, 0.8 * h / 2)
    if verbose:
        print(f"  {len(keep)} orientations above {keep_rel:g} x max ({w[keep].sum() / w.sum():.4f} "
              f"of the weight) -> {len(keep) * n_sub ** 3} children -> {len(sel)} after thinning", flush=True)
    return kids[sel]


@renamed_degree_keywords(spacing_deg="spacing")
def reconstruct_odf(cfg, material, data, weights=None, spacing=np.deg2rad(4.0), levels=5, sigma_factor=0.6,
                    niter=200, niter_first=50, keep_rel=1e-3, n_sub=4, grid_method="cubochoric",
                    huber_delta=1e30, max_gb=4.0, normalized=True, ctx=None, queue=None, verbose=1,
                    niter_between=None, keep_mass=None, exact_thinning_max=1_000_000, callback=None, fit=None,
                    rotation_binning=None):
    """
    Coarse-to-fine ODF from the data summed over translations.

    Level 0: a uniform grid of the fundamental zone at `spacing` (radians; uniform_fundamental_zone); every
    further level halves the spacing around the orientations whose weight exceeds keep_rel * max
    (children of the strongest parents first, thinned to 0.7 x the new spacing). Each level is a
    nonnegative FISTA fit (least squares with the default huber_delta) of the bulk data with kernels
    of width sigma_factor x spacing; the first level runs niter_first iterations (it only has to
    locate the support), the last niter, the ones between niter_between (default niter).

    Broad ODFs (deformed samples): keep_mass (e.g. 0.99) refines only around the strongest
    orientations holding that fraction of the weight (and above keep_rel x max); children are thinned
    exactly (with symmetry) up to exact_thinning_max of them, beyond that by cell hashing (thin_cells,
    cell 0.8 x the new spacing): refine_orientations. callback(level_index, ODFLevel) is called after every level.

    rotation_binning: None (default: the data's rotation bins), an int k: every level fits the mean of k
    consecutive rotation bins (bin_rotations: coarse bins of k x the rotation, a partial last bin kept), or "auto":
    per level the smallest k whose PF matrix is stored whole as a sparse matrix in the GPU memory the operator
    may use (estimated from 512 of the level's orientations; at most 10 degrees of rotation per bin; k depends on
    the free GPU memory: give an int for results that do not). The PF matrix shrinks about k-fold when the bins
    are narrower than the kernels; the ODF only selects a basis, which is then fitted on the full data. Each
    ODFLevel records its k (rotation_binning); residuals are relative to the binned data.

    fit: another fit of a level instead of the nonnegative least squares: fit(op, b, weights, niter) -> the
    weights w (NumPy, op.coeff_shape or flat), with op the level's bulk operator (bulk_operator), b the bulk data
    (N_Omega, 1, N_eta, N_rings) and weights (N_eta, N_rings) or None; e.g. FISTA(op, Poisson(b, gain=gain, weights=weights),
    support=None).run(niter). With rotation_binning, b holds means of op.rotation_bin_counts (N_Omega',) data bins:
    a Poisson gain g becomes g / op.rotation_bin_counts[:, None, None, None]. The same loop written out with these
    pieces (uniform_fundamental_zone, bulk_operator, a solver, refine_orientations) is in examples/al1050_odf_basis.

    data: (N_Omega, My, N_eta, N_rings) as for SinglePhaseForwardOperator (or already summed, My = 1);
    weights: one per segment, as the losses' weights. Returns a list of ODFLevel, coarse to fine.
    """
    sym = symmetry_rotations(material)
    b, wseg = _bulk_problem(cfg, material, data, weights)
    wb = b[:, 0] * (1.0 if wseg is None else wseg)
    bnorm = float(np.linalg.norm(wb))
    problems = {1: (cfg, b, bnorm, np.ones(b.shape[0], np.int64))}  # binning k -> cfg, bulk data, its norm, counts

    def problem(k):
        if k not in problems:
            cfg_k, b_k, n_k = bin_rotations(cfg, problems[1][1], k, material)  # (b is the last level's data)
            problems[k] = (cfg_k, b_k, float(np.linalg.norm(b_k[:, 0] * (1.0 if wseg is None else wseg))), n_k)
        return problems[k]

    if rotation_binning is not None and not (isinstance(rotation_binning, str) and rotation_binning == "auto"):
        if isinstance(rotation_binning, str) or int(rotation_binning) != rotation_binning \
                or not 1 <= int(rotation_binning) <= b.shape[0]:
            raise ValueError(f"rotation_binning: None, 'auto' or an int from 1 to N_Omega ({b.shape[0]}), "
                             f"not {rotation_binning!r}")
    q = uniform_fundamental_zone(spacing, sym, method=grid_method)
    h = float(spacing)
    out = []
    for lev in range(levels):
        sigma = sigma_factor * h
        t0 = time.perf_counter()
        if rotation_binning is None:
            k = 1
        elif isinstance(rotation_binning, str):
            k, ctx, queue = _auto_rotation_binning(problem, material, q, sigma, max_gb, ctx, queue, verbose=verbose)
        else:
            k = int(rotation_binning)
        cfg_l, b, bnorm, counts = problem(k)
        op = bulk_operator(cfg_l, material, q, sigma, max_gb=max_gb, normalized=normalized, ctx=ctx, queue=queue)
        if rotation_binning is not None:
            op.rotation_bin_counts = counts
        ctx, queue = op.ctx, op.queue
        n_it = niter_first if lev == 0 else niter if lev == levels - 1 or niter_between is None else niter_between
        if fit is None:
            L = 1.1 * estimate_L_power_streamed(op, niter=6, seed=0, verbose=0)
            solver = FISTAHuber(op, prox_kind="nonneg", L=L, huber_delta=huber_delta)
            # the coefficients (K floats) and the bulk data are small: both stay on the GPU
            x = clarray.zeros(queue, op.coeff_shape, np.float32)
            solver.run(x, clarray.to_device(queue, b), niter=n_it,
                       weights=None if wseg is None else clarray.to_device(queue, wseg))
            x = x.get()
            objective = [s["f"] for s in solver.iter_stats]
        else:
            x = np.asarray(fit(op, b, wseg, n_it), dtype=np.float32).reshape(op.coeff_shape)
            objective = []
        r = op.direct(x)[:, 0] - b[:, 0]
        if wseg is not None:
            r *= wseg
        level = ODFLevel(q=q, w=x.ravel().copy(), spacing=h, sigma=sigma,
                         residual=float(np.linalg.norm(r)) / bnorm, seconds=time.perf_counter() - t0,
                         objective=objective, rotation_binning=k)
        op.free_memory()
        out.append(level)
        if callback is not None:
            callback(lev, level)
        if verbose:
            print(f"ODF level {lev}: spacing {np.degrees(h):.3f} deg, sigma {np.degrees(sigma):.3f} deg, K {len(q)}, "
                  f"PF {op.pf_mode}, " + (f"{op.N_Omega} rotation bins (mean of {k}), " if rotation_binning else "") +
                  f"{level.seconds:.0f} s, relative residual {level.residual:.4f}", flush=True)
        if lev == levels - 1:
            break
        q = refine_orientations(q, level.w, h, sym, keep_rel=keep_rel, keep_mass=keep_mass, n_sub=n_sub,
                                exact_thinning_max=exact_thinning_max, verbose=verbose)
        h /= 2
    return out


@renamed_degree_keywords(spacing_deg="spacing")
def reconstruct_odf_phases(cfg, phases, data, weights=None, spacing=np.deg2rad(4.0), levels=4, sigma_factor=0.6,
                           niter=200, niter_first=60, keep_rel=1e-3, keep_mass=None, n_sub=4,
                           grid_method="cubochoric", huber_delta=np.inf, max_gb=4.0, normalized=False,
                           exact_thinning_max=1_000_000, verbose=1, **op_kwargs):
    """
    Coarse-to-fine bulk ODFs of several phases fitted together (data summed over translations), for
    data whose channels hold reflections of several phases (integration windows; operator option
    ``rings``). phases: list of dicts with "material", "rings" (as SinglePhaseForwardOperator) and either
    "orientations" (a fixed basis, (K, 3, 3), refitted at every level; "sigma" its kernel width, radians) or
    nothing (a free phase: uniform grid of its fundamental zone at `spacing` (radians), refined level by level
    around its supported orientations as reconstruct_odf). The phases' predictions add up (FISTASum);
    normalized=False (structure-factor intensities) puts the phases on one scale, so the coefficients
    are volumes. Returns per phase a list of ODFLevel (fixed phases: one per level, same q).
    """
    from .optimization.fista_sum import FISTASum, estimate_L_sum
    b, wseg = _bulk_problem(cfg, phases[0]["material"], data, weights)
    wb = b[:, 0] * (1.0 if wseg is None else wseg)
    bnorm = float(np.linalg.norm(wb))
    syms = [symmetry_rotations(ph["material"]) for ph in phases]
    qs, fixed = [], []
    for ph, sym in zip(phases, syms):
        if ph.get("orientations") is not None:
            qs.append(Rotation.from_matrix(np.asarray(ph["orientations"])).as_quat())
            fixed.append(True)
        else:
            qs.append(uniform_fundamental_zone(spacing, sym, method=grid_method))
            fixed.append(False)
    out = [[] for _ in phases]
    check_radians(spacing, "spacing")
    for ph in phases:
        if "sigma_deg" in ph:
            raise TypeError("reconstruct_odf_phases: the phase key sigma_deg was replaced by sigma (radians) in "
                            "diffractom 0.4")
    h = float(spacing)
    for lev in range(levels):
        t0 = time.perf_counter()
        sig = [ph.get("sigma", sigma_factor * h) if fx else sigma_factor * h for ph, fx in zip(phases, fixed)]
        ops = [bulk_operator(cfg, ph["material"], q, sg, max_gb=max_gb, normalized=normalized, rings=ph["rings"],
                             **op_kwargs) for ph, q, sg in zip(phases, qs, sig)]
        L = 1.1 * estimate_L_sum(ops, niter=8, weights=wseg)
        solver = FISTASum(ops, L=L, huber_delta=huber_delta, support=None)
        n_it = niter_first if lev == 0 else niter
        xs = solver.run([np.zeros(op.coeff_shape, np.float32) for op in ops], b, niter=n_it, weights=wseg, verbose=0)
        r = solver.direct(xs)[:, 0] - b[:, 0]
        if wseg is not None:
            r *= wseg
        res = float(np.linalg.norm(r)) / bnorm
        for p, (q, x) in enumerate(zip(qs, xs)):
            out[p].append(ODFLevel(q=q, w=x.ravel().copy(), spacing=h, sigma=sig[p], residual=res,
                                   seconds=time.perf_counter() - t0, objective=[f for _, f in solver.history]))
        if verbose:
            print(f"level {lev}: spacing {np.degrees(h):.3f} deg, K per phase {[len(q) for q in qs]}, residual {res:.4f}, "
                  f"weight per phase {[float(x.sum()) for x in xs]}, {time.perf_counter() - t0:.0f} s", flush=True)
        for op in ops:
            op.free_memory()
        if lev == levels - 1:
            break
        for p, sym in enumerate(syms):
            if fixed[p]:
                continue
            level = out[p][-1]
            keep = level.support(keep_rel)
            if keep_mass is not None:
                cum = np.cumsum(level.w[keep], dtype=np.float64)
                keep = keep[:int(np.searchsorted(cum, keep_mass * level.w.sum())) + 1]
            kids = _children(qs[p][keep], h, n_sub, sym)
            sel = thin(kids, 0.7 * h / 2, sym) if len(kids) <= exact_thinning_max else thin_cells(kids, 0.8 * h / 2)
            if verbose:
                print(f"  phase {p}: {len(keep)} orientations kept -> {len(sel)} children", flush=True)
            qs[p] = kids[sel]
        h /= 2
    return out


# --------------------------------------------------------------------------- the TT basis

@renamed_degree_keywords(min_distance_deg="min_distance")
def basis_from_odf(level: ODFLevel, symmetry, rel=1e-2, min_distance=np.deg2rad(0.2)):
    """The support of an ODF level (weight above rel * max), thinned to min_distance (radians) in order of
    decreasing weight: rotation matrices (K, 3, 3)."""
    s = level.support(rel)
    keep = s[thin(level.q[s], min_distance, symmetry_rotations(symmetry))]
    return Rotation.from_quat(level.q[keep]).as_matrix()


@renamed_degree_keywords(min_distance_deg="min_distance")
def sample_from_odf(level: ODFLevel, symmetry, n, min_distance=np.deg2rad(0.2), alpha=1.0, seed=0):
    """n orientations drawn from the ODF level (probability ~ w^alpha; alpha < 1 favours weak
    components), each jittered by a Gaussian of the level's kernel width, thinned to min_distance (radians):
    rotation matrices (K <= n, 3, 3)."""
    sym = symmetry_rotations(symmetry)
    rng = np.random.default_rng(seed)
    p = np.maximum(level.w, 0.0) ** alpha
    idx = rng.choice(len(level.q), n, p=p / p.sum())
    jitter = Rotation.from_rotvec(rng.normal(scale=level.sigma, size=(n, 3)))
    q = to_fundamental_zone((Rotation.from_quat(level.q[idx]) * jitter).as_quat(), sym)
    return Rotation.from_quat(q[thin(q, min_distance, sym)]).as_matrix()


_RENAMED = {"nearest_misorientation_deg": "nearest_misorientation (radians)", "chord_to_deg": "chord_to_angle (radians)"}


def __getattr__(name):
    if name in _RENAMED:
        raise AttributeError(f"diffractom.odf_basis.{name} was renamed in diffractom 0.4: {_RENAMED[name]}")
    raise AttributeError(f"module 'diffractom.odf_basis' has no attribute {name!r}")
