"""OrientationSet: the orientations of an orientation basis, as arrays.

K rotation matrices U_k (crystal -> sample frame) and the kernel width sigma_k (radians) of every basis function;
the operators take one as ``grid``.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from ..crystallography import point_groups
from .angles import check_radians, renamed_degree_keywords


class OrientationSet:
    """K orientations (rotation matrices, (K, 3, 3) float64) with kernel widths sigma (K,) in radians.

    OrientationSet(matrices, sigma) keeps the matrices as given. The constructors from_rotations, from_matrices and
    random_fundamental_zone go through scipy Rotations (quaternions), which also makes the matrices orthonormal.
    ``symmetry``: the crystal system the orientations belong to (informational; prune and plot_stereographic take it
    as their default).
    """

    def __init__(self, matrices, sigma, symmetry: str | None = None):
        m = np.asarray(matrices, dtype=np.float64)
        if m.ndim != 3 or m.shape[1:] != (3, 3):
            raise ValueError(f"matrices must have shape (K, 3, 3), not {m.shape}")
        self.matrices = m
        self.sigmas = np.broadcast_to(np.asarray(check_radians(sigma, "sigma"), dtype=np.float64), (len(m),)).copy()
        self.symmetry = symmetry
        if symmetry is not None:
            point_groups.for_crystal_system(symmetry)
        self._rotations = None  # the scipy Rotation the set was built from (keeps its quaternions exactly)

    # ---------------- constructors ----------------
    @classmethod
    def from_rotations(cls, rotations: Rotation, sigma, symmetry: str | None = None) -> "OrientationSet":
        """From scipy Rotations (one or several)."""
        if rotations.single:
            rotations = Rotation.concatenate([rotations])
        s = cls(rotations.as_matrix(), sigma, symmetry)
        s._rotations = rotations
        return s

    @classmethod
    def from_matrices(cls, matrices, sigma, symmetry: str | None = None) -> "OrientationSet":
        """From (K, 3, 3) matrices, orthonormalized through quaternions (scipy Rotation.from_matrix)."""
        m = np.asarray(matrices)
        if m.ndim != 3 or m.shape[1:] != (3, 3):
            raise ValueError(f"matrices must have shape (K, 3, 3), not {m.shape}")
        return cls.from_rotations(Rotation.from_matrix(m), sigma, symmetry)

    @classmethod
    @renamed_degree_keywords(resolution_deg="resolution")
    def uniform(cls, resolution: float, symmetry: str, sigma) -> "OrientationSet":
        """A uniform grid of the fundamental zone of the crystal system's point group: the cubochoric sampling
        (Rosca et al. 2014, through orix.sampling.get_sample_fundamental; needs orix). resolution (radians): every
        orientation lies within about this angle of a grid point; neighbors are about 0.7 resolution apart. The
        number of orientations grows as resolution**-3 (cubic: 30 443 at np.deg2rad(3), 100 347 at np.deg2rad(2)).
        sigma: the kernel width (radians), one value or one per orientation."""
        from ..odf_basis import uniform_fundamental_zone
        check_radians(sigma, "sigma")
        q = uniform_fundamental_zone(resolution, symmetry, method="cubochoric")
        return cls.from_rotations(Rotation.from_quat(q), sigma, symmetry)

    @classmethod
    def random_fundamental_zone(cls, n: int, symmetry: str, sigma, seed=None) -> "OrientationSet":
        """n uniformly random orientations, each mapped into the fundamental zone of the crystal system's point group
        (the symmetry equivalent U S closest to the identity); sigma: the kernel width (radians). seed: an int or numpy
        RandomState (None: numpy's global random state, as np.random.seed sets it)."""
        check_radians(sigma, "sigma")
        pg = point_groups.matrices(symmetry)
        R = Rotation.random(n, random_state=seed).as_matrix()
        products = np.einsum('nij,gjk->ngik', R, pg)              # (n, G, 3, 3)
        best = np.argmax(np.einsum('ngii->ng', products), axis=1)  # largest trace: closest to the identity
        return cls.from_matrices(products[np.arange(n), best], sigma, symmetry)

    # ---------------- access ----------------
    def __len__(self) -> int:
        return len(self.matrices)

    def __repr__(self) -> str:
        s = np.unique(self.sigmas)
        width = f"sigma {np.rad2deg(s[0]):.3g} deg" if len(s) == 1 else f"sigma {np.rad2deg(s.min()):.3g}-" \
                                                                         f"{np.rad2deg(s.max()):.3g} deg"
        return f"OrientationSet({len(self)} orientations, {width}{', ' + self.symmetry if self.symmetry else ''})"

    @property
    def rotations(self) -> Rotation:
        """The orientations as one scipy Rotation (of len(self) rotations)."""
        if self._rotations is None:
            self._rotations = Rotation.from_matrix(self.matrices)
        return self._rotations

    def subset(self, index) -> "OrientationSet":
        """The orientations at index (indices or a boolean mask), in that order."""
        idx = np.arange(len(self))[index]
        s = OrientationSet(self.matrices[idx], self.sigmas[idx], self.symmetry)
        if self._rotations is not None:
            s._rotations = self._rotations[idx] if len(idx) else None
        return s

    def with_sigma(self, sigma) -> "OrientationSet":
        """The same orientations with other kernel widths."""
        s = OrientationSet(self.matrices, sigma, self.symmetry)
        s._rotations = self._rotations
        return s

    # ---------------- operations ----------------
    @renamed_degree_keywords(theta_deg="theta")
    def prune(self, theta: float, target: int | None = None, symmetry: str | None = "default") -> "OrientationSet":
        """Greedy thinning (in order): keep an orientation unless it lies within theta (radians) of one already kept;
        stop once ``target`` are kept. Returns the kept orientations.

        symmetry: distances as misorientations under this crystal system's symmetry (R and R S are the same
        orientation), so equivalents across the fundamental-zone boundary count as close too. Default: the set's own
        symmetry. None: plain rotation distances (q and -q are not merged then).
        """
        if symmetry == "default":
            symmetry = self.symmetry
        N = len(self)
        if N == 0:
            return self.subset(np.zeros(0, int))
        rot = self.rotations
        q = rot.as_quat()
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        if symmetry is not None:
            q_full = np.concatenate([(rot * g).as_quat() for g in point_groups.for_crystal_system(symmetry)])
        else:
            q_full = q
        q_full = np.vstack([q_full, -q_full])
        radius = 2.0 * np.sin(check_radians(theta, "theta") / 4.0)     # quaternion distance of a misorientation theta
        kd = KDTree(q_full)
        # symmetry None: neighbors mark their row of q_full (an antipodal copy marks row j + N, never visited);
        # with a symmetry every equivalent marks its orientation (row j -> j % N)
        used = np.zeros(N if symmetry is not None else 2 * N, dtype=bool)
        keep = np.zeros(N, dtype=bool)
        kept = 0
        for i in range(N):
            if used[i]:
                continue
            keep[i] = True
            kept += 1
            nbrs = np.asarray(kd.query_ball_point(q[i], r=radius), dtype=np.int64)
            used[nbrs % N if symmetry is not None else nbrs] = True
            if target is not None and kept >= target:
                break
        return self.subset(keep)

    def plot_stereographic(self, direction=None, symmetry: str | None = "default", ax=None, **scatter_kw):
        """Inverse pole figure: the crystal directions U_k^T d of the sample direction d (default z), on the upper
        hemisphere, stereographic projection. With a symmetry (default: the set's) every orientation is expanded by
        the point group. Returns the matplotlib Axes."""
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle

        if symmetry == "default":
            symmetry = self.symmetry
        d = np.array([0.0, 0.0, 1.0]) if direction is None else np.asarray(direction, dtype=float)
        d = d / np.linalg.norm(d)
        mats = self.rotations.as_matrix()
        if symmetry is not None:
            mats = np.einsum('gij,kjl->kgil', point_groups.matrices(symmetry), mats).reshape(-1, 3, 3)
        dirs = mats.transpose(0, 2, 1) @ d
        dirs[dirs[:, 2] < 0] *= -1
        denom = np.maximum(1.0 + dirs[:, 2], 1e-12)
        created = ax is None
        if created:
            _, ax = plt.subplots(figsize=(6, 6))
        kw = dict(s=4, alpha=0.6, edgecolors="none")
        kw.update(scatter_kw)
        ax.scatter(dirs[:, 0] / denom, dirs[:, 1] / denom, **kw)
        ax.add_patch(Circle((0, 0), 1.0, fill=False, color="k", lw=0.8))
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect("equal")
        ax.axis("off")
        if created:
            label = {(1, 0, 0): "X", (0, 1, 0): "Y", (0, 0, 1): "Z"}.get(tuple(np.round(d, 12)), str(d))
            ax.set_title(f"IPF {label} (n={len(self)}{f', {symmetry}' if symmetry else ''})")
        return ax
