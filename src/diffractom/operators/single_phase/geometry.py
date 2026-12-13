"""Geometry of SinglePhaseForwardOperator: probed directions, material and orientation arrays on the GPU, pole axes, window parallax."""
import numpy as np
from scipy.spatial.transform import Rotation as R
import pyopencl as cl
import pyopencl.array as clarray

from ...crystallography.intensity import reflection_intensities, ring_intensities
from ...utils.support import fov_support_mask


def _rotate_axes(rot, axes, block=2000):
    """einsum("kij,aj->kai", rot, axes), on blocks of orientations in a thread pool (numpy releases the GIL)."""
    rot = np.asarray(rot, dtype=np.float64)
    K = len(rot)
    if K <= block:
        return np.einsum("kij,aj->kai", rot, axes)
    import os
    from concurrent.futures import ThreadPoolExecutor
    out = np.empty((K, len(axes), 3), dtype=np.result_type(rot, axes))
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:
        n = os.cpu_count() or 1
    def run(lo):
        out[lo:lo + block] = np.einsum("kij,aj->kai", rot[lo:lo + block], axes)
    with ThreadPoolExecutor(max(1, min(8, n))) as ex:
        list(ex.map(run, range(0, K, block)))
    return out


COORDS_STORED_MAX_GB = 1.0   # coords_storage "auto": the probed directions of every node stored up to this size,
                             # above it factored (rotation per omega node x direction per eta node and ring)


class GeometryMixin:
    """Methods of SinglePhaseForwardOperator (see there for the attributes they use)."""

    coords_storage = "auto"      # "auto", "stored" or "factored" (see coords_options)

    def _coords_sizes(self):
        n_rs = int(self.N_Omega) * int(self.N_Omega_subdivisions)
        n_dir = int(self.N_eta) * int(self.N_eta_subdivisions) * (1 if self.reflection_two_theta else int(self.N_peaks))
        return n_rs, n_dir

    @property
    def coords_factored(self):
        """True when the kernels form each node's probed direction as R(omega node) d(eta node, ring) from two small
        tables instead of reading it from a stored (omega node, eta node, ring) table: coords_storage "factored", or
        "auto" with the stored table above COORDS_STORED_MAX_GB (a refinement's finer quadrature at fine binning:
        3.4 GB on ID11 alumina at 0.5 x 0.25 deg). The same directions up to float32 rounding (the stored table is
        computed in float64)."""
        mode = getattr(self, "coords_storage", "auto")
        if mode not in ("auto", "stored", "factored"):
            raise ValueError("coords_storage must be 'auto', 'stored' or 'factored'")
        n_rs, n_dir = self._coords_sizes()
        key = (mode, n_rs, n_dir)
        if getattr(self, "_coords_key", None) != key:      # decided once per quadrature (kernels built with it)
            self._coords_key = key
            self._coords_fact = mode == "factored" or (
                mode == "auto" and 12 * n_rs * n_dir > COORDS_STORED_MAX_GB * 1024 ** 3)
        return self._coords_fact

    @property
    def coords_options(self):
        """Compile options of the PF kernels for the probed directions (empty: the stored table)."""
        if not self.coords_factored:
            return []
        return ["-DCOORDS_FACTORED", f"-DCOORDS_ROT_OFF={3 * self._coords_sizes()[1]}L"]

    def _store_factored(self, Rmats, dirs):
        """coords_gpu = [directions (n_dir, 3) | rotations (n_rs, 3, 3)] in float32 (COORDS_FACTORED)."""
        n_rs, n_dir = self._coords_sizes()
        d = np.asarray(dirs, np.float32).reshape(-1)
        assert d.size == 3 * n_dir and len(Rmats) == n_rs
        self.coords_cpu = np.concatenate([d, np.asarray(Rmats, np.float32).reshape(-1)])
        self.coords_gpu = clarray.to_device(self.queue, self.coords_cpu)

    def support_mask(self):
        """(Ny, Nx) bool mask of the pixels inside the field of view at every projection angle."""
        return fov_support_mask(self.Nx, self.Ny, self.My, angles=self.angles, image_width=self.image_width,
                                detector_width=self.My, detector_shift=self.cor_offset)

    def detector_coordinates(self):
        """Compute probed unit-sphere coordinates for all (omega, eta, peak) combinations.

        Coords shape: (N_Omega, N_Omega_subdivisions, N_eta, N_eta_subdivisions, N_peaks, 3)
        """
        wavelength_A = self.scan.wavelength_two_theta or self.wavelength
        self.two_theta_peaks = 2.0 * np.arcsin(
            np.linalg.norm(self.h_cpu, axis=1) / (4.0 * np.pi) * wavelength_A
        ).astype(np.float32)
        if self._ring_two_theta is not None:
            self.two_theta_peaks = self._ring_two_theta.copy()
        elif self._custom_rings:
            # the overlap-weighted mean two-theta of a window's reflections (computed as for one ring)
            h = np.asarray(self.material.h_vecs, dtype=np.float32)
            tth = 2.0 * np.arcsin(np.linalg.norm(h, axis=1) / (4.0 * np.pi) * wavelength_A).astype(np.float32)
            self.two_theta_peaks = np.array([np.average(tth[ix], weights=w) if w.sum() > 0 else tth[ix[0]]
                                             for ix, w in zip(self.ring_reflections, self.ring_overlap)],
                                            dtype=np.float32)

        S_eta = self.N_eta_subdivisions

        # Eta sub-bin centres: (N_eta, S_eta)
        eta_angles_2d = self.eta_angles_subdivided.reshape(self.N_eta, S_eta)

        det_dir_origin = self.eta_0_direction
        det_dir_pos90 = self.eta_90_direction
        p_direction_0 = self.beam_direction
        k0 = self.rotation_axis

        N_fine_omega = self.N_Omega * self.N_Omega_subdivisions
        Rmats = R.from_rotvec(self.angles_subdivided[:, None] * k0).as_matrix()

        if self.reflection_two_theta:
            # stored once for all channels: u(omega, eta) (the in-plane part) and w(omega) (the rotated p0); the kernels
            # form v = cos(theta) u - sin(theta) w with the Bragg angle of each pole axis
            dirs_zero = (np.cos(eta_angles_2d)[..., np.newaxis] * det_dir_origin[np.newaxis, np.newaxis, :]
                         + np.sin(eta_angles_2d)[..., np.newaxis] * det_dir_pos90[np.newaxis, np.newaxis, :])
            self.w_cpu = np.asarray(np.einsum('oij,i->oj', Rmats, p_direction_0), dtype=np.float32, order="C")
            self.w_gpu = clarray.to_device(self.queue, self.w_cpu)
            if self.coords_factored:
                self._store_factored(Rmats, dirs_zero)
                return
            self.coords_cpu = np.asarray(np.einsum('oij,esi->oesj', Rmats, dirs_zero).reshape(
                self.N_Omega, self.N_Omega_subdivisions, self.N_eta, S_eta, 3), dtype=np.float32, order="C")
            self.coords_gpu = clarray.to_device(self.queue, self.coords_cpu)
            return

        # (N_Omega, N_Omega_sub, N_eta, S_eta, N_peaks, 3), filled peak by peak in float32 (no float64 stack of all
        # peaks). The rotation as the sum over i of R[o, i, j] d[e, s, i]: in float64 bitwise einsum('oij,esi->oesj')
        # (checked at fine binning, 2026-12-11) and twice as fast
        n_peaks = len(self.two_theta_peaks)
        if self.coords_factored:
            d0 = (np.cos(eta_angles_2d)[..., np.newaxis] * det_dir_origin[np.newaxis, np.newaxis, :]
                  + np.sin(eta_angles_2d)[..., np.newaxis] * det_dir_pos90[np.newaxis, np.newaxis, :])
            dirs = np.stack([d0 * np.cos(tt / 2.0) - np.sin(tt / 2.0) * p_direction_0 for tt in self.two_theta_peaks],
                            axis=2)                                    # (N_eta, S_eta, P, 3)
            self._store_factored(Rmats, dirs)
            return
        coords_cpu = np.empty((self.N_Omega, self.N_Omega_subdivisions, self.N_eta, S_eta, n_peaks, 3), np.float32)
        for p, tt in enumerate(self.two_theta_peaks):
            twothetahalf = tt / 2.0

            # Zero-rotation-frame directions: (N_eta, S_eta, 3)
            dirs_zero = (
                np.cos(eta_angles_2d)[..., np.newaxis] * det_dir_origin[np.newaxis, np.newaxis, :]
                + np.sin(eta_angles_2d)[..., np.newaxis] * det_dir_pos90[np.newaxis, np.newaxis, :]
            )

            # Apply 2theta tilt
            dirs_zero = dirs_zero * np.cos(twothetahalf) - np.sin(twothetahalf) * p_direction_0

            # Rotate by all omega angles: (N_fine_omega, N_eta, S_eta, 3)
            probed = sum(Rmats[:, i, None, None, :] * dirs_zero[None, :, :, i, None] for i in range(3))
            coords_cpu[..., p, :] = probed.reshape(self.N_Omega, self.N_Omega_subdivisions, self.N_eta, S_eta, 3)
        self.coords_cpu = coords_cpu
        max_alloc = self.queue.device.max_mem_alloc_size
        if self.coords_cpu.nbytes > max_alloc:
            raise MemoryError(
                f"the probed directions of the quadrature nodes ({self.coords_cpu.nbytes / 1024**3:.1f} GB for "
                f"{self.N_Omega_subdivisions} x {self.N_eta_subdivisions} nodes per bin) exceed the largest GPU buffer "
                f"({max_alloc / 1024**3:.1f} GB): use a larger quadrature_tol or a QuadratureRule with fewer nodes")
        self.coords_gpu = clarray.to_device(self.queue, self.coords_cpu)

    def transfer_material_parameters_to_gpu(self):
        """Upload reciprocal-lattice vectors, intensities and symmetry ops to GPU.

        One entry per ring: the h-vectors are those of the first reflection of
        each ring (they only set the ring's two-theta), the intensity of a ring
        is the sum over its reflections.
        """
        first = [refl[0] for refl in self.ring_reflections]
        self.h_cpu_normed = np.asarray(self.material.h_vecs_normed, dtype=np.float32)[first].copy(order="C")
        self.h_cpu = np.asarray(self.material.h_vecs, dtype=np.float32)[first].copy(order="C")
        self.h_gpu_normed = clarray.to_device(self.queue, self.h_cpu_normed)

        if self.normalized:
            self.intens_cpu = np.ones(len(self.ring_reflections), dtype=np.float32)
        else:
            wavelength = self.wavelength
            if not self._custom_rings:
                ring_I = ring_intensities(self.material, self.ring_reflections, wavelength, self.intensity_model)
            else:
                refl_I = reflection_intensities(self.material, wavelength, self.intensity_model)
                ring_I = np.array([np.sum(refl_I[ix] * w) for ix, w in zip(self.ring_reflections, self.ring_overlap)])
            bad = (ring_I < 0) if self._custom_rings else (ring_I <= 0)     # a window may hold nothing of this phase
            if not np.all(np.isfinite(ring_I)) or np.any(bad) or not np.any(ring_I > 0):
                raise ValueError(
                    "normalized=False needs the ring intensities predicted from structure factors, but the material "
                    "has no atomic basis or a ring has zero intensity. Build it with Material.from_cif or "
                    "Material.from_sites (or use normalized=True).")
            self.intens_cpu = ring_I.astype(np.float32)
            if self.verbose:
                print("ring intensities (relative to the strongest): "
                      + " ".join(f"{v:.3f}" for v in ring_I / ring_I.max()))
        self.intens_gpu = clarray.to_device(self.queue, self.intens_cpu)

        self.sym_ops_cpu = np.asarray(self.material.point_group_matrices, dtype=np.float32, order="C")
        self.sym_ops_gpu = clarray.to_device(self.queue, self.sym_ops_cpu)

    def transfer_grid_parameters_to_gpu(self):
        """
        Transfer active orientation grid parameters (rotations + sigmas)
        from the OrientationSet to the GPU.
        """

        mats, sigmas = self.grid.matrices, self.grid.sigmas
        frame = getattr(self, "frame", None)
        if frame is not None:               # from the cfg's frame into the default frame of the operator
            mats = np.matmul(frame.T, np.asarray(mats, np.float64))
        self.K = len(mats)
        self.grid_inv_cpu = np.ascontiguousarray(mats.transpose(0, 2, 1).reshape(self.K, 9), dtype=np.float32)
        self.grid_inv_gpu = clarray.to_device(self.queue, self.grid_inv_cpu)
        self.grid_rot_cpu = np.asarray(mats, dtype=np.float64)
        self.sigma_cpu = np.asarray(sigmas, dtype=np.float32)

    def set_window_parallax(self, windows, sigma, distance, positions=None, covariances=None, lorentz=0.0, gamma=None):
        """Window fractions with sample parallax (see the ``window_parallax`` option). Call before the PF matrix is
        built, or rebuild it afterwards (positions in grid order: the operator's orientations)."""
        from ...differentiable.absorption import image_direction
        P, A, K = self.N_peaks, self.N_axes, self.K
        win = np.asarray(windows, np.float64).reshape(P, 2)
        st = np.asarray(self.axis_start_cpu); ch = np.repeat(np.arange(P), np.diff(st))
        tth = np.asarray(self.axis_two_theta_built, np.float64) if self.reflection_two_theta else np.asarray(self.two_theta_peaks, np.float64)[ch]
        sig = np.asarray(sigma, np.float64)
        sig_a = np.broadcast_to(sig, (A,)) if sig.ndim == 0 or sig.size == A and sig.size != P else sig.reshape(P)[ch]
        px = self.image_width / max(self.Nx, self.Ny)                         # translation steps per pixel
        cxy = np.array([(self.Nx - 1) / 2, (self.Ny - 1) / 2])
        pos = np.zeros((K, 2)) if positions is None else (np.asarray(positions, np.float64).reshape(K, 2) - cxy) * px
        cov = np.zeros((K, 3)) if covariances is None else np.asarray(covariances, np.float64).reshape(K, 3) * px ** 2
        p0 = np.asarray(self.beam_direction, np.float64)[:2]
        b = image_direction(self, p0, np.asarray(self.angles))                # (R, 2) beam (downstream) in (col, row)
        self.window_parallax = dict(windows=win, sigma=sig_a, distance=float(distance), positions=positions, covariances=covariances,
                                    lorentz=float(lorentz), gamma=gamma)
        self.wp_options = ["-DWINDOW_PARALLAX"]
        f2 = lambda a: clarray.to_device(self.queue, np.ascontiguousarray(a, np.float32).view(cl.cltypes.float2).reshape(-1))
        f4 = lambda a: clarray.to_device(self.queue, np.ascontiguousarray(a, np.float32).view(cl.cltypes.float4).reshape(-1))
        self.wp_pos = f2(pos)
        self.wp_cov = f4(np.concatenate([cov, np.zeros((K, 1))], 1))
        self.wp_b = f2(b)
        gam = np.sqrt(2 * np.log(2)) * sig_a if gamma is None else np.broadcast_to(np.asarray(gamma, np.float64), (A,))
        self.wp_ax = f4(np.stack([tth, np.sin(tth) * np.cos(tth), sig_a ** 2, gam], 1))
        self.wp_eta = np.float32(lorentz)
        self.wp_ch = f2(win)
        self.wp_invD = np.float32(1.0 / float(distance))
        if getattr(self, "pf_gen", None) is not None:                         # the generator's program needs the option
            self.pf_gen = None
        if getattr(self, "pf_spots", None) is not None:                       # spots: the factor is computed in the products
            self.pf_spots._build_kernels()

    def wp_args(self):
        """Extra arguments of the PF generator's evaluate kernel (window_parallax)."""
        if not self.wp_options:
            return []
        return [self.wp_pos.data, self.wp_cov.data, self.wp_b.data, self.wp_ax.data, self.wp_ch.data, self.wp_invD, self.wp_eta]

    def transfer_pole_axes_to_gpu(self):
        """
        Upload the distinct pole axes of every ring, rotated into the sample
        frame of every orientation, for the pfmatrix_eval_poles kernel.

        The symmetry images S_g h of a reflection coincide in groups: for the
        cubic point group, the 24 images span only 3-12 distinct axes (up to
        sign). The PF summand is even in the sign of the axis, so each distinct
        axis is evaluated once, weighted by the number of images on it. This
        gives the same sum as looping over all symmetry operators.

        A ring with several reflection families (e.g. (333) and (511)) sums the
        images of all of them, each family weighted by its share
        w_f = m_f / sum(m) of the ring's multiplicity (or of its intensity, if
        the PF matrix is scaled by intensity), so that every pole of the ring
        counts equally. A single-family ring has w_f = 1, i.e. the plain sum.
        """
        h = np.asarray(self.material.h_vecs_normed, dtype=np.float64)
        sym = np.asarray(self.material.point_group_matrices, dtype=np.float64).reshape(-1, 3, 3)
        multiplicity = np.asarray(self.material.reflections["multiplicity"], dtype=np.float64)
        intensities = None
        if not self.normalized:
            # family shares of a ring by their integrated intensity (m |F|^2; the Lorentz and data factors are the
            # same within a ring)
            intensities = reflection_intensities(self.material, self.wavelength,
                                                 self.intensity_model)

        axes, counts, start = [], [], [0]
        self.ring_family_weights = []
        two_theta_refl = 2.0 * np.arcsin(np.linalg.norm(np.asarray(self.material.h_vecs, dtype=np.float64), axis=1) / (4.0 * np.pi)
                                         * (self.wavelength))
        axis_tth = []
        for refl, overlap in zip(self.ring_reflections, self.ring_overlap):
            share = (intensities[refl] if not self.normalized else multiplicity[refl]) * overlap
            if overlap.sum() <= 0:                          # an empty window (intensity 0): any valid shares
                share = multiplicity[refl].copy()
            if not np.all(np.isfinite(share)) or share.sum() <= 0:
                share = multiplicity[refl] * overlap
            share = share / share.sum()
            self.ring_family_weights.append(share)

            images, weights = [], []
            for f, w in zip(refl, share):
                img = sym @ h[f]                                       # (G, 3)
                images.append(img)
                weights.append(np.full(len(img), w))
            images = np.concatenate(images)
            weights = np.concatenate(weights)
            image_tth = np.repeat(two_theta_refl[refl], len(sym))
            # canonical sign: first non-zero component positive
            first = np.argmax(np.abs(images) > 1e-6, axis=1)
            images = images * np.sign(images[np.arange(len(images)), first])[:, None]
            uniq, inverse = np.unique(np.round(images, 6), axis=0, return_inverse=True)
            cnt = np.bincount(inverse.ravel(), weights=weights, minlength=len(uniq))
            axes.append(uniq / np.linalg.norm(uniq, axis=1, keepdims=True))
            counts.append(cnt)
            # Bragg angle of every axis: its reflection's (axes shared by several reflections: their weighted mean; with no
            # weight, an empty window, the plain mean)
            nimg = np.bincount(inverse.ravel(), minlength=len(uniq))
            has = cnt > 0
            tth_ax = np.bincount(inverse.ravel(), weights=image_tth, minlength=len(uniq)) / nimg
            tth_ax[has] = np.bincount(inverse.ravel(), weights=weights * image_tth, minlength=len(uniq))[has] / cnt[has]
            axis_tth.append(tth_ax)
            start.append(start[-1] + len(uniq))
        axes = np.concatenate(axes)
        self.axis_two_theta_built = np.concatenate(axis_tth)  # (N_axes,) the reflections' own two-theta (radians)
        self.pole_axes_cpu = axes          # (N_axes, 3) unit axes in the crystal frame (for the differentiable model)
        self.N_axes = len(axes)
        self.axis_start_cpu = np.asarray(start, dtype=np.int32)
        self.axis_count_cpu = np.concatenate(counts).astype(np.float32)
        assert np.all(np.diff(self.axis_start_cpu) > 0)
        assert np.allclose(np.add.reduceat(self.axis_count_cpu, self.axis_start_cpu[:-1]), len(sym))

        # poles[k, a] = U_k @ axis_a, since dot(S_g h, U_k^-1 v) = dot(U_k S_g h, v); the same einsum on blocks of
        # orientations in threads (each element is computed the same way: bitwise equal to one call)
        poles = _rotate_axes(self.grid_rot_cpu, axes)
        self.poles_gpu = clarray.to_device(self.queue, np.ascontiguousarray(poles, dtype=np.float32))
        self.axis_start_gpu = clarray.to_device(self.queue, self.axis_start_cpu)
        self.axis_count_gpu = clarray.to_device(self.queue, self.axis_count_cpu)
        self._transfer_axis_theta()

        sigma = self.sigma_cpu
        self.inv_sigma2_gpu = clarray.to_device(self.queue, (1.0 / (sigma * sigma)).astype(np.float32))
        self.norm_factor_gpu = clarray.to_device(self.queue, (1.0 / (8.0 * np.pi * sigma * sigma)).astype(np.float32))

    def _transfer_axis_theta(self):
        """sin and cos of the Bragg angle of every pole axis (reflection_two_theta), dummies otherwise. The
        reflections' own angles, moved with their channel when the channel's two_theta was changed (set_pf_parameters)."""
        if not self.reflection_two_theta:
            d = clarray.to_device(self.queue, np.ones(1, np.float32))
            self.axis_sin_gpu, self.axis_cos_gpu, self.w_gpu_or_dummy = d, d, d
            self.axis_two_theta_cpu = None
            return
        tth = self.axis_two_theta_built.copy()
        for p, shift in enumerate(self.channel_two_theta_shift()):
            tth[self.axis_start_cpu[p]:self.axis_start_cpu[p + 1]] += shift
        self.axis_two_theta_cpu = tth
        th = 0.5 * tth
        self.axis_sin_gpu = clarray.to_device(self.queue, np.sin(th).astype(np.float32))
        self.axis_cos_gpu = clarray.to_device(self.queue, np.cos(th).astype(np.float32))
        self.w_gpu_or_dummy = self.w_gpu

    def channel_two_theta_shift(self):
        """(N_peaks,) change of each channel's mean two-theta since the operator was built (radians)."""
        if getattr(self, "_two_theta_built", None) is None:
            self._two_theta_built = np.asarray(self.two_theta_peaks, np.float64).copy()
        return np.asarray(self.two_theta_peaks, np.float64) - self._two_theta_built
