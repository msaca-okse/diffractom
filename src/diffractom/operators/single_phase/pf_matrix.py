"""The pole-figure (PF) matrix of SinglePhaseForwardOperator: batches, dense evaluation, sparse (CSR) storage and generation."""
import time

import numpy as np
import pyopencl as cl
import pyopencl.array as clarray

from ...utils.device_memory import free_device_bytes
from ..pf_generate import CAND_BYTES, NNZ_BYTES, SparsePFGenerator
from .constants import SPARSE_MIN_BATCHES, SPMM_TY

# pf_mode "auto" computes the PF from spots (pf_mode "spots") when the stored sparse PF does not fit (AUTO_SPOTS: not
# every adjoint CSR fits the budget; before: the others generated in every call) or when its fill fraction sends
# it to the dense path (AUTO_SPOTS_DENSE; before: dense, which has no omega subsets).
AUTO_SPOTS = True
AUTO_SPOTS_DENSE = True


def budget_info(free_now, available):
    """Where an automatic sparse budget came from (op.resolved()): the free or the total device memory."""
    return {"source": "the free device memory" if free_now is not None else "the total device memory",
            "available_gb": available / 1024**3}


class PFMatrixMixin:
    """Methods of SinglePhaseForwardOperator (see there for the attributes they use)."""

    # The batched (N_Omega, My, K_batch) sinogram and (Nx, Ny, K_batch) image buffers exist (their size is checked against
    # 32-bit indexing when the batches are set up); LocalSinglePhaseForwardOperator has neither.
    _has_batch_image_buffers = True

    def _pf_eval_local_size(self):
        """Work-group size of the dense PF evaluation: 256, or the kernel's maximum on this device if smaller."""
        ls = getattr(self, "_pf_eval_ls", None)
        if ls is None:
            wg = self.pfpoles_kernel.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, self.queue.device)
            ls = self._pf_eval_ls = int(min(256, 1 << (int(wg).bit_length() - 1)))
        return ls

    def get_pf_batches_for_material(self, K_batch=None):
        """
        Compute K-batching for PF-matrix generation for ONE material: batches of K_batch
        orientations, or (default) as many as a dense PF batch of max_gb holds.

        Returns
        -------
        batches : list of dict
            Each dict contains:
                - k_start
                - k_end
                - K_batch
        """
        
        # ---- dimensions ----
        R = self.N_Omega
        C = self.N_eta
        T = self.N_peaks   # masked theta count
        K = self.K

        bytes_per_float = 4

        # Memory per K after convolution:
        # (R, C, T) per K
        bytes_per_K = R * C * T * bytes_per_float

        max_bytes = self.pf_batch_max_gb * (1024 ** 3)

        # At least one K per batch
        if K_batch is not None:
            K_batch_max = max(1, min(int(K_batch), K))
        elif bytes_per_K >0.01:
            K_batch_max = max(int(max_bytes // bytes_per_K), 1)
             # Safety: never exceed available K
            K_batch_max = min(K_batch_max, K)
        else:
            K_batch_max = 1



        batches = []

        k0 = 0
        while k0 < K:
            k1 = min(k0 + K_batch_max, K)
            batches.append({
                "k_start": k0,
                "k_end": k1,
                "K_batch": k1 - k0,
            })
            k0 = k1

        self.batches = batches
        self.K_batch_max = max(b["K_batch"] for b in self.batches)
        # multiple of 4: the native projector handles 4 orientations per work item
        # (the padding rows of the PF matrix are zero)
        self.K_batch_max = -(-self.K_batch_max // 4) * 4

        # The per-batch buffers are indexed with 32-bit integers by some kernels (the full coefficient
        # and data arrays are not); a smaller max_gb gives smaller batches.
        Kmax = self.K_batch_max
        checks = ([("sinogram batch (N_Omega, My, K_batch)", R * self.My * Kmax),
                   ("image batch (Nx, Ny, K_batch)", self.Nx * self.Ny * Kmax)] if self._has_batch_image_buffers else [])
        if K_batch is None:  # the dense PF batch (the sparse modes have none)
            checks.append(("PF batch (N_Omega, K_batch, N_eta, N_rings)", R * Kmax * C * T))
        for name, n in checks:
            if n >= 2**31:
                raise ValueError(f"The {name} has {n} elements, more than 2^31 - 1; lower max_gb.")

    def _eval_pf_batch(self, k0, Kb):
        """Evaluate the dense PF matrix of orientations k0 .. k0+Kb-1 into
        _basis_batch_kmax, (R, K_batch_max, C, P); rows Kb .. K_batch_max-1 are zero."""
        R = int(self.N_Omega)
        C = int(self.N_eta)
        P = int(self.N_peaks)
        Kmax = self.K_batch_max
        if self.wp_options:
            raise ValueError("window_parallax needs a sparse PF mode (the dense PF path does not apply window fractions)")
        ls = self._pf_eval_local_size()
        self.pfpoles_kernel(
            self.queue,
            (-(-(R * Kmax * C * P) // ls) * ls,),   # padded (the kernel checks gid < total)
            (ls,),
            self.coords_gpu.data,
            self.poles_gpu.data,
            self.axis_start_gpu.data,
            self.axis_count_gpu.data,
            self.inv_sigma2_gpu.data,
            self.norm_factor_gpu.data,
            self.quad_weights_gpu.data,
            self._basis_batch_kmax.data,
            np.int32(R),
            np.int32(Kmax),
            np.int32(C),
            np.int32(P),
            np.int32(self.N_axes),
            np.int32(self.N_Omega_subdivisions),
            np.int32(self.N_eta_subdivisions),
            np.int32(k0),
            np.int32(Kb),
            self.w_gpu_or_dummy.data,
            self.axis_sin_gpu.data,
            self.axis_cos_gpu.data,
        )
        if not self.normalized:
            self._scale_pf_by_intensity_inplace(self._basis_batch_kmax, self.intens_gpu)

    def _dense_pf_batch(self, k0, Kb):
        """Make sure _basis_batch_kmax holds the PF matrix of this batch (dense mode).
        With a single batch the matrix never changes, so it is evaluated only once."""
        if self._pf_cached:
            return
        self._eval_pf_batch(k0, Kb)
        self._pf_cached = len(self.batches) == 1

    def default_sparse_budget_gb(self):
        """
        Default GPU memory budget (GB) for the sparse PF matrix: half of what is
        left of the device memory after a reserve for the solver
        (reserve_coefficient_arrays arrays of the coefficient size (K, Ny, Nx): 3 by
        default, for FISTA with the fused update, 0 when the coefficients are streamed
        from host memory; and 2 of the data size (N_Omega, My, N_eta, N_rings): the data and
        the prediction/residual), the operator's
        buffers and a 1 GB margin. Device memory means what is free now where the
        driver reports it (NVIDIA through NVML, AMD), else the total. Conservative on
        purpose: the GPU may be shared, and the solver's arrays take priority.
        """
        coeff_bytes = 4 * self.Nx * self.Ny * self.K
        data_bytes = 4 * self.N_Omega * self.My * self.N_seg
        buffers = getattr(self, "total_bytes", None)
        if buffers is None:  # (only computed with verbose=True)
            buffers = 4 * self.K_batch_max * (self.N_Omega * self.My + self.Nx * self.Ny
                                              + self.N_Omega * self.N_eta * self.N_peaks)
        available = self.queue.device.global_mem_size
        free_now = free_device_bytes(self.queue.device)  # other processes' use (a shared GPU), where known
        if free_now is not None:
            available = min(available, free_now)
        free = (available - self.reserve_coefficient_arrays * coeff_bytes - 2 * data_bytes - buffers - 1024**3)
        self._pf_budget_info = budget_info(free_now, available)
        return 0.5 * max(free, 0) / 1024**3

    def kfac_gpu_or_dummy(self):
        if self._kfac_gpu is None:
            self._kfac_gpu = clarray.zeros(self.queue, 1, np.float32)
        return self._kfac_gpu

    def set_ring_factors(self, factors):
        """Per-orientation ring factors: the predicted intensity of orientation k in ring p is multiplied by
        factors[k, p] (an intensity correction per crystal and reflection family, e.g. extinction or the crystal's
        shape). None switches them off. The PF modes "sparse", "generated" and "spots" apply them (not "dense"); the
        stored PF matrix is rebuilt as it was set up. Omega subsets are released (set them again). PFGradient and
        ProjGradient (diffractom.differentiable) include them; the factors themselves are not differentiated.
        Experimental."""
        if factors is None:
            if self.ring_factors is None:
                return
            self.ring_factors = None
        else:
            if self.pf_mode == "dense" or self._pf_build["mode"] == "dense":
                raise NotImplementedError("set_ring_factors needs pf_mode 'sparse', 'generated' or 'spots'")
            f = np.ascontiguousarray(factors, np.float32).reshape(self.K, self.N_peaks)
            self.ring_factors = f
            if self._kfac_gpu is not None:
                self._kfac_gpu.base_data.release()
            self._kfac_gpu = clarray.to_device(self.queue, f.reshape(-1))
        from ...differentiable.update import _rebuild
        _rebuild(self, False, False)

    def build_sparse_pf(self, mode="auto", max_fill=0.3, max_gb=None, max_fill_partial=0.1, spots=True):
        """
        Set up the sparse PF matrix (SparsePFGenerator): per K-batch, two CSR structures, forward
        rows (r, j) listing orientations and adjoint rows (r, k) listing segments, j = c*P + p.

        The fill fraction is measured on the first (dense-sized) batch. mode "auto": dense if it
        exceeds ``max_fill``, or ``max_fill_partial`` while both CSR copies would not fit in
        ``max_gb``. Otherwise the batches are made larger (sparse_batch_size), and the
        matrix is stored as far as ``max_gb`` allows, in this order of preference:
          both CSRs of every batch;
          the adjoint CSR of every batch (the forward one is transposed from it in every call);
          the adjoint CSRs of the first batches, the others generated in every call (mode "auto";
          mode "sparse" raises MemoryError instead).
        mode "generated": nothing is stored, every batch is generated in every call.
        mode "auto" with ``spots`` (and AUTO_SPOTS / AUTO_SPOTS_DENSE): pf_mode "spots" instead of the partly
        generated matrix and instead of the dense path, where spots can represent the operator (_spots_ok).
        """
        if mode == "spots":
            if self._pf_build.get("mode") != "auto":      # (a rebuild of an auto choice keeps its reason)
                self._pf_reason = "pf_mode='spots' given"
            return self._build_spots()
        t0 = time.perf_counter()
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        auto = mode == "auto"
        self._batch_cand = {}

        # column indices are stored as 16 bit (orientation within a batch, segment)
        if self.K_batch_max > 65535 or CP > 65535:
            reason = f"K_batch_max = {self.K_batch_max} or N_eta * N_rings = {CP} exceeds the 16-bit index range"
            if not auto:
                raise ValueError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or a smaller max_gb.")
            return self._pf_dense(reason)
        if not SparsePFGenerator.usable(self):
            if mode == "generated":
                raise ValueError("pf_mode='generated' needs sigma < 20 degrees for every orientation.")
            self._pf_reason = ("kernels of 20 deg or wider: the sparse matrix from dense batches" if auto
                               else f"pf_mode={mode!r} given (from dense batches: kernels of 20 deg or wider)")
            self._pf_storage_reason = "both CSRs (built from dense batches)"
            return self._build_sparse_from_dense(auto=auto, max_fill=max_fill, max_gb=max_gb)

        # fill fraction of the first batch
        b0 = self.batches[0]
        gen = SparsePFGenerator(self, b0["K_batch"])
        n0 = gen.count_candidates([b0])[0]
        gen.allocate(n0)
        g = gen.generate(b0["k_start"], b0["K_batch"], forward=False)
        n_rows0 = R * b0["K_batch"]
        nnz0 = int(g["row_ptr_a"][n_rows0:n_rows0 + 1].get()[0])
        prune_ratio = 1.0                       # set_pf_pruning: the share of the entries kept, from the first batch
        if getattr(self, "_pf_keep", None) is not None and mode != "generated" and nnz0 > 0:
            from ..cells import prune_csr
            _, _, _, nnz0p = prune_csr(self.queue, g["row_ptr_a"], g["col_j"], g["val_a"], self._pf_keep, n_rows0,
                                       int(b0["K_batch"]), CP, 0)
            prune_ratio = nnz0p / nnz0
        self.pf_prune_ratio = prune_ratio
        gen.release()
        fill = nnz0 / (R * b0["K_batch"] * CP)
        reason = None
        if auto and fill > max_fill:
            reason = f"fill fraction {100 * fill:.2f} % > {100 * max_fill:.2f} %"
        elif auto and fill > max_fill_partial and max_gb is not None:
            nb_est = -(-self.K // self.sparse_batch_size(fill))
            both_est = 12 * fill * R * self.K * CP + 4 * (nb_est * (R * CP + 1) + R * self.K + nb_est)
            if both_est > max_gb * 1024**3:
                reason = (f"fill fraction {100 * fill:.2f} % > {100 * max_fill_partial:.2f} % and the whole "
                          f"sparse matrix ({both_est / 1024**3:.1f} GB) does not fit in {max_gb:.1f} GB")
        if reason is not None:
            if spots and AUTO_SPOTS_DENSE and self._spots_ok():
                self._auto_spots(reason)
                return
            return self._pf_dense(reason)

        # larger batches than a dense PF batch allows; no dense batch buffer
        self._rebatch(self.sparse_batch_size(fill))
        gen = SparsePFGenerator(self, self.K_batch_max)
        # generated mode keeps the candidate offsets of every batch when they fit (below): count and keep them in one pass
        cache_now = mode == "generated" and (max_gb is None or gen.cache_bytes(self.batches) <= max_gb * 1024**3)
        n_cand = gen.count_candidates(self.batches, cache=cache_now)
        self._batch_cand = {int(b["k_start"]): (int(b["K_batch"]), int(n)) for b, n in zip(self.batches, n_cand)}  # generate(cap=)
        ratio = nnz0 / max(n0, 1)  # non-zeros per candidate
        nnz_est = [int(np.ceil(n * ratio)) for n in n_cand]
        nb = len(self.batches)
        ptr_f = 4 * (R * CP + 1)  # forward row pointers of one batch
        ptr_a = [4 * (R * b["K_batch"] + 1) for b in self.batches]
        both = sum(12 * prune_ratio * n for n in nnz_est) + nb * ptr_f + sum(ptr_a)
        adj = sum(6 * prune_ratio * n for n in nnz_est) + sum(ptr_a)
        if prune_ratio < 1.0:                   # the full batches are generated when asked: one batch of scratch
            both += 12 * max(nnz_est)
            adj += 12 * max(nnz_est)
        budget = np.inf if max_gb is None else max_gb * 1024**3
        gib = 1024**3
        self._pf_sizes = {"both_gb": both / gib, "adjoint_gb": adj / gib, "budget_gb": None if max_gb is None else max_gb}
        fits = (f"the adjoint CSRs ({adj / gib:.3g} GB) fit in {budget / gib:.3g} GB, both CSRs ({both / gib:.3g} GB) "
                "do not: the forward CSR is transposed from them in every call")
        if mode == "generated":
            store, n_store = None, 0
        elif both <= budget and self._pf_forward_csr:
            store, n_store = "both", nb
            fits = f"both CSRs ({both / gib:.3g} GB) fit in {budget / gib:.3g} GB"
        elif adj <= budget:
            store, n_store = "adjoint", nb
        elif not auto:
            gen.release()
            raise MemoryError(f"Sparse PF matrix: estimated size {adj / 1024**3:.1f} GB (adjoint CSR only) > "
                              f"{max_gb:.1f} GB; use pf_mode='generated' (bitwise the same products, nothing stored), "
                              "or 'auto', or raise sparse_max_gb.")
        else:
            if spots and AUTO_SPOTS and self._spots_ok():
                gen.release()
                self._auto_spots(f"the adjoint CSRs ({adj / 1024**3:.1f} GB) do not fit in {budget / 1024**3:.1f} GB")
                return
            store, n_store = "adjoint", None  # as many batches as fit

        # the stored batches; when only some fit, room is kept for the candidate offsets of the others
        # (cache_counts: 4 bytes per row instead of ~6 per non-zero, saving a third of their generation)
        sparse_batches = [None] * nb
        nnz_stored = []
        used = 0
        ran_out = None
        budget_store = budget - (gen.cache_bytes(self.batches) if n_store is None else 0)
        if store is not None:
            gen.allocate(max(n_cand))
            for ib, b in enumerate(self.batches):
                if n_store is None and used + 6 * prune_ratio * nnz_est[ib] + ptr_a[ib] > budget_store:
                    break
                try:
                    g = gen.generate(b["k_start"], b["K_batch"], forward=(store == "both"))
                    n_rows = R * b["K_batch"]
                    nnz = int(g["row_ptr_a"][n_rows:n_rows + 1].get()[0])
                    n = max(nnz, 1)
                    keep = dict(row_ptr_a=g["row_ptr_a"].copy(), col_j=g["col_j"][:n].copy(),
                                val_a=g["val_a"][:n].copy())
                    if store == "both":
                        keep.update(row_ptr_f=g["row_ptr_f"].copy(), col_k=g["col_k"][:n].copy(),
                                    val_f=g["val_f"][:n].copy())
                    if getattr(self, "_pf_keep", None) is not None:
                        keep, nnz = self._prune_batch(keep, b["K_batch"])
                    self.queue.finish()  # NVIDIA allocates on first use: an allocation failure shows here
                except cl.MemoryError:
                    # less memory than the budget assumed (e.g. a GPU shared with other processes): auto
                    # keeps half of what fitted, as the default budget does with the free memory, so that
                    # the generator's scratch, the streaming buffers and the solver's arrays still fit; the
                    # other batches are generated in every call
                    if not auto:
                        raise
                    keep = None
                    ran_out = ib
                    fitted = used
                    stored = [i for i in range(ib) if sparse_batches[i] is not None]
                    while stored and used > fitted / 2:
                        i = stored.pop()
                        used -= sum(a.nbytes for a in sparse_batches[i].values())
                        nnz_stored.pop()
                        sparse_batches[i] = None
                    self.queue.finish()
                    if self.verbose:
                        print(f"Sparse PF matrix: device memory ran out at batch {ib} of {nb} "
                              f"({fitted / 1024**3:.1f} GB stored); keeping {len(stored)} batches "
                              f"({used / 1024**3:.1f} GB), generating the rest")
                    break
                sparse_batches[ib] = keep
                nnz_stored.append(nnz)
                used += sum(a.nbytes for a in keep.values())
            self.queue.finish()
        generated = [ib for ib in range(nb) if sparse_batches[ib] is None]

        # scratch buffers for what happens in every call (a pruned matrix: the full batches are generated when asked)
        pruned = getattr(self, "_pf_keep", None) is not None and store is not None
        if generated or store == "adjoint" or pruned:
            if pruned:
                generated_full = list(range(nb))
            else:
                generated_full = generated
            gen.allocate(max([n_cand[ib] for ib in generated_full], default=0),
                         max(nnz_stored, default=0) if store == "adjoint" and self._pf_forward_csr else 0)
            self.pf_gen = gen
            # precomputed once: the candidate offsets of the generated batches (generate() skips its counting pass)
            gb = [self.batches[ib] for ib in generated_full]
            if gb and gen.cache_bytes(gb) <= budget - used:
                try:
                    gen.cache_counts(gb)
                except cl.MemoryError:
                    gen.release_cache()
        else:
            gen.release()
            self.pf_gen = None

        self.sparse_batches = sparse_batches
        self.pf_pruned = pruned
        self.pf_mode = "generated" if generated else "sparse"
        n_st = nb - len(generated)
        self.pf_storage = "none" if n_st == 0 else store + (f", {n_st} of {nb} batches" if generated else "")
        if mode == "generated":
            self._pf_storage_reason = "pf_mode='generated': every batch generated in every call"
        elif generated:
            self._pf_storage_reason = (f"{n_st} of {nb} batches stored (all adjoint CSRs: {adj / gib:.3g} GB, budget "
                                       f"{budget / gib:.3g} GB" + (f"; the device memory ran out at batch {ran_out}"
                                                                  if ran_out is not None else "")
                                       + "), the others generated in every call")
        else:
            self._pf_storage_reason = fits
        if not auto:
            self._pf_reason = f"pf_mode={mode!r} given"
        elif generated:
            self._pf_reason = (f"fill fraction {100 * fill:.2f} %; the stored sparse PF does not fit the budget and "
                               "spots cannot represent this operator: partly generated")
        else:
            self._pf_reason = f"fill fraction {100 * fill:.2f} %; the stored sparse PF fits the budget"
        self.sparse_nnz = sum(nnz_stored) + sum(nnz_est[ib] for ib in generated)
        self.sparse_fill = self.sparse_nnz / (R * self.K * CP)
        if self.verbose:
            scratch = self.pf_gen.nbytes() if self.pf_gen is not None else 0
            print(f"Sparse PF matrix: {self.sparse_nnz} non-zeros{' (estimate)' if generated else ''} "
                  f"(fill {100 * self.sparse_fill:.3f} %), {nb} batches of up to {self.K_batch_max}; "
                  f"stored: {self.pf_storage} ({used / 1024**2:.1f} MB), {len(generated)} generated in every "
                  f"call; scratch {scratch / 1024**2:.1f} MB (counts cached: "
                  f"{(self.pf_gen.cache_bytes() if self.pf_gen is not None else 0) / 1024**2:.1f} MB); "
                  f"set up in {time.perf_counter() - t0:.1f} s")

    def _spots_ok(self):
        """Whether pf_mode "auto" may use spots: they represent this operator (pf_spots.SpotPF.usable; with
        window_parallax too), and it is not the local-basis operator."""
        from ..pf_spots import SpotPF
        if getattr(self, "coefficient_layout", "dense") != "dense":
            return False
        return SparsePFGenerator.usable(self) and SpotPF.usable(self)

    def _sparse_only_hint(self):
        """For the errors of what needs a stored or generated sparse PF: how to get one when auto chose spots."""
        if self.pf_mode == "spots" and self._pf_build.get("mode") == "auto":
            return (" (pf_mode 'auto' computes the PF from spots for this operator: build it with "
                    "pf_mode='generated', or 'sparse' if the matrix fits)")
        return ""

    def _pf_dense(self, reason):
        """pf_mode "auto": the dense PF path (reason: why, kept for op.resolved())."""
        self.pf_mode = "dense"
        self._pf_reason = f"{reason}: the dense PF path"
        if self.verbose:
            print(f"Sparse PF matrix: {reason}, using the dense PF path")

    def _auto_spots(self, reason):
        """pf_mode "auto" without room for the stored sparse PF: pf_mode "spots" (see _spots_ok)."""
        self._pf_reason = f"{reason}: the PF from spots"
        if self.verbose:
            print(f"Sparse PF matrix: {reason}; pf_mode 'auto' computes the PF from spots")
        self._build_spots()

    def _build_spots(self):
        """pf_mode "spots": the spot lists of every batch (pf_spots.SpotPF); batches as in the sparse modes."""
        from ..pf_spots import SpotPF
        if getattr(self, "pf_spots", None) is not None:
            self.pf_spots.release()
            self.pf_spots = None
        if not SparsePFGenerator.usable(self):
            raise ValueError("pf_mode='spots' needs sigma < 20 degrees for every orientation.")
        self._rebatch(self.sparse_batch_size(0.0))
        self.pf_spots = SpotPF(self, local=getattr(self, "coefficient_layout", "dense") == "local")
        self.pf_spots.build(self.batches, self.poles_gpu.get(), self.sigma_cpu, verbose=self.verbose)
        self.pf_mode = "spots"
        self.pf_storage = "spots"

    def sparse_batch_size(self, fill):
        """
        Orientations per batch for the sparse modes: as many as the batch buffers fit in max_gb,
        at most sparse_batch_max (SPARSE_BATCH_MAX by default), and few enough for SPARSE_MIN_BATCHES batches (a streamed solver
        overlaps the transfers of one batch with the computation of another; with a single batch
        it cannot: K = 1000 streamed took 0.37 s per FISTA iteration with one batch, 0.28 s with 4). Per orientation: the sinogram (N_Omega, My) and image (Ny, Nx)
        batch buffers, room for 5 more image-sized buffers of a solver (staging, gradient batch),
        and the generator's scratch buffers at this fill fraction. At least the dense batch size;
        at most what keeps every batch array below 2^31 elements.

        Measured on an A40 (per orientation, both CSRs stored, 99 x 99 and 400 x 400 pixels): the
        sparse products are ~1.5-3x slower with 128 orientations per batch than with 256 or more,
        and nothing improves beyond ~1024 (the Radon transform runs in slices of 64-128 orientations
        whatever the batch size; the transposition and generation cost per orientation is flat).
        """
        R, CP, npix = self.N_Omega, self.N_seg, self.Nx * self.Ny
        nnz_per_k = 1.1 * fill * R * CP
        bytes_per_k = 4 * (R * self.My + 6 * npix) + 8 * R + (CAND_BYTES + NNZ_BYTES) * nnz_per_k
        kb = int(self.pf_batch_max_gb * 1024**3 // bytes_per_k)
        limit = min(self.sparse_batch_max, (2**31 - 1) // max(R * self.My, npix, int(nnz_per_k) + 1, R))
        return max(self.K_batch_max, min(kb, limit, -(-self.K // SPARSE_MIN_BATCHES)))

    def _rebatch(self, K_batch):
        """Batches of K_batch orientations (sparse modes: no dense PF batch buffer)."""
        for name in ("coeffs_sino_C", "_img_k", "_basis_batch_kmax"):
            arr = getattr(self, name, None)
            if arr is not None:
                arr.base_data.release()
                setattr(self, name, None)
        self.get_pf_batches_for_material(K_batch=K_batch)
        self.allocate_coefficient_buffer(dense=False)

    def set_pf_pruning(self, keep):
        """Store the sparse PF matrix only at the (angle, segment) columns keep (uint8 (N_Omega * N_seg,), e.g.
        cells.pf_keep_mask(b, N_seg): those with counts, every column of the other angles); None: all columns.
        Only the cell products (direct_cells_cl / adjoint_cells_cl on the cells of those counts) read the pruned
        matrix; every other product, the periodic adjoints and the PF gradient get the full batches, generated in
        each call. Rebuilds the PF matrix."""
        if keep is None:
            self._pf_keep = None
        else:
            keep = np.ascontiguousarray(keep, np.uint8).ravel()
            if keep.size != int(self.N_Omega) * int(self.N_eta * self.N_peaks):
                raise ValueError("keep must have N_Omega * N_seg entries")
            self._pf_keep = clarray.to_device(self.queue, keep)
            self._pf_keep_share = float(keep.mean())
        if self.pf_mode in ("sparse", "generated") and getattr(self, "sparse_batches", None) is not None:
            from ...differentiable.update import _rebuild
            _rebuild(self, False, False)

    def _prune_batch(self, keep, Kb):
        """The stored CSRs of one batch without the columns outside self._pf_keep."""
        from ..cells import prune_csr
        R, CP = int(self.N_Omega), int(self.N_eta * self.N_peaks)
        out = {}
        ptr, col, val, nnz = prune_csr(self.queue, keep["row_ptr_a"], keep["col_j"], keep["val_a"], self._pf_keep,
                                       R * int(Kb), int(Kb), CP, 0)
        out.update(row_ptr_a=ptr, col_j=col, val_a=val)
        if "row_ptr_f" in keep:
            ptr, col, val, _ = prune_csr(self.queue, keep["row_ptr_f"], keep["col_k"], keep["val_f"], self._pf_keep,
                                         R * CP, int(Kb), CP, 1)
            out.update(row_ptr_f=ptr, col_k=col, val_f=val)
        return out, nnz

    def _pf_batch(self, ib, forward, full=True):
        """The sparse PF matrix of batch ib: stored, transposed from the stored adjoint CSR, or
        generated (scratch buffers, valid until the next call). A pruned matrix (set_pf_pruning): the stored
        pruned CSR only with full=False (the cell products), else the full batch, generated."""
        sb = self.sparse_batches[ib]
        b = self.batches[ib]
        if sb is not None and full and getattr(self, "pf_pruned", False):
            sb = None
        if sb is None:
            # the batch's own candidate count bounds the per-candidate passes (the scratch is sized for the largest)
            kn = getattr(self, "_batch_cand", {}).get(int(b["k_start"]))
            cap = kn[1] if kn is not None and kn[0] == int(b["K_batch"]) else None
            return self.pf_gen.generate(b["k_start"], b["K_batch"], forward=forward, cap=cap)
        if forward and "row_ptr_f" not in sb:
            return self.pf_gen.transpose(sb, b["K_batch"])
        return sb

    def _pf_batch_sub(self, ib, forward, m, full=True):
        """_pf_batch for the angles of subset m: (CSR, compact), compact if its rows are the subset's only
        (generated, or transposed from the stored adjoint CSR), else the stored CSR of all angles."""
        sb = self.sparse_batches[ib]
        b = self.batches[ib]
        if sb is not None and full and getattr(self, "pf_pruned", False):
            sb = None
        if sb is None:
            return self.pf_gen.generate(b["k_start"], b["K_batch"], forward=forward, sub=self._sub_omegas[m],
                                        cap=self._sub_caps[m][ib]), 1
        if forward and "row_ptr_f" not in sb:
            return self.pf_gen.transpose(sb, b["K_batch"], sub=self._sub_omegas[m], cap=self._sub_caps[m][ib]), 1
        return sb, 0

    def _spmm_setup(self):
        """Local size and local-memory chunk of the sparse products (pf_kernels.cl)."""
        if getattr(self, "_spmm", None) is None:
            dev = self.queue.device
            info = cl.kernel_work_group_info.WORK_GROUP_SIZE
            ls = min(512, *(kern.get_work_group_info(info, dev)
                            for kern in (self.k.spmm_pf_forward_c, self.k.spmm_pf_adjoint_c)))
            ls = max(32, 1 << (ls.bit_length() - 1))
            chunk = max(32, (min(44 * 1024, dev.local_mem_size - 4096) // 4) // SPMM_TY)
            self._spmm = (ls, chunk)
        return self._spmm

    def _build_sparse_from_dense(self, auto=False, max_fill=0.1, max_gb=None):
        """
        The sparse PF matrix from the dense batches (for widths the generator does not handle):
        evaluate the PF matrix once and store it per K-batch in two CSR structures. Same
        decisions as build_sparse_pf, except that the fallback is the dense path.
        """
        t0 = time.perf_counter()
        q = self.queue
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        Kmax = self.K_batch_max
        ints = lambda *a: [np.int32(v) for v in a]

        # column indices are stored as 16 bit (orientation within a batch, segment)
        if Kmax > 65535 or CP > 65535:
            reason = f"K_batch_max = {Kmax} or N_eta * N_rings = {CP} exceeds the 16-bit index range"
            if not auto:
                raise ValueError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or a smaller max_gb.")
            return self._pf_dense(reason)

        if getattr(self, "_basis_batch_kmax", None) is None or self._basis_batch_kmax.shape[1] != Kmax:
            # freed at the end of the previous build: a rebuild (set_pf_parameters, e.g. in a refinement step) needs it
            # again, with the current batch size
            self._basis_batch_kmax = clarray.empty(q, (R, Kmax, self.N_eta, self.N_peaks), np.float32)

        def csr(count_kernel, fill_kernel, n_rows, Kb):
            counts = clarray.empty(q, (n_rows,), np.int32)
            count_kernel(q, (n_rows,), None, self._basis_batch_kmax.data, counts.data, *ints(R, Kmax, CP, Kb))
            row_ptr = np.zeros(n_rows + 1, dtype=np.int64)
            np.cumsum(counts.get(), out=row_ptr[1:])
            nnz = int(row_ptr[-1])
            if nnz >= 2**31:
                raise ValueError("Too many non-zeros in one K-batch for int32 indices; lower max_gb.")
            row_ptr_gpu = clarray.to_device(q, row_ptr.astype(np.int32))
            col = clarray.empty(q, (max(nnz, 1),), np.uint16)
            val = clarray.empty(q, (max(nnz, 1),), np.float32)
            fill_kernel(q, (n_rows,), None, self._basis_batch_kmax.data, row_ptr_gpu.data, col.data, val.data,
                        *ints(R, Kmax, CP, Kb))
            return row_ptr_gpu, col, val, nnz

        sparse_batches = []
        nnz_total = 0
        for ib, b in enumerate(self.batches):
            k0, Kb = b["k_start"], b["K_batch"]
            self._eval_pf_batch(k0, Kb)
            row_ptr_f, col_k, val_f, nnz = csr(self.k.pf_count_rows_fwd, self.k.pf_fill_rows_fwd, R * CP, Kb)
            if ib == 0:
                fill = nnz / (R * Kb * CP)
                # two CSR copies (16-bit index + 32-bit value) plus the row pointers of all batches
                est_gb = (12 * fill * R * self.K * CP + 4 * (len(self.batches) * R * CP + R * self.K)) / 1024**3
                reason = None
                if auto and fill > max_fill:
                    reason = f"fill fraction {100 * fill:.2f} % > {100 * max_fill:.2f} %"
                elif max_gb is not None and est_gb > max_gb:
                    reason = f"estimated size {est_gb:.1f} GB > {max_gb:.1f} GB"
                    if not auto:
                        raise MemoryError(f"Sparse PF matrix: {reason}; use pf_mode='dense' or raise sparse_max_gb.")
                if reason is not None:
                    for arr in (row_ptr_f, col_k, val_f):
                        arr.base_data.release()
                    return self._pf_dense(reason)
            row_ptr_a, col_j, val_a, nnz_a = csr(self.k.pf_count_rows_adj, self.k.pf_fill_rows_adj, R * Kb, Kb)
            assert nnz_a == nnz
            sparse_batches.append(dict(row_ptr_f=row_ptr_f, col_k=col_k, val_f=val_f,
                                       row_ptr_a=row_ptr_a, col_j=col_j, val_a=val_a))
            nnz_total += nnz
        q.finish()

        self.sparse_batches = sparse_batches
        self.pf_mode = "sparse"
        self.sparse_nnz = nnz_total
        self.sparse_fill = nnz_total / (R * self.K * CP)
        # the dense batch buffer is only needed to build the sparse matrix
        self._basis_batch_kmax.base_data.release()
        self._basis_batch_kmax = None
        if self.verbose:
            nbytes = sum(a.nbytes for sb in sparse_batches for a in sb.values())
            print(f"Sparse PF matrix: {nnz_total} non-zeros (fill {100 * self.sparse_fill:.3f} %), "
                  f"{nbytes / 1024**2:.1f} MB, built in {time.perf_counter() - t0:.1f} s")

    def _scale_pf_by_intensity_inplace(self, PF_GPU: clarray.Array, INTENSITY_GPU: clarray.Array) -> None:
        """Element-wise multiply PF_GPU (R, Kb, C, P) by intensity per peak P."""
        R = int(PF_GPU.shape[0])
        Kb = int(PF_GPU.shape[1])
        C = int(PF_GPU.shape[2])
        P = int(PF_GPU.shape[3])

        assert INTENSITY_GPU.dtype == np.float32
        assert int(INTENSITY_GPU.size) == P

        total = R * Kb * C * P
        self.k.SCALE_PF_BY_INTENSITY_INPLACE(
            self.queue,
            (-(-total // 256) * 256,),
            (256,),
            PF_GPU.data,
            INTENSITY_GPU.data,
            np.int32(R),
            np.int32(Kb),
            np.int32(C),
            np.int32(P),
        )
