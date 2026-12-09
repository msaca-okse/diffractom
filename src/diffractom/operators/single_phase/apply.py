"""Forward and adjoint products of SinglePhaseForwardOperator."""
import numpy as np
from pathlib import Path
import pyopencl as cl
import pyopencl.array as clarray
from pyclblast import gemmStridedBatched

from ...utils.arrays import as_host, check_device
from ...utils.transfer import to_device, to_host
from .constants import SPMM_TY


def batched_gemm_clblast(queue, A3, B3, C3, R, M, K, N):
    """Batched GEMM via CLBlast: C += A @ B, per-batch (beta=1 accumulate)."""

    # reshape views (NO COPY)
    A = A3.reshape((R*M, K))
    B = B3.reshape((R*K, N))
    C = C3.reshape((R*M, N))

    # leading dimensions (row-major)
    a_ld = K
    b_ld = N
    c_ld = N

    # strides between batches (in elements)
    a_stride = M * K
    b_stride = K * N
    c_stride = M * N

    gemmStridedBatched(
        queue,
        M, N, K,
        R,              # batch_count
        A, B, C,        # MUST be 2D
        a_ld, b_ld, c_ld,
        a_stride, b_stride, c_stride,
        alpha=1.0,
        beta=1.0,
    )




def batched_gemm_adj_clblast(queue, Y3, B3, X3, R, Mx, Nsub, K, alpha):
    """Batched adjoint GEMM: X = alpha * Y @ B^T, per-batch (beta=0 overwrite).

    B3 is the PF batch as stored, (R, K, Nsub); CLBlast transposes it on the fly.
    """

    # 2D views (NO COPY)
    A = Y3.reshape((R * Mx, Nsub))   # (R*Mx, Nsub)
    B = B3.reshape((R * K, Nsub))    # (R*K, Nsub), used transposed
    C = X3.reshape((R * Mx, K))      # (R*Mx, K)

    # leading dimensions (row-major)
    a_ld = Nsub
    b_ld = Nsub
    c_ld = K

    # batch strides (in elements)
    a_stride = Mx * Nsub
    b_stride = K * Nsub
    c_stride = Mx * K

    gemmStridedBatched(
        queue,
        Mx, K, Nsub,     # m, n, k
        R,               # batch_count
        A, B, C,
        a_ld, b_ld, c_ld,
        a_stride, b_stride, c_stride,
        alpha=alpha,
        beta=0.0,
        a_transp=False,
        b_transp=True,
    )


class ApplyMixin:
    """Methods of SinglePhaseForwardOperator (see there for the attributes they use)."""

    def _radon_channels(self, Kb):
        """The channels the native projector computes for a batch of Kb orientations: Kb rounded up to 4 in the
        sparse modes (the PF products read only the batch's channels), all K_batch_max with the dense GEMM (which
        reads every channel)."""
        if self.pf_mode in ("sparse", "generated", "spots"):
            return -(-int(Kb) // 4) * 4
        return self.K_batch_max

    def direct(self, coeffs):
        """
        The forward operator, allocating its output.

        coeffs : NumPy array (K, Ny, Nx) (converted to C-contiguous float32 if needed), streamed
            to the GPU batch by batch, so no coefficient-sized array is allocated on the GPU;
            returns a NumPy array (N_Omega, My, N_eta, N_rings).
            Or a pyopencl array (K, Ny, Nx), C-contiguous float32; returns a pyopencl array.
        """
        if isinstance(coeffs, clarray.Array):
            data = clarray.empty(self.queue, self.data_shape, dtype=np.float32)
            self.direct_cl(coeffs, data)
            return data
        from ...optimization.streaming import streamer_for
        x = as_host(coeffs, self.coeff_shape, "coeffs")
        data = clarray.empty(self.queue, self.data_shape, dtype=np.float32)
        st = streamer_for(self)
        st.forward(x.ravel(), data)
        out = to_host(data)
        data.base_data.release()
        return out

    def direct_cl(self, coeffs, data, subset=None, accumulate=False):
        """In-place forward operator: data = PF @ Radon(coeffs).

        Parameters
        ----------
        coeffs : clarray, (K, Ny, Nx), C-contiguous float32
        data : clarray, (N_Omega, My, N_eta, N_rings), C-contiguous float32 — overwritten (with subset=m: only the rows of
            the angles of subset m, see set_omega_subsets; the other rows are left as they are). With subset=m also a
            compact array of the subset's rows only, subset_data_shape(m).
        accumulate : add A coeffs to data instead of overwriting it (a sum of operators without a scratch array).
        """
        check_device(coeffs, self.coeff_shape, "coeffs")
        data, _ = self._subset_data(data, subset)
        if accumulate:
            pass
        elif subset is None:
            data.fill(0.0)
        else:
            self.zero_subset_rows(data, subset)
        for ib, b in enumerate(self.batches):
            self._direct_batch(coeffs, b["k_start"], self.K, ib, data, subset)

    def _direct_batch(self, src, k_src, K_src, ib, data, subset=None):
        """Add the forward projection of orientation batch ib to data. The batch's coefficients
        are orientations k_src .. k_src+Kb-1 of src, a (K_src, Ny, Nx) C-order array (the full
        coefficient array, or a batch-sized staging buffer with k_src = 0). subset=m: only the
        rows of the angles of subset m."""
        b = self.batches[ib]
        k0 = b["k_start"]
        Kb = b["K_batch"]
        R = int(self.N_Omega)
        CP = int(self.N_eta * self.N_peaks)
        Kmax = self.K_batch_max
        My = self.My
        if subset is not None:
            m = self._subset(subset)
            Rm = len(self.omega_subsets[m])
            if self.projector == "fft":
                self._sub_radon[m].forward(src, k_src, Kb, self.coeffs_sino_C, Kmax)  # compact (Rm, My, Kmax)
            else:
                nch = self._radon_channels(Kb)
                self.radon.gather(src, self._img_k, k_src, Kb, Kmax, nch)
                self._sub_radon[m].forward(self._img_k, self.coeffs_sino_C, Kmax, nch)
            if self.pf_mode == "spots":
                self.pf_spots.forward(ib, self.coeffs_sino_C, Kmax, data, omegas=self._sub_omegas[m], n_rows=Rm)
                return
            sb, compact = self._pf_batch_sub(ib, True, m)
            ls, chunk = self._spmm_setup()
            kc = min(Kb, chunk)
            self._sub_k["spmm_pf_forward_sub"](
                self.queue, (-(-CP // ls) * ls, -(-My // SPMM_TY), Rm), (ls, 1, 1), self.coeffs_sino_C.data,
                sb["row_ptr_f"].data, sb["col_k"].data, sb["val_f"].data, data.data, self._sub_omegas[m].data,
                np.int32(My), np.int32(CP), np.int32(Kmax), np.int32(Kb), np.int32(kc),
                cl.LocalMemory(4 * SPMM_TY * kc), np.int32(compact), np.int32(int(data.shape[0]) < R))
            return

        # 1) Radon transform of this batch -> coeffs_sino_C (R, My, Kmax)
        if self.projector == "fft":
            self.fradon.forward(src, k_src, Kb, self.coeffs_sino_C, Kmax)
        else:
            nch = self._radon_channels(Kb)
            self.radon.gather(src, self._img_k, k_src, Kb, Kmax, nch)
            self.radon.forward(self._img_k, self.coeffs_sino_C, Kmax, nch)

        # 2) PF matrix product, accumulated into data
        if self.pf_mode == "spots":
            self.pf_spots.forward(ib, self.coeffs_sino_C, Kmax, data)
        elif self.pf_mode in ("sparse", "generated"):
            sb = self._pf_batch(ib, forward=True)
            ls, chunk = self._spmm_setup()
            kc = min(Kb, chunk)
            self.k.spmm_pf_forward_c(
                self.queue,
                (-(-CP // ls) * ls, -(-My // SPMM_TY), R),
                (ls, 1, 1),
                self.coeffs_sino_C.data,
                sb["row_ptr_f"].data,
                sb["col_k"].data,
                sb["val_f"].data,
                data.data,
                np.int32(R),
                np.int32(My),
                np.int32(CP),
                np.int32(Kmax),
                np.int32(Kb),
                np.int32(kc),
                cl.LocalMemory(4 * SPMM_TY * kc),
            )
        else:
            self._dense_pf_batch(k0, Kb)
            batched_gemm_clblast(self.queue, self.coeffs_sino_C, self._basis_batch_kmax.reshape((R, Kmax, CP)),
                                 data, R=R, M=My, K=Kmax, N=CP)

    def adjoint(self, data):
        """
        The adjoint operator, allocating its output.

        data : NumPy array (N_Omega, My, N_eta, N_rings) (converted to C-contiguous float32 if needed);
            the result is streamed to the host batch by batch, so no coefficient-sized array is
            allocated on the GPU; returns a NumPy array (K, Ny, Nx).
            Or a pyopencl array (N_Omega, My, N_eta, N_rings), C-contiguous float32; returns a pyopencl array.
        """
        if isinstance(data, clarray.Array):
            coeffs = clarray.empty(self.queue, self.coeff_shape, dtype=np.float32)
            self.adjoint_cl(data, coeffs)
            return coeffs
        from ...optimization.streaming import streamer_for
        d = to_device(self.queue, as_host(data, self.data_shape, "data"))
        out = np.empty(self.coeff_shape, np.float32)
        st = streamer_for(self)
        st.adjoint_to_host(d, out.ravel())
        d.base_data.release()
        return out

    def adjoint_cl(self, data, coeffs, subset=None):
        """
        In-place OpenCL adjoint operator.

        Parameters
        ----------
        data : clarray
            Shape (N_Omega, My, N_eta, N_rings), C-contiguous float32 (with subset=m only the rows of the angles of subset m
            are read, see set_omega_subsets; or a compact array of those rows, subset_data_shape(m))
        coeffs : clarray
            Shape (K, Ny, Nx), C-contiguous float32; overwritten
        """
        data, _ = self._subset_data(data, subset)
        check_device(coeffs, self.coeff_shape, "coeffs")

        # every orientation is written by exactly one batch
        for ib, b in enumerate(self.batches):
            self._adjoint_batch(data, ib, coeffs, b["k_start"], self.K, subset)

    def adjoint_batches_cl(self, data, out_batch, update):
        """
        The adjoint, one orientation batch at a time, without a coefficient-sized output.

        For every batch of orientations k0 .. k0+Kb-1, their part of A^T data is written to
        the first Kb * Ny * Nx elements of out_batch (a (Kb, Ny, Nx) C-order block), and then
        update(k0, Kb) is called, e.g. to enqueue a
        kernel that consumes it before the next batch overwrites it.

        Parameters
        ----------
        data : clarray, (N_Omega, My, N_eta, N_rings), C-order
        out_batch : clarray, float32, at least Nx * Ny * K_batch_max elements
        update : callable (k0, Kb)
        """
        data = check_device(data, self.data_shape, "data")
        assert out_batch.dtype == np.float32 and out_batch.size >= self.Nx * self.Ny * self.K_batch_max
        for ib, b in enumerate(self.batches):
            self._adjoint_batch(data, ib, out_batch, 0, self.K_batch_max)
            update(b["k_start"], b["K_batch"])

    def adjoint_multi_cl(self, datas, consume, row_masks=(None,), batch_done=None, pixels=None, nrhs=4, rows_per_group=12):
        """Several adjoints in one pass over the orientation batches, sharing each batch's PF matrix.

        For every orientation batch k0 .. k0+Kb-1 the PF matrix is made once (stored, or generated once) and its
        transpose applied to every array in ``datas`` (all angle rows; ``nrhs`` arrays per launch, reading the PF
        entries once for all of them); each product is then back-projected once per entry of ``row_masks`` (None: all
        rows; else an (N_Omega,) bool array of the rows that count) and handed to ``consume(i, s, k0, Kb, block)``:
        data array i, row mask s. ``batch_done(k0, Kb)`` follows every batch.

        pixels None: block = the batch image (Nx*Ny, K_batch_max), pixel-major (block[p, k], pixel p = x + Nx*y,
        columns k < Kb valid). pixels = (npix,) flat pixel indices: only these pixels are back-projected, block =
        (K_batch_max, npix) orientation-major (block[k, s] for pixel pixels[s], rows k < Kb valid), and the angles
        outside a mask are skipped instead of zeroed. Blocks are overwritten by the next batch.

        consume(i, s, ...) receives the values adjoint_cl(datas[i] with the rows outside mask s set to zero) has for
        these orientations (and pixels), bitwise: the PF product of an angle row depends only on that row's data and is
        summed in the same order for any nrhs / rows_per_group, and the other rows reach the back-projection as zeros
        (or are skipped, which adds the same nothing).

        Needs pf_mode "sparse" or "generated", the native projector and the (K, Ny, Nx) coefficient layout.
        """
        if self.pf_mode not in ("sparse", "generated") or self.projector != "native" \
                or getattr(self, "coefficient_layout", "dense") != "dense":
            raise NotImplementedError("adjoint_multi_cl needs pf_mode 'sparse' or 'generated', the native projector and "
                                      "the (K, Ny, Nx) coefficient layout" + self._sparse_only_hint())
        for d in datas:
            d = check_device(d, self.data_shape, "data")
        R, My, Kmax = int(self.N_Omega), int(self.My), self.K_batch_max
        CP = int(self.N_eta * self.N_peaks)
        alpha = R / np.pi
        q = self.queue
        masks = []
        for m in row_masks:
            if m is None:
                masks.append(None)
                continue
            m = np.asarray(m, dtype=bool).reshape(-1)
            if m.size != R:
                raise ValueError(f"a row mask needs {R} entries (one per rotation angle), not {m.size}")
            masks.append(m)
        nrhs = max(1, min(int(nrhs), 4, len(datas)))
        tym = max(1, int(rows_per_group))
        if getattr(self, "_spmm_multi", None) is None:
            self._spmm_multi = {}
        key = (nrhs, tym)
        if key not in self._spmm_multi:
            src = (Path(__file__).parent.parent.joinpath("spmm_multi.cl")).read_text()
            prg = cl.Program(self.ctx, src).build(options=[f"-DNRHS={nrhs}", f"-DTYM={tym}"])
            kern = cl.Kernel(prg, "spmm_pf_adjoint_multi")
            ls = min(512, kern.get_work_group_info(cl.kernel_work_group_info.WORK_GROUP_SIZE, q.device))
            ls = max(32, 1 << (ls.bit_length() - 1))
            jc = max(32, min(CP, (min(44 * 1024, q.device.local_mem_size - 4096) // 4) // (nrhs * tym)))
            self._spmm_multi[key] = (kern, min(ls, 256), jc)
        kern, ls_m, jc_m = self._spmm_multi[key]
        sinos = [self.coeffs_sino_C] + [clarray.empty(q, self.coeffs_sino_C.shape, np.float32) for _ in range(nrhs - 1)]
        yr = None
        if pixels is not None:
            pix = clarray.to_device(q, np.ascontiguousarray(pixels, dtype=np.int32))
            npix = int(pix.size)
            # detector positions the listed pixels can read at each angle (with a margin of 3 bins: a superset of the
            # kernel's taps); the products of the other positions are never read, so they are not computed
            if getattr(self, "_geo_host", None) is None or self._geo_host[0] is not self.radon:
                self._geo_host = (self.radon, self.radon.geo_gpu.get().reshape(-1, 4).astype(np.float64))
            geo = self._geo_host[1]
            pxy = np.asarray(pixels, np.int64)
            xs, ys = (pxy % int(self.Nx)).astype(np.float64), (pxy // int(self.Nx)).astype(np.float64)
            t = geo[:, :1] * xs[None] + geo[:, 1:2] * ys[None] + geo[:, 2:3]
            hw = 0.5 * (1.0 + np.maximum(np.abs(geo[:, 0]), np.abs(geo[:, 1])))
            lo = np.floor(t.min(axis=1) - np.maximum(hw, 1.0)) - 3
            hi = np.floor(t.max(axis=1) + np.maximum(hw, 1.0)) + 3
            yr = clarray.to_device(q, np.ascontiguousarray(np.stack([np.clip(lo, 0, My - 1), np.clip(hi, 0, My - 1)], 1).astype(np.int32)))
            rows = [clarray.to_device(q, (np.arange(R) if m is None else np.nonzero(m)[0]).astype(np.int32)) for m in masks]
            n_rows = [R if m is None else int(m.sum()) for m in masks]
            blocks = [[clarray.empty(q, (Kmax * npix,), np.float32) for _ in masks] for _ in range(nrhs)]
        else:
            sino_m = None
            if any(m is not None for m in masks):
                from pyopencl.elementwise import ElementwiseKernel
                if getattr(self, "_k_mask_rows", None) is None:
                    self._k_mask_rows = ElementwiseKernel(self.ctx, "float *out, const float *inp, const char *keep, const long row",
                                                          "out[i] = keep[i / row] ? inp[i] : 0.0f;", "mask_rows")
                sino_m = clarray.empty(q, self.coeffs_sino_C.shape, np.float32)
            masks_d = [None if m is None else clarray.to_device(q, m.astype(np.int8)) for m in masks]
        for ib, b in enumerate(self.batches):
            k0, Kb = b["k_start"], b["K_batch"]
            sb = self._pf_batch(ib, forward=False)          # made once for all the data arrays of this batch
            for g0 in range(0, len(datas), nrhs):
                group = list(range(g0, min(g0 + nrhs, len(datas))))
                ds = [datas[group[min(n, len(group) - 1)]].data for n in range(4)]
                ss = [sinos[min(n, len(group) - 1)].data for n in range(4)]
                if len(group) < nrhs:                       # a short last group: a kernel for its size
                    kk = (len(group), tym)
                    if kk not in self._spmm_multi:
                        src = (Path(__file__).parent.parent.joinpath("spmm_multi.cl")).read_text()
                        prg = cl.Program(self.ctx, src).build(options=[f"-DNRHS={len(group)}", f"-DTYM={tym}"])
                        k2 = cl.Kernel(prg, "spmm_pf_adjoint_multi")
                        jc2 = max(32, min(CP, (min(44 * 1024, q.device.local_mem_size - 4096) // 4) // (len(group) * tym)))
                        self._spmm_multi[kk] = (k2, ls_m, jc2)
                    kern_g, ls_g, jc_g = self._spmm_multi[kk]
                else:
                    kern_g, ls_g, jc_g = kern, ls_m, jc_m
                kern_g(q, (-(-Kb // ls_g) * ls_g, -(-My // tym), R), (ls_g, 1, 1), *ds, sb["row_ptr_a"].data,
                       sb["col_j"].data, sb["val_a"].data, *ss, np.int32(R), np.int32(My), np.int32(Kb), np.int32(CP),
                       np.int32(Kmax), np.float32(alpha), np.int32(jc_g), cl.LocalMemory(4 * len(group) * tym * jc_g),
                       (yr if yr is not None else sb["row_ptr_a"]).data, np.int32(yr is not None))
                for n, i in enumerate(group):
                    for s_, m in enumerate(masks):
                        if pixels is not None:
                            self.radon.backward_list(sinos[n], blocks[n][s_], pix, rows[s_], n_rows[s_], Kmax, Kb)
                            consume(i, s_, k0, Kb, blocks[n][s_])
                        else:
                            src_ = sinos[n]
                            if m is not None:
                                self._k_mask_rows(sino_m, sinos[n], masks_d[s_], np.int64(My * Kmax))
                                src_ = sino_m
                            self.radon.backward(src_, self._img_k, Kmax)
                            consume(i, s_, k0, Kb, self._img_k)
            if batch_done is not None:
                batch_done(k0, Kb)
        for a_ in sinos[1:]:
            a_.base_data.release()
        if pixels is not None:
            for row in blocks:
                for a_ in row:
                    a_.base_data.release()
        elif sino_m is not None:
            sino_m.base_data.release()

    def _adjoint_batch(self, data, ib, target, k_target, K_target, subset=None):
        """A^T data for orientation batch ib, written to orientations k_target .. k_target+Kb-1
        of target, a (K_target, Ny, Nx) C-order array. subset=m: A_m^T (the rows of the angles of
        subset m)."""
        b = self.batches[ib]
        k0 = b["k_start"]
        Kb = b["K_batch"]
        Kmax = self.K_batch_max
        R = self.N_Omega
        CP = int(self.N_eta * self.N_peaks)
        My = self.My
        alpha = R / np.pi
        if subset is not None:
            m = self._subset(subset)
            Rm = len(self.omega_subsets[m])
            if self.pf_mode == "spots":
                self.pf_spots.adjoint(ib, data, self.coeffs_sino_C, Kmax, alpha, omegas=self._sub_omegas[m], n_rows=Rm)
            else:
                sb, compact = self._pf_batch_sub(ib, False, m)
                ls, chunk = self._spmm_setup()
                jc = min(CP, chunk)
                self._sub_k["spmm_pf_adjoint_sub"](
                    self.queue, (-(-Kb // ls) * ls, -(-My // SPMM_TY), Rm), (ls, 1, 1), data.data, sb["row_ptr_a"].data,
                    sb["col_j"].data, sb["val_a"].data, self.coeffs_sino_C.data, self._sub_omegas[m].data, np.int32(My),
                    np.int32(Kb), np.int32(CP), np.int32(Kmax), np.float32(alpha), np.int32(jc),
                    cl.LocalMemory(4 * SPMM_TY * jc), np.int32(compact), np.int32(int(data.shape[0]) < R))
            if self.projector == "fft":
                self._sub_radon[m].backward(self.coeffs_sino_C, Kmax, target, k_target, Kb)
            else:
                nch = self._radon_channels(Kb)
                self._sub_radon[m].backward(self.coeffs_sino_C, self._img_k, Kmax, nch)
                self.radon.scatter(self._img_k, target, k_target, Kb, Kmax, nch)
            return

        # 1) PF^T product -> coeffs_sino_C (R, My, Kmax)
        if self.pf_mode == "spots":
            self.pf_spots.adjoint(ib, data, self.coeffs_sino_C, Kmax, alpha)
        elif self.pf_mode in ("sparse", "generated"):
            sb = self._pf_batch(ib, forward=False)
            ls, chunk = self._spmm_setup()
            jc = min(CP, chunk)
            self.k.spmm_pf_adjoint_c(
                self.queue,
                (-(-Kb // ls) * ls, -(-My // SPMM_TY), R),
                (ls, 1, 1),
                data.data,
                sb["row_ptr_a"].data,
                sb["col_j"].data,
                sb["val_a"].data,
                self.coeffs_sino_C.data,
                np.int32(R),
                np.int32(My),
                np.int32(Kb),
                np.int32(CP),
                np.int32(Kmax),
                np.float32(alpha),
                np.int32(jc),
                cl.LocalMemory(4 * SPMM_TY * jc),
            )
        else:
            self._dense_pf_batch(k0, Kb)
            # batched gemm with the PF batch transposed on the fly; overwrites coeffs_sino_C
            batched_gemm_adj_clblast(self.queue, data, self._basis_batch_kmax.reshape((R, Kmax, CP)),
                                     self.coeffs_sino_C, R, My, CP, Kmax, alpha)

        # 2) backprojection into the target
        if self.projector == "fft":
            self.fradon.backward(self.coeffs_sino_C, Kmax, target, k_target, Kb)
        else:
            nch = self._radon_channels(Kb)
            self.radon.backward(self.coeffs_sino_C, self._img_k, Kmax, nch)
            self.radon.scatter(self._img_k, target, k_target, Kb, Kmax, nch)
