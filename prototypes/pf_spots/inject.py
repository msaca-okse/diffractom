"""Put a PF matrix computed elsewhere (COO on the host) into a sparse-mode operator (both CSRs of every batch), and read
an operator's stored PF matrix back as COO. For the model checks of the spot prototype."""
import numpy as np
import pyopencl.array as clarray


def coo_from_npz(path):
    z = np.load(path)
    R, K, C, P = (int(s) for s in z["shape"])
    idx = z["idx"].astype(np.int64)
    r = idx // (K * C * P)
    rest = idx % (K * C * P)
    k = rest // (C * P)
    j = rest % (C * P)
    return (R, K, C, P), r, k, j, z["val"].astype(np.float32)


def inject_sparse(op, r, k, j, val):
    """Replace the stored PF matrix of a pf_mode='sparse' operator (both CSRs stored) by the entries (r, k, j, val),
    j = c * N_rings + ring."""
    if op.pf_mode != "sparse" or any(sb is None or "row_ptr_f" not in sb for sb in op.sparse_batches):
        raise ValueError("needs pf_mode 'sparse' with both CSRs of every batch stored")
    q = op.queue
    R, CP = int(op.N_Omega), int(op.N_eta * op.N_peaks)
    order = np.argsort(k, kind="stable")
    r, k, j, val = r[order], k[order], j[order], val[order]
    nnz = 0
    for ib, b in enumerate(op.batches):
        k0, Kb = int(b["k_start"]), int(b["K_batch"])
        lo, hi = np.searchsorted(k, [k0, k0 + Kb])
        rb, kb, jb, vb = r[lo:hi], k[lo:hi] - k0, j[lo:hi], val[lo:hi]
        new = {}
        for kind, row, col, nrows in (("f", rb * CP + jb, kb, R * CP), ("a", rb * Kb + kb, jb, R * Kb)):
            key = row * (Kb if kind == "f" else CP) + col
            o = np.argsort(key, kind="stable")
            ptr = np.zeros(nrows + 1, np.int64)
            np.cumsum(np.bincount(row, minlength=nrows), out=ptr[1:])
            n = max(len(o), 1)
            cols = np.zeros(n, np.uint16)
            vals = np.zeros(n, np.float32)
            cols[:len(o)] = col[o]
            vals[:len(o)] = vb[o]
            new["row_ptr_" + kind] = clarray.to_device(q, ptr.astype(np.int32))
            new["col_k" if kind == "f" else "col_j"] = clarray.to_device(q, cols)
            new["val_" + kind] = clarray.to_device(q, vals)
        for a in op.sparse_batches[ib].values():
            a.base_data.release()
        op.sparse_batches[ib] = new
        nnz += len(rb)
    op.sparse_nnz = nnz
    op.sparse_fill = nnz / (R * op.K * CP)
    q.finish()


def coo_from_operator(op):
    """The stored PF matrix of a sparse-mode operator as (r, k, j, val) from the adjoint CSRs."""
    R, CP = int(op.N_Omega), int(op.N_eta * op.N_peaks)
    out = []
    for b, sb in zip(op.batches, op.sparse_batches):
        k0, Kb = int(b["k_start"]), int(b["K_batch"])
        ptr = sb["row_ptr_a"].get().astype(np.int64)
        n = int(ptr[-1])
        row = np.repeat(np.arange(R * Kb), np.diff(ptr))
        out.append((row // Kb, row % Kb + k0, sb["col_j"].get()[:n].astype(np.int64), sb["val_a"].get()[:n]))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(4))
