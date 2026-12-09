"""op.resolved(), solver.resolved() and diffractom.provenance(): every "auto" option recorded with what it became, the
replay arguments reproduce the result-affecting choices under another memory budget (another machine), and the
records are JSON."""
import json
import logging

import numpy as np
import pytest

FIELDS = {"requested", "used", "reason", "affects_results"}


def _context():
    from conftest import cl_context
    return cl_context()


def _op(**kw):
    from diffractom import OrientationSet, SinglePhaseForwardOperator
    from test_pf_spots import _setup
    ctx, queue = _context()
    cfg, mat, mats = _setup()
    grid = OrientationSet.from_matrices(mats, np.deg2rad(4.0))
    kw.setdefault("sparse_batch_max", 8)
    return SinglePhaseForwardOperator(cfg=cfg, material=mat, grid=grid, ctx=ctx, queue=queue, **kw)


def _x(op, seed=0):
    return np.random.default_rng(seed).uniform(0, 1, op.coeff_shape).astype(np.float32)


def _check_entries(rec):
    for name, e in rec.items():
        if name != "replay":
            assert set(e) >= FIELDS, name
            assert isinstance(e["affects_results"], bool) and e["reason"], name


def test_operator_resolved_lists_every_auto_option():
    op = _op()
    rec = op.resolved()
    assert {"normalized", "quadrature", "projector", "radon_tiled", "reserve_coefficient_arrays", "max_gb",
            "sparse_max_gb", "pf_mode", "pf_storage", "replay"} <= set(rec)
    _check_entries(rec)
    for name in ("normalized", "quadrature", "projector", "reserve_coefficient_arrays", "pf_mode"):
        assert rec[name]["requested"] == "auto"
    assert rec["pf_mode"]["used"] == op.pf_mode and rec["projector"]["used"] == "native"
    assert rec["normalized"]["used"] is True              # a material without atoms
    assert rec["radon_tiled"]["used"] == {"forward": None, "backward": None}   # timed at the first call
    op.direct(_x(op))
    assert op.resolved()["radon_tiled"]["used"]["forward"] is not None
    assert rec["replay"] == {"pf_mode": op.pf_mode, "projector": "native", "normalized": True,
                             "quadrature": rec["quadrature"]["used"], "max_gb": op.pf_batch_max_gb}
    json.dumps(rec)


def test_replay_gives_the_same_choices_and_outputs_on_another_machine(monkeypatch, caplog):
    from diffractom.operators.single_phase import pf_matrix
    caplog.set_level(logging.INFO, logger="diffractom")
    a = _op(max_gb=1e-4)
    rec = a.resolved()
    assert rec["pf_mode"]["used"] == "sparse" and rec["pf_storage"]["used"] == "both"
    assert "free device memory" in rec["sparse_max_gb"]["reason"] or "total device memory" in rec["sparse_max_gb"]["reason"]
    assert any("pf_mode='auto' chose 'sparse'" in r.getMessage() for r in caplog.records)
    replay = json.loads(json.dumps(rec["replay"]))            # as read back from a provenance file
    x = _x(a)
    ya, xa = a.direct(x), a.adjoint(a.direct(x))
    sizes = rec["pf_storage"]["sizes_gb"]

    # another machine: 1 GB free leaves no sparse budget, and auto computes the PF from spots
    monkeypatch.setattr(pf_matrix, "free_device_bytes", lambda device: 1024**3)
    b = _op(max_gb=1e-4)
    rb = b.resolved()
    assert rb["pf_mode"]["used"] == "spots" and rb["sparse_max_gb"]["used"] == 0.0
    assert "spots" in rb["pf_mode"]["reason"]
    assert any("pf_mode='auto' chose 'spots'" in r.getMessage() and "pf_mode='spots'" in r.getMessage()
               for r in caplog.records)
    assert not np.array_equal(b.direct(x), ya)

    # the replay arguments there: the same PF mode (stored as far as that budget allows) and the same outputs
    for budget, storage in ((None, "both"), (0.5 * (sizes["adjoint_gb"] + sizes["both_gb"]), "adjoint")):
        kw = {} if budget is None else {"sparse_max_gb": budget}
        if budget is None:
            monkeypatch.undo()
        c = _op(**replay, **kw)
        rc = c.resolved()
        assert rc["pf_mode"]["used"] == "sparse" and rc["pf_storage"]["used"] == storage
        assert rc["replay"] == replay and c.quadrature == a.quadrature
        assert np.array_equal(c.direct(x), ya) and np.array_equal(c.adjoint(ya), xa)
    # generated batches (what a machine with less memory would use): the same products too
    g = _op(**{**replay, "pf_mode": "generated"})
    assert g.resolved()["pf_storage"]["used"] == "none"
    assert np.array_equal(g.direct(x), ya) and np.array_equal(g.adjoint(ya), xa)
    # spots replayed: spots
    s = _op(**rb["replay"])
    assert s.pf_mode == "spots" and np.array_equal(s.direct(x), b.direct(x))


def test_given_options_are_recorded_as_given():
    from diffractom import QuadratureRule
    rule = QuadratureRule(2, 1, 1, 1)
    op = _op(pf_mode="generated", projector="native", quadrature=rule, normalized=True, reserve_coefficient_arrays=0,
             sparse_max_gb=0.5)
    rec = op.resolved()
    assert rec["pf_mode"]["requested"] == "generated" and rec["pf_mode"]["reason"] == "pf_mode='generated' given"
    assert rec["quadrature"]["used"] == {"p_omega": 2, "k_omega": 1, "p_eta": 1, "k_eta": 1}
    assert rec["normalized"]["reason"] == "given" and rec["reserve_coefficient_arrays"]["used"] == 0
    assert rec["sparse_max_gb"]["used"] == 0.5 and rec["sparse_max_gb"]["reason"].startswith("given")


def _counts(op):
    b = 200 * op.direct(_x(op, 1))
    return np.random.default_rng(2).poisson(b).astype(np.float32)


def test_solver_resolved_and_replay():
    from diffractom import FISTA, OSEM, PDHG, SPDHG, LeastSquares, Poisson, provenance
    op = _op()
    b = _counts(op)
    s = SPDHG(op, Poisson(b), subsets=3)
    r0 = s.resolved()
    assert r0["rho"]["requested"] == "auto" and r0["rho"]["used"] is None and r0["replay"] == {}
    x = s.run(2)
    r = s.resolved()
    _check_entries(r)
    assert r["rho"]["used"] == s.rho_used and r["replay"] == {"rho": s.rho_used}
    assert r["subsets"]["used"] == 3 and r["seed"]["used"] == 0 and r["resident"]["used"]
    assert r["diagnostics_interval"]["used"] == "at the end"
    assert np.array_equal(SPDHG(op, Poisson(b), subsets=3, **r["replay"]).run(2), x)
    # resident is memory only: streamed and resident coefficient arrays, the same iterates
    xs = SPDHG(op, Poisson(b), subsets=3, resident="none").run(2)
    xr = SPDHG(op, Poisson(b), subsets=3, resident="all").run(2)
    assert np.array_equal(xs, xr) and np.array_equal(xr, x)

    o = OSEM(op, Poisson(b), subsets=3)
    xo = o.run(2)
    ro = o.resolved()
    _check_entries(ro)
    assert ro["resident"]["used"] in ("all", "none") and ro["store_sensitivities"]["used"] is not None
    assert ro["replay"] == {} and ro["diagnostics_interval"]["used"].startswith("none")
    assert np.array_equal(OSEM(op, Poisson(b), subsets=3, store_sensitivities=False).run(2), xo)

    f = FISTA(op, LeastSquares(b))
    rf = f.resolved()
    assert rf["L"]["requested"] == "auto" and rf["replay"] == {"L": f.L}
    xf = f.run(3)
    assert np.array_equal(FISTA(op, LeastSquares(b), **rf["replay"]).run(3), xf)

    p = PDHG(op, Poisson(b))
    xp = p.run(3)
    rp = p.resolved()
    assert rp["replay"] == {"rho": p.rho_used}
    assert np.array_equal(PDHG(op, Poisson(b), **rp["replay"]).run(3), xp)

    rec = provenance(op, s, o, f, p, data=np.float32(1.5), note="test")
    text = json.dumps(rec)
    assert [o_["type"] for o_ in rec["objects"]] == ["SinglePhaseForwardOperator", "SPDHG", "OSEM", "FISTA", "PDHG"]
    assert rec["devices"] and rec["devices"][0]["name"] and rec["extra"] == {"data": 1.5, "note": "test"}
    assert rec["diffractom"] and rec["numpy"] == np.__version__ and "pf_mode" in text
    assert rec["git"] is None or len(rec["git"]["commit"]) == 40


def test_wrappers_and_local_operator():
    from diffractom import RayFactorOperator, SumOperator, provenance
    from test_local_spots import _local
    a, b = _op(), _op(pf_mode="spots")
    rs = SumOperator([a, b]).resolved()
    assert [r["pf_mode"]["used"] for r in rs["operators"]] == [a.pf_mode, "spots"]
    assert RayFactorOperator(a).resolved() == a.resolved()
    loc = _local("auto")
    rl = loc.resolved()
    _check_entries(rl)
    assert rl["pf_adjoint_kernel"]["used"] == "coop" and rl["pf_mode"]["used"] in ("sparse", "generated")
    assert rl["projector"]["requested"] == "native" and "radon_tiled" not in rl
    json.dumps(provenance(SumOperator([a, b]), loc))


def test_jsonable_and_no_resolved():
    from diffractom import provenance
    from diffractom.utils.provenance import jsonable
    assert jsonable({"a": np.arange(3), 1: (np.float32(2), np.bool_(True))}) == {"a": [0, 1, 2], "1": [2.0, True]}
    with pytest.raises(TypeError, match="resolved"):
        provenance(object())


def test_verbose_prints_the_machine_choice_and_sparse_names_generated(capsys):
    a = _op(verbose=True)
    assert "pf_mode='auto' chose" in capsys.readouterr().out
    replay = a.resolved()["replay"]
    with pytest.raises(MemoryError, match="pf_mode='generated'"):
        _op(**replay, sparse_max_gb=1e-9)


@pytest.mark.parametrize("loss", ["poisson", "least_squares"])
def test_osem_streamed_equals_resident_from_flat_start(loss):
    from diffractom import OSEM, LeastSquares, Poisson
    op = _op(max_gb=1e-4)                     # several orientation batches: the streamed start sums per batch
    assert len(op.batches) > 1
    b = _counts(op)
    L = Poisson(b) if loss == "poisson" else LeastSquares(b)
    runs = {}
    for res in ("all", "none"):
        o = OSEM(op, L, subsets=3, resident=res)
        runs[res] = (o.run(3), o.engine.start_floor_used, o.engine.memory_plan["streamed"])
    assert runs["all"][2] is False and runs["none"][2] is True
    assert runs["none"][1] == runs["all"][1]
    assert np.array_equal(runs["none"][0], runs["all"][0])
