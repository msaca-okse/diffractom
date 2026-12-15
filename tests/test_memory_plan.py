"""diffractom.memory: memory plans of the solvers, checked before a run. The dry run (solver.plan_memory) gives the
plan the run then uses (same decisions, same buffers), allocates nothing, plans for another device, and a plan that
does not fit names the buffers and the limit (free memory or the largest single buffer)."""
import numpy as np
import pytest

from diffractom.memory import GB, Device, MemoryPlan, dry

from test_osem_memory import _setup


def test_plan_bookkeeping():
    """Totals, the largest buffer, both limits, the MemoryError carrying the plan; no GPU needed."""
    dev = Device(total=10 * GB, max_alloc=2 * GB, free=None, name="toy")
    p = MemoryPlan("toy solver", dev, held=1 * GB, margin_gb=1.0)
    p.add("data", int(1.5 * GB)).add("coefficients", GB // 2, 3).add("empty", 0)
    assert len(p.buffers) == 2 and p.need == 3 * GB and p.largest.name == "data"
    assert p.available == 8 * GB and p.fits and "fits" in str(p)
    p.add("too large", 3 * GB)
    assert not p.fits and any("largest buffer" in s for s in p.problems())
    with pytest.raises(MemoryError) as err:
        p.check(hint="bin the data")
    assert err.value.plan is p and "bin the data" in str(err.value) and "too large" in str(err.value)
    assert dry(p.check) is p
    q = MemoryPlan("toy", Device(total=4 * GB, max_alloc=4 * GB, free=2 * GB), margin_gb=0.5)
    q.add("a", GB).add("b", GB)
    assert q.available == int(1.5 * GB) and not q.fits and "needs 2.00 GB" in q.problems()[0]


def test_named_devices():
    v = Device.named("V100-16")
    assert v.max_alloc == v.total // 4 and v.free == v.total
    with pytest.raises(KeyError):
        Device.named("no such gpu")


def _decisions(plan):
    return {k: v for k, v in dict(plan).items() if not k.endswith("_gb")}


@pytest.mark.parametrize("subsets,opts", [(4, {}), (None, {}), (4, {"compact": False}), (4, {"resident": "none"})])
def test_osem_dry_run_is_the_run_plan(subsets, opts):
    """OSEM.plan_memory before a run = the plan the run makes (decisions and buffers), and the dry run allocates
    nothing on the device (no streamer)."""
    from diffractom import OSEM, Poisson
    op, b, _ = _setup()
    em = OSEM(op, Poisson(b, gain=0.05), subsets=subsets, **opts)
    had_streamer = getattr(op, "_streamer", None) is not None
    plan = em.plan_memory()
    assert (getattr(op, "_streamer", None) is not None) == had_streamer
    assert plan.fits
    em.run(1)
    run_plan = em.engine.memory_plan
    assert _decisions(plan) == _decisions(run_plan)
    assert [(b_.name, b_.nbytes, b_.count) for b_ in plan.buffers] == \
        [(b_.name, b_.nbytes, b_.count) for b_ in run_plan.buffers]


def test_osem_plan_for_a_smaller_device():
    """A plan for a device too small for the data arrays: returned (not raised) by the dry run, with the reason;
    the run on such a device raises MemoryError before it starts."""
    from diffractom import OSEM, Poisson
    op, b, _ = _setup()
    data = 4 * int(np.prod(op.data_shape))
    small = Device(total=int(2 * GB), max_alloc=data // 2, free=int(2 * GB), name="small")
    em = OSEM(op, Poisson(b, gain=0.05), subsets=None)
    plan = em.plan_memory(device=small)
    assert not plan.fits and any("largest buffer" in s for s in plan.problems())
    from diffractom.memory import MARGIN_GB
    full = em.plan_memory()
    total = full.held + int(MARGIN_GB * GB) + full.need // 2          # half the run's need left after the margin
    tiny = Device(total=total, max_alloc=total, free=total, name="tiny")
    plan = em.plan_memory(device=tiny)
    assert not plan.fits and "tiny" in str(plan)


def test_spdhg_dry_run_matches_the_run():
    """SPDHG.plan_memory: the data plan the run checks (same buffers) and, with ample memory, every coefficient
    array resident as the run decides."""
    from diffractom import SPDHG, Poisson
    op, b, _ = _setup()
    s = SPDHG(op, Poisson(b, gain=0.05))
    plan = s.plan_memory()
    assert plan.fits
    s.run(1)
    run_plan = s.engine.memory_plan
    assert plan["data_gb"] == run_plan["data_gb"]
    assert [(b_.name, b_.nbytes) for b_ in run_plan.buffers] == [(b_.name, b_.nbytes) for b_ in plan.buffers][:len(run_plan.buffers)]
    assert plan["resident"] == tuple(s.engine.resident_used)


def test_sparse_osem_dry_run():
    from diffractom import OSEM, Poisson
    from diffractom.optimization.sparse_counts import SparseCounts
    op, b, _ = _setup()
    sb = SparseCounts.from_dense(b)
    em = OSEM(op, Poisson(sb, gain=0.05), subsets=2)
    plan = em.plan_memory()
    em.run(1)
    assert _decisions(plan) == _decisions(em.engine.memory_plan)
