"""The README's basic usage (also the documentation's "First reconstruction", which includes it) runs as written on
the example data. One test in this file: the snippet creates its own OpenCL context (one per process on the GPU
queues)."""
import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _basic_usage():
    text = (ROOT / "README.md").read_text()
    block = re.search(r"<!-- basic-usage:start -->\s*```python\n(.*?)```\s*<!-- basic-usage:end -->", text, re.S)
    assert block, "README.md: the basic-usage block between its markers is missing"
    return block.group(1)


def test_readme_basic_usage(monkeypatch):
    pytest.importorskip("pyopencl")
    pytest.importorskip("h5py")
    if not (ROOT / "examples" / "simulated" / "example_data.h5").exists():
        pytest.skip("example data not present")
    try:
        import pyopencl as cl
        if not any(p.get_devices() for p in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except Exception:
        pytest.skip("no OpenCL device")
    monkeypatch.chdir(ROOT)                       # the snippet runs from the repository root
    namespace = {}
    exec(compile(_basic_usage(), "README.md (basic usage)", "exec"), namespace)
    x, op, b, prediction = (namespace[k] for k in ("x", "op", "b", "prediction"))
    assert x.shape == op.coeff_shape and np.all(x >= 0)
    assert prediction.shape == b.shape
    misfit = np.linalg.norm(prediction - b) / np.linalg.norm(b)
    # x = 0 gives 1; 0.931 measured (V100, 2026-12-04): 2-degree kernels on a random 3-degree grid reproduce the sharp
    # simulated spots (98 % of the data are zero) only roughly in L2
    assert misfit < 0.97, misfit
