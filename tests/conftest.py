"""Shared test set-up: release the OpenCL context of every finished test. Each test creates its own context (about
300 MB of device memory on NVIDIA), and pyopencl's per-context kernel caches (pyopencl.array operations) keep it
alive, so the contexts piled up until late tests found too little free memory for their default sparse-PF budget.
DIFFRACTOM_TEST_MEMLOG=<file>: append this process's GPU memory (nvidia-smi, MiB) after every test."""
import gc
import os
import subprocess

import pytest

def cl_context():
    """The process's default OpenCL context and queue (diffractom.utils.context), which operators built without
    ctx/queue also use: the GPU queues run in exclusive_process mode, which allows a single context per device, so a
    test creating a context of its own after another is still alive would fail (and was skipped as "no OpenCL
    device")."""
    pytest.importorskip("pyopencl")
    from diffractom.utils.context import default_context
    try:
        return default_context()
    except Exception:
        pytest.skip("no OpenCL device")


@pytest.fixture(autouse=True)
def _release_device_memory(request):
    yield
    try:
        import pyopencl.tools
        pyopencl.tools.clear_first_arg_caches()
    except ImportError:
        pass
    gc.collect()
    log = os.environ.get("DIFFRACTOM_TEST_MEMLOG")
    if log:
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            mib = sum(int(l.split(",")[1]) for l in out.splitlines() if l.split(",")[0].strip() == str(os.getpid()))
        except Exception as e:  # noqa: BLE001
            mib = f"? {e}"
        with open(log, "a") as f:
            f.write(f"{request.node.nodeid}\t{mib}\n")


_SLOW = os.path.join(os.path.dirname(__file__), "slow_tests.txt")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow on a CPU (tests/slow_tests.txt); the CPU CI job skips them "
                                       "with -m 'not slow'")


def pytest_collection_modifyitems(config, items):
    """Mark the tests listed in slow_tests.txt (node ids relative to tests/, a file or a test
    without its parameters; # comments) as slow."""
    try:
        with open(_SLOW) as f:
            prefixes = tuple(l.split("#")[0].strip() for l in f if l.split("#")[0].strip())
    except OSError:
        return
    for item in items:
        nodeid = item.nodeid.removeprefix("tests/")
        if any(nodeid == p or nodeid.startswith((p + "::", p + "[")) for p in prefixes):
            item.add_marker(pytest.mark.slow)
