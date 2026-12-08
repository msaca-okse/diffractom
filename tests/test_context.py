"""The default device choice (utils/context.choose_device): a vendor GPU before PoCL's GPU before a CPU, and a
warning only when it falls back to a CPU. Fake devices: no OpenCL needed beyond the import."""
import warnings

import pytest

cl = pytest.importorskip("pyopencl")
from diffractom.utils.context import choose_device, device_rank  # noqa: E402


class _Platform:
    def __init__(self, name):
        self.name = name


class _Device:
    def __init__(self, name, kind, platform):
        self.name, self.type, self.platform = name, kind, _Platform(platform)


POCL = "Portable Computing Language"
CPU = _Device("cpu-haswell", cl.device_type.CPU, POCL)
POCL_GPU = _Device("Tesla V100 (via CUDA)", cl.device_type.GPU, POCL)
NV_GPU = _Device("Tesla V100", cl.device_type.GPU, "NVIDIA CUDA")
INTEL_CPU = _Device("Intel CPU", cl.device_type.CPU, "Intel(R) OpenCL")


def test_ranks():
    assert [device_rank(d) for d in (NV_GPU, POCL_GPU, CPU, INTEL_CPU)] == [0, 1, 2, 2]


@pytest.mark.parametrize("devices, expected", [
    ([CPU, POCL_GPU, NV_GPU], NV_GPU),   # PoCL listed first (its CUDA device too): the NVIDIA driver's GPU wins
    ([CPU, POCL_GPU], POCL_GPU),
    ([NV_GPU, CPU], NV_GPU),
])
def test_gpu_preferred_without_warning(devices, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert choose_device(devices) is expected


def test_cpu_only_warns():
    with pytest.warns(RuntimeWarning, match="runs on the CPU"):
        assert choose_device([CPU, INTEL_CPU]) is CPU


def test_no_device():
    with pytest.raises(RuntimeError, match="no OpenCL device"):
        choose_device([])
