# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
import gc

import pytest


@pytest.fixture(autouse=True)
def _default_quant_backend():
    """Tests that install kernel requests must not leak them into the next test."""
    yield
    from freetoken.layers.quantization import QuantBackend, set_quant_backend

    set_quant_backend(QuantBackend())


_unwound = False


def pytest_runtest_logreport(report):
    """A test that skips or fails inside its body leaves its objects in the traceback's reference cycle."""
    global _unwound
    _unwound |= report.when == "call" and not report.passed


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    # collected later, during a CUDA graph capture of another test, their pinned memory would invalidate that capture
    global _unwound
    if _unwound:
        gc.collect()
        _unwound = False
