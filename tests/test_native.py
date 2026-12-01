"""pytest entry point for the native C++ evaluator parity tests.

Skipped when the native library has not been built (see README, "Native CPU evaluator").
"""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_native_tests import load_suite  # noqa: E402

_module, _ = load_suite()
if not Path(_module.LIB).exists():
    pytest.skip(f'native library not built ({_module.LIB})', allow_module_level=True)


class TestNativeParity(_module.NativeTests):
    """Native results match the Python reference implementation."""
