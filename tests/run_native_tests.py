"""Run the native C++ evaluator parity tests from the command line.

    python -B tests/run_native_tests.py [--library build/native/libe1_native.so]

Without --library, $DEFORMSOLID_NATIVE_LIB or the default build folder is used.
`pytest` runs the same tests through tests/test_native.py.
"""
from pathlib import Path
import argparse
import importlib.util
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
E1 = ROOT / 'course_project' / 'gpu' / 'e1'


def load_suite(library=None):
    spec = importlib.util.spec_from_file_location('e1_native_tests', E1 / 'tests' / 'test_native.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import native  # on sys.path after loading the test module
    module.LIB = str(library or native.default_library())
    # The full replay archive for this check is not shipped with the source release.
    module.NativeTests.test_saved_e0_primary_samples = unittest.skip(
        'replay archive not included in the source release')(module.NativeTests.test_saved_e0_primary_samples)
    return module, unittest.defaultTestLoader.loadTestsFromTestCase(module.NativeTests)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--library', help='path to the built native library')
    args = parser.parse_args()
    _, suite = load_suite(args.library)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
