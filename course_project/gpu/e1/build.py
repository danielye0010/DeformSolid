"""Configure and build the native e1 evaluator with CMake.

Default: the CMake and C++ compiler found on PATH (Linux, macOS or Windows/MSVC),
output in <repo>/build/native.

Optional freestanding Windows build (no C runtime), as used for the reported
Windows timings: pass --windows-clang --llvm <LLVM bin dir> [--ninja <ninja.exe>].
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--build', type=Path, default=REPO / 'build' / 'native', help='build directory')
    p.add_argument('--cmake', default='cmake', help='CMake executable')
    p.add_argument('--windows-clang', action='store_true', help='freestanding Windows build with clang/lld')
    p.add_argument('--llvm', type=Path, help='LLVM bin directory (required with --windows-clang)')
    p.add_argument('--ninja', type=Path, help='Ninja executable (optional, --windows-clang only)')
    a = p.parse_args()
    a.build.mkdir(parents=True, exist_ok=True)

    configure = [a.cmake, '-S', str(ROOT), '-B', str(a.build),
                 '-DCMAKE_BUILD_TYPE=Release', '-DE1_PYTHON=' + sys.executable]
    if a.windows_clang:
        if not a.llvm:
            p.error('--windows-clang requires --llvm')
        configure += ['-G', 'Ninja', '-DCMAKE_TOOLCHAIN_FILE=' + str(ROOT / 'toolchain' / 'windows-clang.cmake'),
                      '-DE1_LLVM_BIN=' + str(a.llvm)]
        if a.ninja:
            configure.append('-DCMAKE_MAKE_PROGRAM=' + str(a.ninja))
    commands = [configure, [a.cmake, '--build', str(a.build), '--config', 'Release']]

    records = []
    log = a.build / ('BUILD_LOG_' + time.strftime('%Y%m%dT%H%M%S') + '.json')
    for command in commands:
        r = subprocess.run(command, capture_output=True, text=True)
        records.append(dict(command=command, returncode=r.returncode, stdout=r.stdout, stderr=r.stderr))
        print(r.stdout + r.stderr, flush=True)
        log.write_text(json.dumps(records, indent=2))
        if r.returncode:
            raise SystemExit(r.returncode)


if __name__ == '__main__':
    main()
