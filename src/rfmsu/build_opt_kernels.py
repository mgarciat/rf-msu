#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build RFMSUOPT's extension in the selected package, without pip-installing RFMSU."""

import argparse
import os
from pathlib import Path
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--package-dir", type=Path, default=Path(__file__).resolve().parent
    )
    args = parser.parse_args()
    try:
        from setuptools import Distribution, Extension
        from Cython.Build import cythonize
    except ImportError as exc:
        parser.error(f"Install the optional cython extra: {exc}")
    package = args.package_dir.resolve()
    source = package / "_opt_kernels.pyx"
    if not source.is_file():
        parser.error(f"Missing source: {source}")
    flags = (
        ["/fp:strict"] if os.name == "nt" else ["-fno-fast-math", "-ffp-contract=off"]
    )
    with tempfile.TemporaryDirectory(prefix="rfmsuoptcy-") as tmp:
        ext = Extension("rfmsu._opt_kernels", [str(source)], extra_compile_args=flags)
        modules = cythonize(
            [ext], build_dir=tmp, compiler_directives={"language_level": 3}
        )
        dist = Distribution({"ext_modules": modules})
        cmd = dist.get_command_obj("build_ext")
        cmd.build_lib = str(package.parent)
        cmd.build_temp = str(Path(tmp) / "obj")
        cmd.force = True
        dist.run_command("build_ext")
        print(f"Compiled extension in {package}")


if __name__ == "__main__":
    main()
