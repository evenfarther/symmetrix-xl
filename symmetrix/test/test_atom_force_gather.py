import os
import subprocess
from pathlib import Path

import pytest


def test_gather_preserves_ownership_and_accumulation_order(tmp_path):
    root = Path(__file__).resolve().parents[2]
    cpu_build = root / "symmetrix" / "build"
    kokkos = cpu_build / "cmake_packages" / "Kokkos"
    if not (kokkos / "KokkosConfig.cmake").is_file():
        pytest.skip("the CPU development build is required for the force gather probe")

    source = Path(__file__).with_name("cpp") / "atom_force_gather.cpp"
    (tmp_path / "CMakeLists.txt").write_text(
        f"""
cmake_minimum_required(VERSION 3.27)
project(atom_force_gather LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Kokkos CONFIG REQUIRED PATHS "{kokkos}" NO_DEFAULT_PATH)
add_executable(atom_force_gather "{source}")
target_include_directories(atom_force_gather PRIVATE "{root / "libsymmetrix/source"}")
target_link_libraries(atom_force_gather PRIVATE Kokkos::kokkos)
target_compile_options(atom_force_gather PRIVATE -ffast-math)
"""
    )
    build = tmp_path / "build"
    for command in (
        ["cmake", "-S", str(tmp_path), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release"],
        ["cmake", "--build", str(build), "-j1"],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stdout + result.stderr

    for threads in ("1", "4"):
        result = subprocess.run(
            [str(build / "atom_force_gather")],
            capture_output=True,
            text=True,
            env={**os.environ, "OMP_NUM_THREADS": threads, "OMP_PROC_BIND": "false"},
        )
        print(f"threads={threads} {result.stdout}", end="")
        assert result.returncode == 0, result.stdout + result.stderr
