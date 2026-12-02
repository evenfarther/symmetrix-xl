"""The R1 reverse edge-force tail: the block sum of the wave partials.

No compiler is needed: the tests read the rendered source and evaluate the
block-sum expression the renderer emits on IEEE float32 values against an
emulation of the padded block butterfly it replaces: the same bits for every
non-NaN result (signed zeros included), and NaN where the butterfly gives NaN."""

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

REPOSITORY = Path(__file__).resolve().parents[2]
PACKAGE_SOURCE = REPOSITORY / "symmetrix" / "source" / "symmetrix"
CONTRACTS = Path(__file__).resolve().parent / "data" / "execution_contracts"
WAVE32_HIP = {
    "raw_agent_target": "gfx1201",
    "target_features": "",
    "native_subgroup_width": 32,
}
REVERSE = re.compile(
    r"symmetrix_factorized_(reverse_fused|tiled_reverse|projected_reverse)\w*|r1_reverse_fused_kernel"
)


@pytest.fixture(scope="module")
def codegen():
    package_name = "_symmetrix_r1_reverse_tail_test"
    package = types.ModuleType(package_name)
    package.__path__ = [str(PACKAGE_SOURCE)]
    sys.modules[package_name] = package
    spec = importlib.util.spec_from_file_location(
        package_name + ".mace_jit_codegen", PACKAGE_SOURCE / "mace_jit_codegen.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _contracts():
    return {
        path.stem: json.loads(path.read_text())
        for path in sorted(CONTRACTS.glob("jit_r1_*contract.json"))
    }


def kernels(source, pattern=REVERSE):
    """Return each kernel name and the text from its qualifier line."""
    starts = []
    for match in re.finditer(r"\nvoid (\w+)\(", source):
        starts.append((source.rfind("\n", 0, match.start()) + 1, match.group(1)))
    return [
        (
            name,
            source[start : starts[index + 1][0] if index + 1 < len(starts) else None],
        )
        for index, (start, name) in enumerate(starts)
        if pattern.fullmatch(name)
    ]


def _sources(codegen):
    """Every GPU R1 source form: HIP and CUDA, module and plugin, FP32 and FP64."""
    for name, contract in _contracts().items():
        for precision in ("float32", "float64"):
            yield (
                (name, "hip-module", precision),
                codegen.render_jit_r1_hip_module(
                    contract, WAVE32_HIP, precision=precision
                ),
            )
            yield (
                (name, "hip-plugin", precision),
                codegen.render_jit_r1_hip_plugin(
                    contract, WAVE32_HIP, precision=precision
                ),
            )
            yield (
                (name, "cuda-module", precision),
                codegen.render_jit_r1_cuda_module(contract, 86, precision=precision),
            )
            yield (
                (name, "cuda-plugin", precision),
                codegen.render_jit_r1_cuda_plugin(contract, 86, precision=precision),
            )


def assert_block_sum_tail(name, kernel):
    """The kernel's edge force is thread 0's block sum over all its partials."""
    count = int(
        re.search(r"__shared__ Scalar force_x_partials\[(\d+)\];", kernel).group(1)
    )
    assert "block_force_" not in kernel, name
    assert "if (threadIdx.x == 0) {" in kernel, name
    for axis in "xyz":
        assert f"force_{axis}_partials[{count - 1}] + Scalar(0))" in kernel, name
        # No index past the partials outside the declaration.
        assert kernel.count(f"force_{axis}_partials[{count}]") == 1, name
    return count


def test_every_r1_reverse_kernel_commits_the_block_sum(codegen):
    counts = {}
    for key, source in _sources(codegen):
        found = kernels(source)
        assert found, key
        for name, kernel in found:
            counts.setdefault(name.rsplit("_v", 1)[0], set()).add(
                assert_block_sum_tail((key, name), kernel)
            )
    # Plugins and 64-thread modules sum two wave32 partials; the projected
    # reverse uses four (128 threads).
    assert counts["symmetrix_factorized_projected_reverse"] == {4}
    assert counts["symmetrix_factorized_reverse_fused"] == {2}
    assert "symmetrix_factorized_reverse_fused_retained" in counts
    assert counts["r1_reverse_fused_kernel"] == {2}


def _butterfly(partials, width, dtype):
    """Lane 0 of the padded block butterfly: lanes past the partials hold +0;
    a shuffle down past the width returns the lane's own value."""
    lanes = [dtype(0)] * width
    lanes[: len(partials)] = partials
    offset = width // 2
    while offset:
        lanes = [
            dtype(lanes[i] + (lanes[i + offset] if i + offset < width else lanes[i]))
            for i in range(width)
        ]
        offset //= 2
    return lanes[0]


def _evaluate(expression, partials, dtype):
    text = re.sub(r"p\[(\d+)\]", r"partials[\1]", expression).replace(
        "Scalar(0)", "zero"
    )
    with np.errstate(all="ignore"):
        return dtype(eval(text, {"partials": partials, "zero": dtype(0)}))


@pytest.mark.parametrize(
    "count,width", [(1, 32), (2, 32), (4, 32), (7, 32), (1, 64), (2, 64)]
)
@pytest.mark.parametrize(
    "dtype,word", [(np.float32, np.uint32), (np.float64, np.uint64)]
)
def test_block_sum_matches_the_padded_butterfly(codegen, count, width, dtype, word):
    expression = codegen._r1_block_sum("p", count, width)
    special = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        np.finfo(dtype).smallest_subnormal,
        -np.finfo(dtype).smallest_subnormal,
        np.finfo(dtype).max,
        -np.finfo(dtype).max,
        np.inf,
        -np.inf,
        np.nan,
    ]
    rng = np.random.default_rng(7)
    grid = min(count, 3)
    cases = [
        list(case)
        for case in np.array(np.meshgrid(*[special] * grid)).T.reshape(-1, grid)
    ]
    cases += [
        list(rng.standard_normal(count) * 10.0 ** rng.integers(-40, 38, count))
        for _ in range(3000)
    ]
    signed_zeros = 0
    for case in cases:
        partials = [dtype(value) for value in (case + [-0.0] * count)[:count]]
        with np.errstate(all="ignore"):
            expected = _butterfly(partials, width, dtype)
        actual = _evaluate(expression, partials, dtype)
        same = np.array(expected).view(word) == np.array(actual).view(word)
        assert same or (np.isnan(expected) and np.isnan(actual)), (
            partials,
            expected,
            actual,
        )
        signed_zeros += expected == 0
    assert signed_zeros > 0


def test_block_sum_refuses_more_partials_than_half_a_wave(codegen):
    with pytest.raises(ValueError, match="partials"):
        codegen._r1_block_sum("p", 17, 32)
    with pytest.raises(ValueError, match="partials"):
        codegen._r1_block_sum("p", 33, 64)
    with pytest.raises(ValueError, match="partials"):
        codegen._r1_block_sum("p", 0, 32)


def _edge_body(kernel):
    """The edge loop: from its head (source-scheduled or receiver-owned) to its
    closing brace, the first one at the loop's indentation."""
    start = re.search(r"for \(std::int32_t (scheduled|edge) = ", kernel).start()
    return kernel[start : kernel.index("\n        }\n", start)]


def _barriers_per_edge(name, kernel):
    """{packet kind: barriers each edge runs}, read from the rendered branches."""
    edge = _edge_body(kernel)
    total = edge.count("__syncthreads();")
    if "const bool y_only = harmonics_gradients == nullptr;" not in kernel:
        y_branch = 0
        if "if (harmonics_gradients == nullptr) {" in edge:
            head = edge.index("if (harmonics_gradients == nullptr) {")
            branch = edge[head : edge.index("} else {", head)]
            y_branch = branch.count("__syncthreads();")
        return {"y_only": total, "retained": total - y_branch}
    head = edge.index("if (y_only) {")
    branch = edge[head : edge.index("} else {", head)]
    retained_only = edge.count("if (!y_only)\n                __syncthreads();")
    return {
        "y_only": total - retained_only,
        "retained": total - branch.count("__syncthreads();"),
    }


def test_y_only_packets_skip_inactive_edges_without_a_trailing_barrier(codegen):
    seen = set()
    for key, source in _sources(codegen):
        for name, kernel in kernels(source):
            family = name.rsplit("_v", 1)[0]
            seen.add(family)
            barriers = _barriers_per_edge(name, kernel)
            edge = _edge_body(kernel)
            if family in (
                "symmetrix_factorized_reverse_fused_retained",
                "symmetrix_factorized_projected_reverse",
            ):
                # Packets with gradients: the partial and trailing barriers.
                assert barriers["retained"] == 2, (key, name)
                assert "continue;" not in edge and "y_only" not in kernel, (key, name)
            else:
                # Plain fused, tiled and the plugin kernel
                # serve both packet kinds.
                assert barriers == {"y_only": 2, "retained": 2}, (key, name, barriers)
                assert "if (y_only && !edge_active) continue;" in edge, (key, name)
    assert {
        "symmetrix_factorized_reverse_fused",
        "symmetrix_factorized_reverse_fused_retained",
        "symmetrix_factorized_tiled_reverse",
        "symmetrix_factorized_projected_reverse",
        "r1_reverse_fused_kernel",
    } <= seen
