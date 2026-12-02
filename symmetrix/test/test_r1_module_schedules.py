"""Check R1 schedule selection and delivery through the package build."""

import json
from pathlib import Path

import pytest
from test_jit_codegen import codegen  # noqa: F401
from test_prebuilt_operator_build import prebuilt

_CONTRACTS = Path(__file__).with_name("data") / "execution_contracts"
_RETAINED = "symmetrix_factorized_reverse_fused_retained_v1"


@pytest.mark.parametrize(
    "arch,width", [("gfx1201", 32), ("gfx1151", 32), ("gfx90a", 64)]
)
@pytest.mark.parametrize("model", ["mp0b2_large", "off23_large"])
def test_packaged_hip_schedule_matches_runtime(codegen, arch, width, model):
    contract = json.loads(
        (_CONTRACTS / f"jit_r1_mace_{model}_contract.json").read_text()
    )
    target = {"raw_agent_target": arch, "native_subgroup_width": width}
    packaged, metadata = prebuilt.render_generated_r1_operator(
        contract, backend="hip", target=arch, precision="float32"
    )
    runtime = codegen.render_jit_r1_hip_module(contract, target, precision="float32")
    assert metadata["native_subgroup_width"] == width
    assert packaged == runtime

    eligible = arch == "gfx1201"
    assert (f"void {_RETAINED}(" in runtime) == (eligible and model == "mp0b2_large")
    assert "symmetrix_factorized_reverse_threads_per_block =\n    64;" in runtime


def test_full_precision_keeps_the_default_hip_schedule(codegen):
    contract = json.loads(
        (_CONTRACTS / "jit_r1_mace_off23_large_contract.json").read_text()
    )
    target = {"raw_agent_target": "gfx1201", "native_subgroup_width": 32}
    source = codegen.render_jit_r1_hip_module(contract, target, precision="float64")
    assert f"void {_RETAINED}(" not in source
