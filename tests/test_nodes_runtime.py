import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from kef_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
)
from nodes import (
    KEFEmbeddingGuidance,
    KEFEmbeddingStack,
    KEFLoadEmbedding,
    KEFModelEmbeddingInfo,
)


@pytest.fixture
def fake_comfy(monkeypatch):
    class Patcher:
        def __init__(self, raw, options=None):
            self.model = raw
            self.model_options = options or {}

        def clone(self):
            return Patcher(self.model, copy.deepcopy(self.model_options))

        def is_dynamic(self):
            return False

    class Guider:
        def __init__(self, model):
            self.model_patcher = model
            self.model_options = model.model_options

        def set_cfg(self, cfg):
            self.cfg = cfg

        def inner_set_conds(self, conds):
            self.original_conds = conds

    calls = []

    def calc_cond_batch(model, conditions, x, timestep, options):
        calls.append(conditions)
        return [torch.full_like(x, 10 * i + 2) for i in range(len(conditions))]

    monkeypatch.setitem(
        sys.modules,
        "comfy.samplers",
        SimpleNamespace(CFGGuider=Guider, calc_cond_batch=calc_cond_batch),
    )
    return Patcher, calls


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_guidance_node_returns_real_guider_contract(
    family, fake_comfy, bank, native_model, conditioning
):
    Patcher, calls = fake_comfy
    patcher = Patcher(native_model(family).model)
    positive = conditioning(family)
    stack = GuidanceStack([StackEntry(bank(family), 0.5)])
    guider, report = KEFEmbeddingGuidance().execute(patcher, positive, stack)
    assert guider.model_patcher is not patcher
    assert guider.model_patcher.model is patcher.model
    assert json.loads(report)["model"]["family"] == family
    assert len(guider.original_conds) == 2
    assert all(cond[0][1]["prompt_type"] == "positive" for cond in guider.original_conds.values())
    assert "prompt_type" not in positive[0][1]
    if family != "anima":
        guider.conds = guider.original_conds
        guider.inner_model = patcher.model
        result = guider.predict_noise(torch.ones(1, 2), torch.ones(1))
        assert torch.equal(result, torch.full((1, 2), 7.0))  # .5 * text(2) + .5 * concept(12)
        assert len(calls) == 1


def test_zero_gain_does_not_repad_or_append(fake_comfy, bank, native_model, conditioning):
    Patcher, _ = fake_comfy
    positive = conditioning("flux2-klein-9b")
    stack = GuidanceStack([StackEntry(bank("flux2-klein-9b"))])
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model("flux2-klein-9b").model),
        positive,
        stack,
        gain_mode="Custom",
        concept_gain=0,
    )
    assert guider.original_conds["text"][0][0] is positive[0][0]


def test_runtime_rechecks_hook_conflicts(fake_comfy, bank, native_model, conditioning):
    Patcher, _ = fake_comfy
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model().model), conditioning(), GuidanceStack()
    )
    with pytest.raises(GuidanceError, match="KEF_GUIDANCE_CONFLICT"):
        guider.predict_noise(
            torch.ones(1), torch.ones(1), {"sampler_post_cfg_function": [object()]}
        )


def test_stack_chaining_and_fractional_strength_do_not_mutate_inputs(bank):
    node = KEFEmbeddingStack()
    (previous,) = node.execute(embedding_1=bank(), strength_1=0.25)
    (combined,) = node.execute(stack=previous, embedding_2=bank(value=2), strength_2=0.5)
    assert [entry.strength for entry in combined.entries] == [0.25, 0.5]
    assert [entry.slot for entry in combined.entries] == [1, 2]
    assert len(previous.entries) == 1
    with pytest.raises(GuidanceError, match="incoming stack"):
        node.execute(stack="invalid")


def test_file_list_validation_and_content_cache(monkeypatch, bank, tmp_path):
    a, b = bank(), bank(value=2)
    filename = "concept.safetensors"
    path = tmp_path / filename

    def save(artifact):
        save_file(
            {"tokens": artifact.tokens},
            str(path),
            metadata={k: str(v) for k, v in artifact.metadata.items()},
        )

    save(a)
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        SimpleNamespace(
            get_filename_list=lambda _: [
                filename,
                "._concept.safetensors",
                "readme.txt",
            ],
            get_full_path=lambda _, name: str(tmp_path / name),
        ),
    )
    assert KEFLoadEmbedding.INPUT_TYPES()["required"]["embedding_file"][0] == [filename]
    first = KEFLoadEmbedding.IS_CHANGED(filename)
    save(b)
    assert first != KEFLoadEmbedding.IS_CHANGED(filename)
    assert KEFLoadEmbedding.VALIDATE_INPUTS(filename) is True
    assert KEFLoadEmbedding.VALIDATE_INPUTS("../elsewhere.pt") is not True
    path.unlink()
    assert KEFLoadEmbedding.VALIDATE_INPUTS(filename) is not True
    assert str(KEFLoadEmbedding.IS_CHANGED(filename)) == "nan"


def test_package_load_isolated_from_comfy_nodes(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "__init__.py"
    name = "custom_nodes.kef_package_test"
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)]
    )
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, package)
    spec.loader.exec_module(package)
    assert set(package.NODE_CLASS_MAPPINGS) == {
        "KEFLoadEmbedding",
        "KEFEmbeddingStack",
        "KEFEmbeddingGuidance",
        "KEFModelEmbeddingInfo",
    }
    assert package.KEFEmbeddingGuidance.__module__ == name + ".nodes"


def test_info_reports_without_sampling(native_model):
    result = KEFModelEmbeddingInfo().execute(native_model())
    report = json.loads(result["result"][0])
    assert report["model"]["family"] == "z-image"
    assert report["model"]["variant"] == "unknown"
    assert result["ui"]["text"] == list(result["result"])
