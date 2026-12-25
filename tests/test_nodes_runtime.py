import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from dsci_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
)
from nodes import (
    DSCIEmbeddingGuidance,
    DSCIEmbeddingStack,
    DSCILoadEmbedding,
    KEFEmbeddingGuidance,
    KEFEmbeddingStack,
    KEFLoadEmbedding,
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


@pytest.mark.parametrize("identity_source", ["declared_model_id", "model_config.model_id"])
@pytest.mark.parametrize(
    ("bank_model_id", "gain_mode", "gain", "expected_keys", "expected_pred"),
    [
        (None, "Auto", 1, ["concept_1"], 2.0),
        ("Tongyi-MAI/Z-Image-Turbo", "Auto", 1, ["concept_1"], 2.0),
        ("Tongyi-MAI/Z-Image", "Auto", 2, ["text", "concept_1"], 22.0),
        ("Tongyi-MAI/Z-Image", "Custom", 0.5, ["text", "concept_1"], 7.0),
    ],
)
def test_z_image_turbo_gain_keeps_native_text_cfg(
    fake_comfy,
    bank,
    native_model,
    conditioning,
    identity_source,
    bank_model_id,
    gain_mode,
    gain,
    expected_keys,
    expected_pred,
):
    Patcher, calls = fake_comfy
    model_id = "Tongyi-MAI/Z-Image-Turbo"
    declared = identity_source == "declared_model_id"
    model = Patcher(native_model(model_id=None if declared else model_id).model)
    artifact = bank(model_id=bank_model_id) if bank_model_id else bank()
    if declared:
        guider, report_json = KEFEmbeddingGuidance().execute(
            model,
            conditioning(),
            artifact,
            gain_mode=gain_mode,
            concept_gain=0.5,
            declared_model_id=model_id,
        )
    else:
        guider, report_json = DSCIEmbeddingGuidance().execute(
            model,
            conditioning(),
            artifact,
            gain_mode=gain_mode,
            concept_gain=0.5,
        )
    report = json.loads(report_json)
    assert report["gain"] == gain
    assert report["text_cfg"] == guider.cfg == 1
    assert not report["negative_active"]
    assert list(guider.original_conds) == expected_keys
    guider.conds = guider.original_conds
    guider.inner_model = model.model
    result = guider.predict_noise(torch.ones(1, 2), torch.ones(1))
    assert torch.equal(result, torch.full((1, 2), float(expected_pred)))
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
    assert guider.original_conds["positive"][0][0] is positive[0][0]


def test_runtime_rechecks_hook_conflicts(fake_comfy, bank, native_model, conditioning):
    Patcher, _ = fake_comfy
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model().model), conditioning(), GuidanceStack()
    )
    with pytest.raises(GuidanceError, match="DSCI_GUIDANCE_CONFLICT"):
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
    assert package.KEFEmbeddingGuidance.__module__ == name + ".nodes"


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_direct_embedding_matches_single_full_strength_stack(
    family, fake_comfy, bank, native_model, conditioning
):
    Patcher, _ = fake_comfy
    model = Patcher(native_model(family).model)
    artifact = bank(family)
    node = KEFEmbeddingGuidance()
    direct, direct_report = node.execute(model, conditioning(family), artifact)
    stacked, stack_report = node.execute(
        model, conditioning(family), GuidanceStack([StackEntry(artifact, 1, 1)])
    )
    assert json.loads(direct_report) == json.loads(stack_report)
    assert len(direct.original_conds) == len(stacked.original_conds) == 1
    assert next(iter(direct.original_conds)) == "concept_1"
    faded, report = node.execute(
        model, conditioning(family), artifact, gain_mode="Custom", concept_gain=0.5
    )
    assert json.loads(report)["weights"] == [1.0]
    assert json.loads(report)["gain"] == 0.5
    assert len(faded.original_conds) == 2
    disabled, report = node.execute(
        model, conditioning(family), artifact, gain_mode="Custom", concept_gain=0
    )
    assert list(disabled.original_conds) == ["positive"]


def test_direct_embedding_rejects_mismatch_and_invalid_values(
    fake_comfy, bank, native_model, conditioning
):
    Patcher, _ = fake_comfy
    model = Patcher(native_model("z-image").model)
    node = KEFEmbeddingGuidance()
    with pytest.raises(GuidanceError, match="DSCI_EMBEDDING_MODEL_MISMATCH"):
        node.execute(model, conditioning("z-image"), bank("qwen-image"))
    with pytest.raises(GuidanceError, match="DSCI_ARTIFACT_INVALID"):
        node.execute(model, conditioning("z-image"), object())
    accepted = node.INPUT_TYPES()["required"]["stack"][0]
    assert {
        "KEF_EMBEDDING",
        "KEF_EMBEDDING_STACK",
        "DSCI_EMBEDDING",
        "DSCI_EMBEDDING_STACK",
    } == set(accepted.split(","))
    assert KEFLoadEmbedding.RETURN_TYPES[0] in accepted.split(",")
    assert KEFEmbeddingStack.RETURN_TYPES[0] in accepted.split(",")
    assert DSCILoadEmbedding.RETURN_TYPES[0] in DSCIEmbeddingGuidance.INPUT_TYPES()["required"][
        "stack"
    ][0].split(",")
    assert DSCIEmbeddingStack.RETURN_TYPES[0] in DSCIEmbeddingGuidance.INPUT_TYPES()["required"][
        "stack"
    ][0].split(",")


def test_dsci_primary_nodes_and_legacy_aliases(fake_comfy, bank, native_model, conditioning):
    Patcher, _ = fake_comfy
    model = Patcher(native_model("qwen-image-2.1").model)
    artifact = bank("qwen-image-2.1")
    assert KEFLoadEmbedding.DEPRECATED is True
    assert KEFEmbeddingStack.DEPRECATED is True
    assert KEFEmbeddingGuidance.DEPRECATED is True
    assert "expected_sha256" not in DSCILoadEmbedding.INPUT_TYPES().get("optional", {})
    guider, report_json = DSCIEmbeddingGuidance().execute(
        model, conditioning("qwen-image-2.1"), artifact, token_strength=1.0
    )
    report = json.loads(report_json)
    assert report["runtime"] == "ready"
    assert report["token_strength"] == 1.0
    assert list(guider.original_conds) == ["concept_1"]


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_legacy_direct_and_stack_resolve_connected_model(
    family, tmp_path, bank, native_model, conditioning, fake_comfy
):
    from kef_guidance import load_artifact

    source = bank(family)
    path = tmp_path / "legacy.safetensors"
    save_file({"tokens": source.tokens}, str(path), metadata={"method": "dsci"})
    original = path.read_bytes()
    artifact = load_artifact(path)
    assert artifact.family == "unresolved"
    Patcher, _ = fake_comfy
    model = Patcher(native_model(family).model)
    node = KEFEmbeddingGuidance()
    _, direct = node.execute(model, conditioning(family), artifact)
    _, stacked = node.execute(
        model, conditioning(family), GuidanceStack([StackEntry(artifact, 1, 1)])
    )
    assert json.loads(direct) == json.loads(stacked)
    assert path.read_bytes() == original
    assert artifact.family == "unresolved"


def test_legacy_klein_labels_and_shape_mismatch(tmp_path, native_model):
    from kef_guidance import load_artifact, plan_guidance, resolve_model_identity

    path = tmp_path / "klein.safetensors"
    save_file(
        {"tokens": torch.ones(5, 12288, dtype=torch.bfloat16)},
        str(path),
        metadata={
            "method": "dsci",
            "model": "flux2-klein-9b",
            "encoder": "qwen3-8b",
            "out_layers": "9,18,27",
        },
    )
    artifact = load_artifact(path)
    assert artifact.family == "flux2-klein-9b"
    with pytest.raises(GuidanceError, match="MODEL is"):
        plan_guidance(
            resolve_model_identity(native_model("qwen-image")),
            GuidanceStack([StackEntry(artifact)]),
        )
    save_file({"tokens": torch.ones(5, 3584)}, str(path), metadata={"method": "dsci"})
    with pytest.raises(GuidanceError, match="does not fit"):
        plan_guidance(
            resolve_model_identity(native_model("z-image")),
            GuidanceStack([StackEntry(load_artifact(path))]),
        )


@pytest.mark.parametrize("family", ["krea2", "z-image"])
def test_unused_negative_does_not_prepare_unequal_lengths(
    family, fake_comfy, bank, native_model, conditioning
):
    Patcher, _ = fake_comfy
    model = Patcher(native_model(family).model)
    positive = conditioning(family, batch=2)
    negative = conditioning(family, batch=2)
    negative[0][1]["attention_mask"] = torch.tensor([[1, 1, 0], [1, 0, 0]])
    node = KEFEmbeddingGuidance()
    guider, _ = node.execute(model, positive, bank(family), negative=negative)
    assert "negative" not in guider.original_conds
    with pytest.raises(GuidanceError, match="unequal visible"):
        node.execute(model, positive, bank(family), negative=negative, text_cfg=2)
    negative[0][0][0, 0, 0] = float("nan")
    with pytest.raises(GuidanceError, match="finite"):
        node.execute(model, positive, bank(family), negative=negative)


def test_runtime_validates_conditioning_once(
    fake_comfy, bank, native_model, conditioning, monkeypatch
):
    import dsci_guidance.runtime as runtime

    original = runtime.validate_conditioning
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "validate_conditioning", counted)
    Patcher, _ = fake_comfy
    KEFEmbeddingGuidance().execute(
        Patcher(native_model().model), conditioning(), bank(), negative=conditioning()
    )
    assert len(calls) == 2


@pytest.mark.parametrize("failure", [None, RuntimeError, KeyboardInterrupt])
def test_anima_cached_per_run_and_cleared(
    fake_comfy, bank, native_model, conditioning, monkeypatch, failure
):
    import dsci_guidance.runtime as runtime

    class Regular:
        def __init__(self, cond):
            self.cond = cond

    monkeypatch.setitem(sys.modules, "comfy.conds", SimpleNamespace(CONDRegular=Regular))
    original = runtime.append_anima_processed
    calls = []

    def counted(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(runtime, "append_anima_processed", counted)
    Patcher, predictions = fake_comfy
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model("anima").model), conditioning("anima"), bank("anima")
    )

    def run(self, noise, latent_image, sampler, sigmas):
        self.conds = {
            "concept_1": [{"model_conds": {"c_crossattn": Regular(torch.ones(1, 512, 1024))}}]
        }
        self.inner_model = object()
        with torch.inference_mode():
            first = self.predict_noise(torch.ones(1, 2), torch.ones(1))
            second = self.predict_noise(torch.ones(1, 2), torch.ones(1))
            assert torch.equal(first, second)
            assert predictions[-1][0] is predictions[-2][0]
            self.conds["concept_1"][0]["model_conds"]["c_crossattn"] = Regular(
                torch.full((1, 512, 1024), 2.0)
            )
            self.predict_noise(torch.ones(1, 2), torch.ones(1))
            assert predictions[-1][0] is not predictions[-2][0]
        if failure:
            raise failure("stop")
        return first

    monkeypatch.setattr(type(guider).__mro__[1], "sample", run, raising=False)
    noise = torch.ones(1, 16, 2, 2)
    latent = torch.zeros_like(noise)
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    for _ in range(2):
        if failure:
            with pytest.raises(failure):
                guider.sample(noise, latent, None, sigmas)
        else:
            guider.sample(noise, latent, None, sigmas)
        assert "_anima_cache" not in guider.__dict__
        assert "conds" not in guider.__dict__
    assert len(calls) == 4


def test_anima_first_conversion_still_checks_overflow(
    fake_comfy, bank, native_model, conditioning, monkeypatch
):
    class Regular:
        def __init__(self, cond):
            self.cond = cond

    monkeypatch.setitem(sys.modules, "comfy.conds", SimpleNamespace(CONDRegular=Regular))
    Patcher, _ = fake_comfy
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model("anima").model), conditioning("anima"), bank("anima", value=1e10)
    )
    guider.conds = {
        "concept_1": [
            {"model_conds": {"c_crossattn": Regular(torch.ones(1, 512, 1024, dtype=torch.float16))}}
        ]
    }
    guider.inner_model = object()
    with torch.inference_mode(), pytest.raises(GuidanceError, match="overflows"):
        guider.predict_noise(torch.ones(1, 2), torch.ones(1))


@pytest.mark.parametrize("cfg", [1.0, 1.5, 3.5, 4.0])
@pytest.mark.parametrize(
    "family", ["qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_zero_gain_delegates_to_native_predict_noise(
    cfg, family, fake_comfy, bank, native_model, conditioning, monkeypatch
):
    Patcher, custom_batches = fake_comfy
    native_calls = []
    sentinel = torch.tensor([123.25])

    def native_predict(self, x, timestep, model_options=None, seed=None):
        native_calls.append((self, x, timestep, model_options, seed))
        return sentinel

    monkeypatch.setattr(
        sys.modules["comfy.samplers"].CFGGuider, "predict_noise", native_predict, raising=False
    )
    positive = conditioning(family)
    negative = conditioning(family)
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model(family).model),
        positive,
        bank(family),
        negative=negative,
        text_cfg=cfg,
        gain_mode="Custom",
        concept_gain=0,
    )
    assert list(guider.original_conds) == ["positive", "negative"]
    assert guider.original_conds["positive"] is positive
    assert guider.original_conds["negative"] is negative
    x, timestep, options = torch.ones(1), torch.ones(1), {}
    assert guider.predict_noise(x, timestep, options, seed=42) is sentinel
    assert len(native_calls) == 1 and native_calls[0][3] is options and native_calls[0][4] == 42
    assert not custom_batches


@pytest.mark.parametrize("zero", ["empty", "strength", "gain", "full"])
def test_original_qwen_routes_banked_and_bank_free_native_cfg(
    zero, fake_comfy, bank, native_model, conditioning, monkeypatch
):
    Patcher, _ = fake_comfy
    positive = conditioning("qwen-image")
    negative = conditioning("qwen-image")
    stack = GuidanceStack(
        [] if zero == "empty" else [StackEntry(bank("qwen-image"), 0 if zero == "strength" else 1)]
    )
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model("qwen-image").model),
        positive,
        stack,
        negative=negative,
        text_cfg=4,
        gain_mode="Custom" if zero == "gain" else "Auto",
        concept_gain=0,
    )
    expected_keys = ["negative", "concept_1" if zero == "full" else "text"]
    assert list(guider.original_conds) == expected_keys
    assert guider.original_conds[expected_keys[1]][0][0].shape[1] == (5 if zero == "full" else 3)
    guider.conds = guider.original_conds
    guider.inner_model = object()
    x = torch.ones(2, 16, 1, 4, 6)
    sigma = torch.tensor([0.25, 0.75])
    v_negative = torch.full_like(x, -2)
    v_positive = torch.full_like(x, 3)
    calls = []

    def predict(model, sources, latent, timestep, options):
        calls.append(sources)
        scale = timestep.reshape(-1, 1, 1, 1, 1)
        return [latent - scale * v_negative, latent - scale * v_positive]

    monkeypatch.setattr(sys.modules["comfy.samplers"], "calc_cond_batch", predict)
    # make_guider captures calc_cond_batch when built; rebuild after installing it.
    from dsci_guidance.runtime import make_guider

    guider = make_guider(guider.model_patcher, positive, negative, guider.plan)
    guider.conds = guider.original_conds
    guider.inner_model = object()
    result = guider.predict_noise(x, sigma)
    # Native v_cfg=-2+4*(3+2)=18, normalized back to positive token norm 3.
    torch.testing.assert_close(result, x - sigma.reshape(-1, 1, 1, 1, 1) * 3)
    assert len(calls) == 1 and len(calls[0]) == 2


@pytest.mark.parametrize("cfg", [0.0, 0.5, 1.0])
def test_original_qwen_low_cfg_retains_linear_bank_endpoint(
    cfg, fake_comfy, bank, native_model, conditioning
):
    Patcher, _ = fake_comfy
    guider, _ = KEFEmbeddingGuidance().execute(
        Patcher(native_model("qwen-image").model),
        conditioning("qwen-image"),
        bank("qwen-image"),
        negative=conditioning("qwen-image"),
        text_cfg=cfg,
        gain_mode="Custom",
        concept_gain=1,
    )
    guider.conds = guider.original_conds
    guider.inner_model = object()
    x = torch.ones(1, 16, 1, 2, 2)
    predictions = {
        branch.key: torch.full_like(x, 10 * i + 2) for i, branch in enumerate(guider.plan.branches)
    }
    assert torch.equal(guider.predict_noise(x, torch.ones(1)), guider.plan.compose(predictions))
