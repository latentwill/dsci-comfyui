import sys
from types import SimpleNamespace

import pytest
import torch

from kef_guidance import GuidanceError
from kef_guidance.conditioning import (
    append_anima_processed,
    append_conditioning,
    prepare_conditioning,
    validate_conditioning,
    validate_options,
)


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image"]
)
def test_full_endpoint_keeps_original_prompt_and_independent_bank(family, bank, conditioning):
    original = conditioning(family, count=520 if family == "flux2-klein-9b" else 3)
    snapshot = original[0][0].clone()
    a, b = bank(family), bank(family, count=4, value=2)
    prepared = prepare_conditioning(original, family)
    out_a = append_conditioning(prepared, a)
    out_b = append_conditioning(prepared, b)
    assert out_a[0][0].shape[1] == snapshot.shape[1] + 2
    assert out_b[0][0].shape[1] == snapshot.shape[1] + 4
    assert torch.equal(out_a[0][0][:, : snapshot.shape[1]], snapshot)
    assert torch.equal(original[0][0], snapshot)
    assert torch.all(out_a[0][0][:, -2:] == 1)
    assert torch.all(out_b[0][0][:, -4:] == 2)
    assert original[0][1] == {}


def test_klein_preserves_native_512_padding_before_bank(bank, conditioning):
    original = conditioning("flux2-klein-9b")
    out = append_conditioning(
        prepare_conditioning(original, "flux2-klein-9b"), bank("flux2-klein-9b")
    )
    assert out[0][0].shape == (1, 514, 12288)
    assert not torch.count_nonzero(out[0][0][:, :509])
    assert torch.equal(out[0][0][:, 509:512], original[0][0])


@pytest.mark.parametrize("family", ["qwen-image", "qwen-image-2.1"])
def test_qwen_extends_attention_mask_without_mutation(family, bank, conditioning):
    original = conditioning(family, mask=[[1, 1, 0]])
    validate_conditioning(original, family)
    out = append_conditioning(original, bank(family))
    assert out[0][1]["attention_mask"].tolist() == [[1, 1, 0, 1, 1]]
    assert original[0][1]["attention_mask"].tolist() == [[1, 1, 0]]


@pytest.mark.parametrize("family", ["krea2", "z-image"])
def test_compaction_handles_noncontiguous_padding_and_batch(family, conditioning):
    original = conditioning(family, batch=2, mask=[[1, 0, 1], [0, 1, 1]])
    out = prepare_conditioning(original, family)
    assert out[0][0].shape[1] == 2
    assert "attention_mask" not in out[0][1]
    assert torch.equal(out[0][0][0], original[0][0][0, [0, 2]])
    assert original[0][0].shape[1] == 3
    original[0][1]["attention_mask"][1, 1] = 0
    with pytest.raises(GuidanceError, match="unequal visible"):
        prepare_conditioning(original, family)


@pytest.mark.parametrize(
    "bad", [None, [], [None], [[torch.ones(2), {}]], [[torch.ones(1, 2, 2560), None]]]
)
def test_malformed_conditioning_fails_with_node_error(bad):
    with pytest.raises(GuidanceError, match="DSCI_CONDITIONING_MISMATCH"):
        validate_conditioning(bad, "z-image")


@pytest.mark.parametrize(
    "metadata",
    [
        {"image_slots": [0]},
        {"reference_latents": []},
        {"model_conds": {}},
        {"timestep_start": 0},
        {"area": [1]},
        {"attention_mask": torch.tensor([[1, 0.5, 1]])},
        {"attention_mask": torch.ones(1, 2)},
        {"attention_mask": torch.zeros(1, 3)},
        {"txt_ids": torch.ones(1, 3, 4)},
    ],
)
def test_unsupported_metadata_is_rejected(metadata, conditioning):
    original = conditioning()
    original[0][1].update(metadata)
    with pytest.raises(GuidanceError, match="DSCI_CONDITIONING_MISMATCH"):
        validate_conditioning(original, "z-image")


def test_dtype_overflow_fails_before_sampling(bank, conditioning):
    original = conditioning()
    original[0][0] = original[0][0].half()
    with pytest.raises(GuidanceError, match="overflows"):
        append_conditioning(original, bank(value=1e10))


def test_anima_requires_tokenizer_provenance(conditioning):
    original = conditioning("anima")
    validate_conditioning(original, "anima")
    original[0][1].pop("t5xxl_ids")
    with pytest.raises(GuidanceError, match="t5xxl_ids"):
        validate_conditioning(original, "anima")


def test_anima_injects_only_after_adapter_and_keeps_padding(monkeypatch, bank):
    class Cond:
        def __init__(self, cond):
            self.cond = cond

    monkeypatch.setitem(sys.modules, "comfy.conds", SimpleNamespace(CONDRegular=Cond))
    text = torch.zeros(1, 512, 1024)
    text[:, :3] = 5  # An adapter result with native zero padding.
    source = [{"model_conds": {"c_crossattn": Cond(text)}}]
    artifact = bank("anima")
    with torch.inference_mode():
        for _ in range(2):
            result = append_anima_processed(source, artifact)
            assert result[0]["model_conds"]["c_crossattn"].cond.shape == (1, 514, 1024)
            assert torch.equal(result[0]["model_conds"]["c_crossattn"].cond[:, :512], text)
        assert append_anima_processed(source, artifact, token_strength=0.0) is source
        assert source[0]["model_conds"]["c_crossattn"].cond is text
        source[0]["model_conds"]["t5xxl_ids"] = Cond(torch.ones(3))
        with pytest.raises(GuidanceError, match="adapter has not"):
            append_anima_processed(source, artifact)


def test_guidance_hooks_are_rejected():
    with pytest.raises(GuidanceError, match="DSCI_GUIDANCE_CONFLICT"):
        validate_options({"sampler_cfg_function": lambda x: x})


@pytest.mark.parametrize(
    "key", ["attention_mask_img_shape", "cross_attn_controlnet", "noise_concat"]
)
def test_indirect_control_paths_are_rejected(key, conditioning):
    source = conditioning("flux2-klein-9b")
    source[0][1][key] = torch.ones(1)
    with pytest.raises(GuidanceError, match="unsupported conditioning"):
        validate_conditioning(source, "flux2-klein-9b")
