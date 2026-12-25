import hashlib
from types import SimpleNamespace

import pytest
import torch

from kef_guidance import GuidanceArtifact
from kef_guidance.artifacts import FAMILY_CONTRACTS


@pytest.fixture
def bank():
    def make(family="z-image", count=2, value=1.0, **metadata):
        rank, width, space = FAMILY_CONTRACTS[family]
        shape = (count, 12, width) if rank == 3 else (count, width)
        tokens = torch.full(shape, float(value))
        meta = dict(
            schema_version=1,
            family=family,
            method="append",
            method_version=1,
            injection_space=space,
            num_tokens=count,
            anchor_semantics="none",
        )
        if rank == 3:
            meta["num_text_layers"] = 12
        meta.update(metadata)
        digest = hashlib.sha256(f"{family}-{count}-{value}".encode()).hexdigest()
        return GuidanceArtifact(tokens, meta, digest, "concept.safetensors")

    return make


@pytest.fixture
def native_model():
    def make(family="z-image", **extra):
        configs = {
            "qwen-image": dict(image_model="qwen_image"),
            "qwen-image-2.1": dict(image_model="qwen_image21"),
            "krea2": dict(image_model="krea2", txtlayers=12, txtdim=2560),
            "flux2-klein-9b": dict(image_model="flux2", context_in_dim=12288),
            "z-image": dict(image_model="lumina2", dim=3840, cap_feat_dim=2560),
            "anima": dict(image_model="anima"),
        }
        config = SimpleNamespace(unet_config=configs[family], **extra)
        return SimpleNamespace(model=SimpleNamespace(model_config=config), model_options={})

    return make


@pytest.fixture
def conditioning():
    def make(family="z-image", count=3, batch=1, mask=None):
        from kef_guidance.conditioning import WIDTHS

        metadata = {}
        if mask is not None:
            metadata["attention_mask"] = torch.tensor(mask)
        if family == "anima":
            metadata.update(t5xxl_ids=torch.tensor([4, 5, 1]), t5xxl_weights=torch.ones(3))
        return [[torch.randn(batch, count, WIDTHS[family]), metadata]]

    return make
