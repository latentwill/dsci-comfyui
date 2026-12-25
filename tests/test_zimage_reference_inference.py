"""Existing-bank Z Image inference contracts: provenance, lineage, transfer, token strength."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from dsci_guidance import (
    GuidanceError,
    GuidanceStack,
    StackEntry,
    load_artifact,
    plan_guidance,
    resolve_model_identity,
)
from dsci_guidance.conditioning import append_conditioning, endpoint_tokens

BASE = "Tongyi-MAI/Z-Image"
TURBO = "Tongyi-MAI/Z-Image-Turbo"
ROUTE = json.dumps(dict(mode="append", carrier_mode="separate", num_tokens=4))


def write_bank(path, nested=None, anchor=None, delta=None):
    anchor = torch.randn(1, 4, 2560) if anchor is None else anchor
    delta = torch.randn(1, 4, 2560) * 0.01 if delta is None else delta
    metadata = {"format": "kef-zimage-research-v1", "route": ROUTE}
    if nested is not None:
        metadata["metadata"] = nested if isinstance(nested, str) else json.dumps(nested)
    save_file({"anchor": anchor, "delta": delta}, str(path), metadata=metadata)
    return path


TRAINED = {"model_id": BASE, "model_revision": "a" * 40, "run_identity": "r" * 64, "step": 2000}


@pytest.mark.parametrize("nested", ["{not json", "[1, 2]", '"text"', "7"])
def test_malformed_nested_provenance_is_rejected_not_absent(nested, tmp_path):
    with pytest.raises(GuidanceError, match="Nested metadata JSON"):
        load_artifact(write_bank(tmp_path / "bank.safetensors", nested))


def test_absent_nested_provenance_remains_absent(tmp_path):
    artifact = load_artifact(write_bank(tmp_path / "bank.safetensors"))
    assert artifact.metadata["lineage"] == {"kind": "unlabeled"}
    assert "model_id" not in artifact.metadata


@pytest.mark.parametrize("key", ["model_revision", "text_encoder_revision", "tokenizer_revision"])
def test_revision_provenance_must_be_nonempty_text(key, tmp_path):
    with pytest.raises(GuidanceError, match=f"{key} must be a nonempty string"):
        load_artifact(write_bank(tmp_path / "bank.safetensors", {**TRAINED, key: ["x"]}))


def test_reference_hash_is_strict_and_endpoint_is_exact(tmp_path):
    anchor = torch.randn(1, 4, 2560) * 100
    delta = torch.randn_like(anchor) * 0.001
    path = write_bank(tmp_path / "bank.safetensors", TRAINED, anchor, delta)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    artifact = load_artifact(path, expected_sha256=digest)
    assert artifact.sha256 == digest
    assert torch.equal(artifact.tokens, (anchor + ((anchor + delta) - anchor))[0])
    with pytest.raises(GuidanceError, match="reference SHA-256"):
        load_artifact(path, expected_sha256="0" * 64)


def test_trained_and_projected_lineage_are_recorded(tmp_path):
    trained = load_artifact(write_bank(tmp_path / "t.safetensors", TRAINED))
    assert trained.to_dict()["lineage"] == {
        "kind": "trained",
        "run_identity": "r" * 64,
        "step": 2000,
    }
    projected = {
        "model_id": BASE,
        "parent_run_identity": "r" * 64,
        "parent_training_step": 1800,
        "projection": {"parent_sha256": "e" * 64, "recipe": "rotate", "new_training_steps": 0},
    }
    lineage = load_artifact(write_bank(tmp_path / "p.safetensors", projected)).metadata["lineage"]
    assert lineage["kind"] == "projected" and lineage["parent_sha256"] == "e" * 64
    with pytest.raises(GuidanceError, match="Projected lineage"):
        load_artifact(
            write_bank(tmp_path / "x.safetensors", {"projection": {"parent_sha256": "e" * 64}})
        )


def plan(native_model, artifact, **kwargs):
    return plan_guidance(
        resolve_model_identity(native_model()),
        GuidanceStack([StackEntry(artifact, 1, 1)]),
        **kwargs,
    )


def test_same_family_cross_checkpoint_and_encoder_warns_without_blocking(native_model, tmp_path):
    artifact = load_artifact(
        write_bank(tmp_path / "bank.safetensors", {**TRAINED, "text_encoder_revision": "e1"})
    )
    identity = resolve_model_identity(native_model(model_id=TURBO, text_encoder_revision="e2"))
    accepted = plan_guidance(identity, GuidanceStack([StackEntry(artifact, 1, 1)]))
    assert accepted.gain == 2.0 and accepted.text_cfg == 1.0
    assert not accepted.negative_active
    assert [(branch.key, branch.coefficient) for branch in accepted.branches] == [
        ("text", -1.0),
        ("concept_1", 2.0),
    ]
    assert any("model_id" in w for w in accepted.warnings)
    assert any("text_encoder_revision" in w for w in accepted.warnings)


def test_z_image_base_to_turbo_auto_gain_only_for_base_trained_banks(native_model, bank):
    from types import SimpleNamespace

    # 1. Base-trained bank on Turbo (via model_id, dsci_variant, shift=3.0, and filename hint).
    base_bank = bank("z-image", model_id=BASE)
    turbo_patcher = native_model(model_id=TURBO, dsci_variant="turbo")
    turbo_patcher.object_patches = {"model_sampling": SimpleNamespace(shift=3.0)}
    turbo_patcher.cached_patcher_init = (object(), ("/models/z_image_turbo_bf16.safetensors", {}))
    ported = plan_guidance(
        resolve_model_identity(turbo_patcher), GuidanceStack([StackEntry(base_bank)])
    )
    assert ported.gain == 2.0
    assert [(b.key, b.coefficient) for b in ported.branches] == [("text", -1.0), ("concept_1", 2.0)]

    # Shift-only and filename-only Turbo detection at CFG 1.
    shift_turbo = native_model()
    shift_turbo.object_patches = {"model_sampling": SimpleNamespace(shift=3.0)}
    assert (
        plan_guidance(
            resolve_model_identity(shift_turbo), GuidanceStack([StackEntry(base_bank)])
        ).gain
        == 2.0
    )
    hint_turbo = native_model()
    hint_turbo.cached_patcher_init = (object(), ("/models/z_image_turbo_bf16.safetensors", {}))
    assert (
        plan_guidance(
            resolve_model_identity(hint_turbo), GuidanceStack([StackEntry(base_bank)])
        ).gain
        == 2.0
    )

    # 2. Direct Turbo-trained bank on Turbo keeps gain == 1.0 (single branch).
    turbo_bank = bank("z-image", model_id=TURBO)
    direct = plan_guidance(
        resolve_model_identity(turbo_patcher), GuidanceStack([StackEntry(turbo_bank)])
    )
    assert direct.gain == 1.0
    assert [(b.key, b.coefficient) for b in direct.branches] == [("concept_1", 1.0)]

    # 3. Base-trained bank on Z Image Base keeps gain == text_cfg.
    base_patcher = native_model()
    base_patcher.object_patches = {"model_sampling": SimpleNamespace(shift=6.0)}
    base_cfg1 = plan_guidance(
        resolve_model_identity(base_patcher), GuidanceStack([StackEntry(base_bank)])
    )
    assert base_cfg1.gain == 1.0
    base_cfg5 = plan_guidance(
        resolve_model_identity(base_patcher),
        GuidanceStack([StackEntry(base_bank)]),
        text_cfg=5.0,
        negative_connected=True,
    )
    assert base_cfg5.gain == 5.0

    # 4. Unlabeled z-image bank on Turbo keeps gain == 1.0.
    unlabeled = plan_guidance(
        resolve_model_identity(turbo_patcher), GuidanceStack([StackEntry(bank("z-image"))])
    )
    assert unlabeled.gain == 1.0


def test_auto_ties_gain_to_text_cfg_for_all_models(native_model, bank):
    for family in ("z-image", "qwen-image-2.1", "krea2", "anima", "flux2-klein-9b", "qwen-image"):
        model = native_model(family, model_id=TURBO if family == "z-image" else None)
        guidance = plan_guidance(
            resolve_model_identity(model), GuidanceStack([StackEntry(bank(family))])
        )
        assert guidance.gain == guidance.text_cfg == 1.0


def test_z_image_token_strength_is_separate_from_prediction_gain(native_model, tmp_path):
    anchor = torch.randn(1, 4, 2560)
    delta = torch.randn_like(anchor)
    artifact = load_artifact(write_bank(tmp_path / "bank.safetensors", TRAINED, anchor, delta))
    tensor = torch.zeros(1, 3, 2560, dtype=torch.bfloat16)
    half = endpoint_tokens(artifact, tensor, 0.5)
    expected = (anchor[0] + 0.5 * ((anchor[0] + delta[0]) - anchor[0])).to(torch.bfloat16)
    assert torch.equal(half[0], expected)
    full = plan(native_model, artifact, gain_mode="Custom", concept_gain=2, token_strength=1)
    soft = plan(native_model, artifact, gain_mode="Custom", concept_gain=2, token_strength=0.5)
    assert [b.coefficient for b in full.branches] == [b.coefficient for b in soft.branches]
    assert soft.report()["token_strength"] == 0.5
    # Legacy kwarg alias works identically.
    legacy = plan(
        native_model, artifact, gain_mode="Custom", concept_gain=2, qwen21_token_strength=0.5
    )
    assert legacy.token_strength == 0.5


def test_zero_token_strength_is_native_route_not_anchor_tokens(
    native_model, tmp_path, conditioning
):
    artifact = load_artifact(write_bank(tmp_path / "bank.safetensors", TRAINED))
    zero = plan(native_model, artifact, token_strength=0)
    assert [(b.key, b.artifact) for b in zero.branches] == [("text", None)]
    source = conditioning("z-image")
    assert append_conditioning(source, artifact, 0) is source


@pytest.mark.parametrize(
    "family", ["qwen-image", "qwen-image-2.1", "krea2", "flux2-klein-9b", "z-image", "anima"]
)
def test_token_strength_works_across_all_anchored_families(family, native_model, bank):
    from dataclasses import replace

    artifact = bank(family, value=2.0)
    anchored = replace(
        artifact,
        metadata={**artifact.metadata, "anchor_semantics": "reference"},
        tensors={"tokens": artifact.tokens, "anchor": torch.zeros_like(artifact.tokens)},
    )
    half = plan_guidance(
        resolve_model_identity(native_model(family)),
        GuidanceStack([StackEntry(anchored, 1, 1)]),
        token_strength=0.5,
    )
    assert half.token_strength == 0.5
    assert [(b.key, b.coefficient) for b in half.branches] == [("concept_1", 1.0)]
    zero = plan_guidance(
        resolve_model_identity(native_model(family)),
        GuidanceStack([StackEntry(anchored, 1, 1)]),
        token_strength=0.0,
    )
    assert [(b.key, b.artifact) for b in zero.branches] == [("text", None)]


def test_wrong_family_bank_fails_closed_on_z_image_model(native_model, bank):
    with pytest.raises(GuidanceError, match="DSCI_EMBEDDING_MODEL_MISMATCH"):
        plan(native_model, bank("qwen-image"))


def test_auxiliary_trainer_tensors_are_ignored(tmp_path):
    anchor = torch.zeros(5, 12, 2560)
    tokens = torch.ones(5, 12, 2560)
    path = tmp_path / "inference.safetensors"
    save_file(
        {"anchor": anchor, "tokens": tokens, "kef_training.initial": anchor.clone()},
        str(path),
        metadata={
            "format": "kef-krea2-layerwise-v1",
            "num_tokens": "5",
            "num_text_layers": "12",
            "text_hidden_dim": "2560",
        },
    )
    artifact = load_artifact(path)
    assert artifact.family == "krea2"
    assert torch.equal(artifact.tokens, tokens)
    assert set(artifact.tensors) == {"anchor", "tokens"}
