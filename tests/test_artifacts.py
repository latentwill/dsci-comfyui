import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from kef_guidance import GuidanceError, load_artifact, validate_artifact
from kef_guidance.artifacts import FAMILY_CONTRACTS
from kef_guidance.import_qwen import import_qwen


def save(path, tensors, metadata):
    save_file(
        tensors,
        str(path),
        metadata={key: str(value) for key, value in metadata.items()},
    )
    return path


@pytest.mark.parametrize("family", FAMILY_CONTRACTS)
def test_common_artifact_roundtrip(family, bank, tmp_path):
    source = bank(family)
    path = save(tmp_path / "concept.safetensors", {"tokens": source.tokens}, source.metadata)
    loaded = load_artifact(path)
    assert loaded.family == family
    assert torch.equal(loaded.tokens, source.tokens)
    assert loaded.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(TypeError):
        loaded.metadata["family"] = "other"


@pytest.mark.parametrize("family", ["z-image", "flux2-klein-9b", "krea2", "anima"])
def test_native_training_export_readers(family, tmp_path):
    rank, width, _ = FAMILY_CONTRACTS[family]
    shape = (2, 12, width) if rank == 3 else (2, width)
    anchor = torch.ones(shape)
    tensors = {"anchor": anchor, "residual": anchor * 0.25}
    metadata = {"num_tokens": 2}
    if family == "z-image":
        metadata.update(
            format="kef-z-image-dsci-v2",
            backend="z-image",
            model_id="Tongyi-MAI/Z-Image-Turbo",
            model_revision="a" * 40,
            text_hidden_dim=2560,
        )
    elif family == "flux2-klein-9b":
        metadata.update(
            format="kef-flux2-dsci-v1",
            backend="klein-base-9b",
            stacked_dim=12288,
            injection_space="qwen3-8b-stacked-layers-9-18-27",
        )
    else:
        tensors = {"anchor": anchor, "tokens": anchor * 1.25}
        if family == "krea2":
            metadata.update(
                format="kef-krea2-layerwise-v1",
                num_text_layers=12,
                text_hidden_dim=2560,
            )
        else:
            metadata = dict(
                format="kef-anima-post-adapter-v1",
                route="append",
                provenance=json.dumps({"model_identity": "b" * 64}),
            )
    loaded = load_artifact(save(tmp_path / "native.safetensors", tensors, metadata))
    assert loaded.family == family
    assert torch.all(loaded.tokens == 1.25)
    assert loaded.import_report


def test_qwen_annotated_legacy_and_explicit_import(tmp_path):
    tokens = torch.randn(3, 3584)
    metadata = dict(method="dsci", hidden_dim=3584, token_position="append")
    source = save(tmp_path / "legacy.safetensors", {"tokens": tokens}, metadata)
    assert load_artifact(source).family == "unresolved"
    destination = tmp_path / "imported.safetensors"
    import_qwen(source, destination)
    imported = load_artifact(destination)
    assert torch.equal(imported.tokens, tokens)
    assert (
        imported.metadata["migration_source_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    with pytest.raises(FileExistsError):
        import_qwen(source, destination)
    annotated = save(
        tmp_path / "annotated.safetensors",
        {"tokens": tokens},
        {**metadata, "encoder": "qwen2.5-vl"},
    )
    assert load_artifact(annotated).family == "qwen-image"


def test_qwen21_native_export_preserves_endpoint_and_rejects_other_routes(tmp_path, native_model):
    from kef_guidance import GuidanceStack, StackEntry, plan_guidance, resolve_model_identity

    identity = {
        "model_id": "Qwen/Qwen-Image-2.1",
        "revision": "b3179ad355be050328e483a9dfdd9e60cd62adfa",
        "diffusers_revision": "80c7ed262aeffbeb43ef13ae04baeb9b84515a69",
        "hidden_dim": 4096,
        "boundary": "post_encoder_pre_txt_in",
        "route": "append_text_before_target_slots",
    }
    metadata = {
        "format": "kef.qwen-image-2.1.dsci.v1",
        "identity": json.dumps(identity),
        "provenance": json.dumps({"step": 8000}),
    }
    tensors = {"tokens": torch.full((4, 4096), 2.0), "anchor": torch.ones(4, 4096)}
    path = tmp_path / "step-008000.safetensors"
    artifact = load_artifact(save(path, tensors, metadata))
    assert artifact.family == "qwen-image-2.1"
    assert artifact.metadata["model_revision"] == identity["revision"]
    assert torch.equal(artifact.tokens, tensors["tokens"])
    assert torch.equal(artifact.tensors["anchor"], tensors["anchor"])
    plan = plan_guidance(
        resolve_model_identity(native_model("qwen-image-2.1")),
        GuidanceStack([StackEntry(artifact)]),
    )
    assert plan.branches[-1].artifact is artifact
    with pytest.raises(GuidanceError, match="DSCI_EMBEDDING_MODEL_MISMATCH"):
        plan_guidance(
            resolve_model_identity(native_model("qwen-image")),
            GuidanceStack([StackEntry(artifact)]),
        )
    revised = plan_guidance(
        resolve_model_identity(native_model("qwen-image-2.1", model_revision="a" * 40)),
        GuidanceStack([StackEntry(artifact)]),
    )
    assert any("model_revision" in warning and "differs" in warning for warning in revised.warnings)
    for changed in (
        {"route": "append_denoiser_space_rows_before_target_slots"},
        {"boundary": "post_txt_in_pre_joint_sequence"},
    ):
        save(path, tensors, {**metadata, "identity": json.dumps({**identity, **changed})})
        with pytest.raises(GuidanceError, match="different append boundary"):
            load_artifact(path)
    save(path, {"tokens": tensors["tokens"].half(), "anchor": tensors["anchor"]}, metadata)
    loaded_half = load_artifact(path)
    assert loaded_half.tokens.dtype == torch.float32
    assert loaded_half.tensors["anchor"].dtype == torch.float32


def test_migration_does_not_overwrite_conflicting_provenance(tmp_path, bank):
    source = bank()
    path = save(tmp_path / "z.safetensors", {"tokens": source.tokens}, source.metadata)
    with pytest.raises(GuidanceError, match="cannot overwrite"):
        import_qwen(path, tmp_path / "wrong.safetensors")


@pytest.mark.parametrize(
    "change",
    [
        {"num_tokens": 99},
        {"family": "unknown"},
        {"schema_version": 99},
        {"method": "kv-prefix"},
        {"injection_space": "raw-qwen"},
        {"anchor_semantics": "reference"},
    ],
)
def test_metadata_contract_errors(change, tmp_path, bank):
    artifact = bank()
    path = save(
        tmp_path / "invalid.safetensors",
        {"tokens": artifact.tokens},
        {**artifact.metadata, **change},
    )
    with pytest.raises(GuidanceError):
        load_artifact(path)


@pytest.mark.parametrize(
    "tokens",
    [
        torch.ones(2, 1024),
        torch.ones(2, 2560, dtype=torch.int32),
        torch.full((2, 2560), float("nan")),
        torch.ones(0, 2560),
    ],
)
def test_invalid_tensors(tokens, tmp_path, bank):
    path = save(tmp_path / "invalid.safetensors", {"tokens": tokens}, bank().metadata)
    with pytest.raises(GuidanceError):
        load_artifact(path)


def test_safe_pt_and_limits(tmp_path, bank):
    artifact = bank()
    path = tmp_path / "valid.pt"
    torch.save({"tokens": artifact.tokens, "metadata": dict(artifact.metadata)}, path)
    assert load_artifact(path).family == "z-image"
    with pytest.raises(GuidanceError, match="size limit"):
        load_artifact(path, max_bytes=16)
    torch.save({"unsupported": object()}, path)
    with pytest.raises(GuidanceError):
        load_artifact(path)


def test_replacement_changes_content_identity(tmp_path, bank):
    a, b = bank(), bank(value=2)
    path = save(tmp_path / "same.safetensors", {"tokens": a.tokens}, a.metadata)
    first = load_artifact(path)
    save(path, {"tokens": b.tokens}, b.metadata)
    second = load_artifact(path)
    assert first.sha256 != second.sha256
    assert torch.all(first.tokens == 1)
    assert torch.all(second.tokens == 2)


def test_malformed_file_and_unknown_payload_are_actionable(tmp_path, bank):
    path = tmp_path / "broken.safetensors"
    path.write_bytes(b"bad")
    with pytest.raises(GuidanceError, match="Truncated"):
        load_artifact(path)
    save(path, {"tokens": bank().tokens, "extra": torch.ones(1)}, bank().metadata)
    with pytest.raises(GuidanceError, match="Unregistered tensor"):
        load_artifact(path)


def test_validation_rechecks_mutated_disabled_bank(bank):
    artifact = bank()
    artifact.tokens[0, 0] = float("nan")
    with pytest.raises(GuidanceError, match="finite"):
        validate_artifact(artifact)


def test_zimage_r2b_preserves_native_arithmetic(tmp_path):
    anchor = torch.randn(1, 4, 2560) * 100
    delta = torch.randn_like(anchor) * 0.001
    metadata = dict(
        format="kef-zimage-research-v1",
        route=json.dumps(dict(mode="append", carrier_mode="separate", num_tokens=4)),
        metadata=json.dumps({"model_revision": "a" * 40}),
    )
    source = save(tmp_path / "r2b.safetensors", {"anchor": anchor, "delta": delta}, metadata)
    artifact = load_artifact(source)
    assert torch.equal(artifact.tokens, (anchor + ((anchor + delta) - anchor))[0])
    assert torch.equal(artifact.tensors["residual"], delta[0])
    metadata["route"] = json.dumps(dict(mode="append", carrier_mode="inline", num_tokens=4))
    save(source, {"anchor": anchor, "delta": delta}, metadata)
    with pytest.raises(GuidanceError, match="separate-carrier"):
        load_artifact(source)


def test_malformed_provenance_is_actionable(bank):
    from dataclasses import replace

    artifact = bank()
    with pytest.raises(GuidanceError, match="model_id must be a nonempty string"):
        validate_artifact(replace(artifact, metadata={**artifact.metadata, "model_id": []}))


@pytest.mark.parametrize(
    "family,metadata,tensors",
    [
        (
            "qwen-image-2.1",
            {"format": "kef.qwen-image-2.1.dsci.v1"},
            {"tokens": torch.ones(2, 4096), "anchor": torch.zeros(2, 4096)},
        ),
        (
            "anima",
            {"format": "kef-anima-post-adapter-v1", "route": "append"},
            {"tokens": torch.ones(2, 1024), "anchor": torch.zeros(2, 1024)},
        ),
        (
            "z-image",
            {"format": "kef-z-image-dsci-v2", "backend": "z-image"},
            {"anchor": torch.zeros(2, 2560), "residual": torch.ones(2, 2560)},
        ),
        (
            "krea2",
            {"format": "kef-krea2-layerwise-v1"},
            {"tokens": torch.ones(2, 12, 2560), "anchor": torch.zeros(2, 12, 2560)},
        ),
    ],
)
def test_native_provenance_is_optional(family, metadata, tensors, tmp_path):
    artifact = load_artifact(save(tmp_path / "native.safetensors", tensors, metadata))
    assert artifact.family == family
    assert "model_revision" not in artifact.metadata


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_unlabeled_legacy_nonfinite_rejected(value, tmp_path):
    with pytest.raises(GuidanceError, match="finite"):
        load_artifact(
            save(
                tmp_path / "bad.safetensors",
                {"tokens": torch.full((2, 3584), value)},
                {"method": "dsci"},
            )
        )


@pytest.mark.parametrize("family", FAMILY_CONTRACTS)
def test_common_schema_administrative_defaults(family, bank, tmp_path):
    source = bank(family)
    artifact = load_artifact(
        save(
            tmp_path / "minimal.safetensors",
            {"tokens": source.tokens},
            {"format": "kef-guidance-v1", "family": family},
        )
    )
    assert artifact.family == family
    assert torch.equal(artifact.tokens, source.tokens)
