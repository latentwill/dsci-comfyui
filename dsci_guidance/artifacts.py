"""Versioned DSCI artifacts, with safe, content-addressed container readers.

Importing this module needs neither torch, safetensors, nor ComfyUI. Tensor
dependencies are loaded only when an artifact is read or validated. No reader
ever enables pickle code execution. Supports both ``dsci-*`` and legacy
``kef-*`` formats across all six model families.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .errors import GuidanceError, log_event

SCHEMA_VERSION = 1
COMMON_FORMAT = "dsci-guidance-v1"
COMMON_FORMATS = frozenset({"dsci-guidance-v1", "kef-guidance-v1"})
AUXILIARY_TENSOR_PREFIXES = ("dsci_training.", "kef_training.")
MAX_ARTIFACT_BYTES = 512 * 1024 * 1024
FAMILY_CONTRACTS = MappingProxyType(
    {
        "qwen-image": (2, 3584, "pre-text-normalization"),
        "qwen-image-2.1": (2, 4096, "post_encoder_pre_txt_in"),
        "krea2": (3, 2560, "pre-text-fusion"),
        "flux2-klein-9b": (2, 12288, "pre-text-projection"),
        "z-image": (2, 2560, "post-qwen3-penultimate-pre-cap-embedder"),
        "anima": (2, 1024, "post-text-adapter"),
    }
)


def _invalid(message: str, **context: Any) -> GuidanceError:
    return GuidanceError(
        "DSCI_ARTIFACT_INVALID",
        message,
        fix="Choose an embedding for this model. Check the file if it cannot be read.",
        **context,
    )


def _optional_json(value: Any, name: str) -> dict[str, Any]:
    """Absent nested provenance is absent; present-but-malformed provenance is an error."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    try:
        result = json.loads(value)
    except (ValueError, TypeError) as exc:
        raise _invalid(f"Nested {name} JSON is malformed.", field=name) from exc
    if not isinstance(result, dict):
        raise _invalid(f"Nested {name} JSON must be an object.", field=name)
    return result


def _lineage(provenance: dict[str, Any]) -> dict[str, Any]:
    """Label how a bank was produced, from its own nested metadata only."""
    projection = provenance.get("projection")
    if projection is not None:
        if not isinstance(projection, dict) or not isinstance(
            provenance.get("parent_run_identity"), str
        ):
            raise _invalid(
                "Projected lineage needs a projection record and parent_run_identity.",
                field="projection",
            )
        return {
            "kind": "projected",
            "parent_sha256": projection.get("parent_sha256"),
            "parent_run_identity": provenance["parent_run_identity"],
            "parent_training_step": provenance.get("parent_training_step"),
            "recipe": projection.get("recipe"),
        }
    if isinstance(provenance.get("run_identity"), str) and type(provenance.get("step")) is int:
        return {
            "kind": "trained",
            "run_identity": provenance["run_identity"],
            "step": provenance["step"],
        }
    return {"kind": "unlabeled"}


def _integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
        raise _invalid(f"{name} must be an integer.", field=name)
    return int(value)


@dataclass(frozen=True, eq=False)
class GuidanceArtifact:
    tokens: Any
    metadata: Mapping[str, Any]
    sha256: str
    source_name: str
    tensors: Mapping[str, Any] = field(default_factory=dict, repr=False)
    import_report: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Tensor payloads are treated as read-only by consumers; mapping copies
        # prevent external metadata dictionaries from changing routing afterward.
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        object.__setattr__(self, "tensors", MappingProxyType(dict(self.tensors)))
        object.__setattr__(self, "source_name", Path(self.source_name).name)

    @property
    def family(self) -> str:
        return self.metadata["family"]

    @property
    def num_tokens(self) -> int:
        return int(self.tokens.shape[0])

    @property
    def method(self) -> str:
        return self.metadata["method"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "sha256": self.sha256,
            "family": self.family,
            "variant": self.metadata.get("variant"),
            "method": self.method,
            "schema_version": SCHEMA_VERSION,
            "shape": list(self.tokens.shape),
            "dtype": str(self.tokens.dtype),
            "injection_space": self.metadata["injection_space"],
            "lineage": self.metadata.get("lineage"),
            "import_report": list(self.import_report),
        }


def _check_tensor(tensor: Any, name: str) -> None:
    import torch

    if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
        raise _invalid(f"{name} must be a dense tensor.", field=name)
    if tensor.device.type == "meta" or not tensor.is_floating_point():
        raise _invalid(f"{name} must contain real floating-point values.", field=name)
    if tensor.numel() == 0 or not bool(torch.isfinite(tensor).all().item()):
        raise _invalid(f"{name} must be nonempty and finite.", field=name)


def validate_artifact(artifact: GuidanceArtifact) -> None:
    """Revalidate even disabled slots before constructing a sampling plan."""
    if not isinstance(artifact, GuidanceArtifact):
        raise _invalid("Expected a loaded DSCI artifact.")
    meta = artifact.metadata
    if artifact.family == "unresolved":
        candidates = meta.get("compatible_families", ())
        if not candidates:
            raise _invalid("Embedding has no supported tensor layout.")
        for family in candidates:
            validate_artifact(resolve_artifact(artifact, family))
        return
    for key in (
        "schema_version",
        "family",
        "method",
        "method_version",
        "injection_space",
        "num_tokens",
        "anchor_semantics",
    ):
        if key not in meta:
            raise _invalid(
                f"Missing required metadata: {key}.",
                field=key,
                source_name=artifact.source_name,
            )
    for key in ("family", "method", "injection_space", "anchor_semantics"):
        if not isinstance(meta[key], str):
            raise _invalid(f"{key} must be a string.", field=key)
    for key in (
        "model_id",
        "model_revision",
        "text_encoder_revision",
        "tokenizer_revision",
        "adapter_revision",
        "model_identity",
        "variant",
        "encoder",
    ):
        if key in meta and (not isinstance(meta[key], str) or not meta[key].strip()):
            raise _invalid(f"{key} must be a nonempty string.", field=key)
    if _integer(meta["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise _invalid(
            "Unsupported artifact schema version.",
            expected=SCHEMA_VERSION,
            actual=meta["schema_version"],
        )
    if meta["method"] != "append" or _integer(meta["method_version"], "method_version") != 1:
        raise GuidanceError(
            "DSCI_METHOD_UNSUPPORTED",
            "Only the registered append v1 endpoint is supported.",
            fix="Use a supported append artifact.",
            actual=meta["method"],
        )
    if meta["family"] not in FAMILY_CONTRACTS:
        raise _invalid("Unregistered artifact family.", actual=meta["family"])
    rank, width, space = FAMILY_CONTRACTS[meta["family"]]
    _check_tensor(artifact.tokens, "tokens")
    shape = tuple(artifact.tokens.shape)
    if len(shape) != rank or shape[-1] != width or (rank == 3 and shape[1] != 12):
        raise _invalid(
            "Tensor shape does not match the declared family.",
            family=meta["family"],
            expected=f"(N,12,{width})" if rank == 3 else f"(N,{width})",
            actual=shape,
        )
    if meta["injection_space"] != space:
        raise GuidanceError(
            "DSCI_METHOD_UNSUPPORTED",
            "Artifact targets a different injection endpoint.",
            expected=space,
            actual=meta["injection_space"],
            fix="Use the family's registered append endpoint.",
        )
    if _integer(meta["num_tokens"], "num_tokens") != shape[0]:
        raise _invalid("num_tokens metadata disagrees with tensor shape.", actual=shape)
    for key in ("hidden_dim", "text_hidden_dim", "stacked_dim"):
        if key in meta and _integer(meta[key], key) != width:
            raise _invalid(
                f"{key} metadata disagrees with tensor width.",
                expected=width,
                actual=meta[key],
            )
    if rank == 3 and _integer(meta.get("num_text_layers", 0), "num_text_layers") != 12:
        raise _invalid("Krea 2 requires an explicitly declared 12-layer layout.")
    if meta["anchor_semantics"] not in {"none", "reference", "anchor-plus-residual"}:
        raise _invalid("Unknown anchor semantics.", actual=meta["anchor_semantics"])
    for key, tensor in artifact.tensors.items():
        _check_tensor(tensor, key)
        if tuple(tensor.shape) != shape:
            raise _invalid(
                f"{key} shape differs from the endpoint tokens.",
                expected=shape,
                actual=tuple(tensor.shape),
            )
    if meta["anchor_semantics"] != "none" and "anchor" not in artifact.tensors:
        raise _invalid("Declared anchor semantics require an anchor tensor.")
    if meta["anchor_semantics"] == "anchor-plus-residual" and "residual" not in artifact.tensors:
        raise _invalid("Anchor-plus-residual semantics require a residual tensor.")
    expected_keys = {
        "none": {"tokens"},
        "reference": {"tokens", "anchor"},
        "anchor-plus-residual": {"anchor", "residual"},
    }[meta["anchor_semantics"]]
    if artifact.tensors and set(artifact.tensors) != expected_keys:
        raise _invalid("Tensor keys conflict with the declared anchor semantics.")
    if not set(artifact.tensors).issubset({"tokens", "anchor", "residual"}):
        raise _invalid("Unregistered tensor keys.")
    if not isinstance(artifact.sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256):
        raise _invalid("Artifact requires a SHA-256 content identity.")


def _normalize(
    tensors: dict[str, Any],
    metadata: dict[str, Any],
    digest: str,
    migration: Mapping[str, Any] | None,
) -> tuple[Any, dict[str, Any], tuple[str, ...]]:
    meta = dict(metadata)
    report: list[str] = []
    native_format = meta.get("format")

    if native_format in {"dsci.qwen-image-2.1.v1", "kef.qwen-image-2.1.dsci.v1"}:
        import torch

        identity = _optional_json(meta.get("identity"), "identity")
        allowed_ids = {"Qwen/Qwen-Image-2.1", "Comfy-Org/Qwen-Image-2.1"}
        if "model_id" in identity and identity["model_id"] not in allowed_ids:
            raise _invalid("Qwen Image 2.1 artifact has a different model ID.")
        expected = {
            "hidden_dim": 4096,
            "boundary": "post_encoder_pre_txt_in",
            "route": "append_text_before_target_slots",
        }
        if any(key in identity and identity[key] != value for key, value in expected.items()):
            raise _invalid("Qwen Image 2.1 artifact has a different append boundary.")
        if set(tensors) != {"tokens", "anchor"}:
            raise _invalid("Qwen Image 2.1 requires tokens and anchor tensors.")
        for key in ("tokens", "anchor"):
            _check_tensor(tensors[key], key)
            if tensors[key].dtype != torch.float32:
                tensors[key] = tensors[key].float()
        if tensors["tokens"].shape != tensors["anchor"].shape:
            raise _invalid("Qwen Image 2.1 tokens and anchor shapes differ.")
        if tensors["tokens"].ndim != 2 or not 0 < tensors["tokens"].shape[0] <= 256:
            raise _invalid("Qwen Image 2.1 requires 1 to 256 conditioning tokens.")
        defaults = dict(
            schema_version=1,
            family="qwen-image-2.1",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["qwen-image-2.1"][2],
            anchor_semantics="reference",
            num_tokens=tensors["tokens"].shape[0],
            hidden_dim=4096,
        )
        if "model_id" in identity:
            meta["model_id"] = identity["model_id"]
        if "revision" in identity:
            meta["model_revision"] = identity["revision"]
        report.append(f"Registered import: {native_format}.")
    elif native_format in {"dsci-qwen-image-append-v1", "kef-qwen-image-append-v1"}:
        if "tokens" not in tensors and "concept_tokens" in tensors:
            tensors["tokens"] = tensors.pop("concept_tokens")
        if "tokens" not in tensors:
            raise _invalid("Qwen Image append artifact requires a tokens tensor.")
        _check_tensor(tensors["tokens"], "tokens")
        semantics = "reference" if "anchor" in tensors else "none"
        defaults = dict(
            schema_version=1,
            family="qwen-image",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["qwen-image"][2],
            anchor_semantics=semantics,
            num_tokens=tensors["tokens"].shape[0],
            hidden_dim=3584,
        )
        report.append(f"Registered import: {native_format}.")
    elif native_format in {"dsci-krea2-layerwise-v1", "kef-krea2-layerwise-v1"}:
        defaults = dict(
            schema_version=1,
            family="krea2",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["krea2"][2],
            anchor_semantics="reference",
        )
        if not {"tokens", "anchor"}.issubset(tensors):
            raise _invalid("Krea layerwise v1 requires tokens and anchor tensors.")
        report.append(f"Registered import: {native_format}.")
    elif native_format in {"dsci-z-image-v2", "kef-z-image-dsci-v2"}:
        if meta.get("backend", "z-image") not in {"z-image", "z-image-base", "z-image-turbo"}:
            raise _invalid("Z Image native backend metadata does not match.")
        defaults = dict(
            schema_version=1,
            family="z-image",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["z-image"][2],
            anchor_semantics="anchor-plus-residual",
        )
        if not {"anchor", "residual"}.issubset(tensors):
            raise _invalid("Z Image DSCI v2 requires anchor and residual tensors.")
        for key in ("anchor", "residual"):
            _check_tensor(tensors[key], key)
        if tensors["anchor"].shape != tensors["residual"].shape:
            raise _invalid("Z Image anchor and residual shapes differ.")
        report.append(f"Registered import: {native_format}; endpoint is anchor + residual.")
    elif native_format in {"dsci-flux2-v1", "kef-flux2-dsci-v1"}:
        allowed_backends = {
            "klein-base-9b",
            "klein-9b",
            "flux-klein-9b-base",
            "flux-klein-9b-distilled",
        }
        if meta.get("backend", "klein-9b") not in allowed_backends:
            raise _invalid(
                "Only FLUX.2 Klein 9B append artifacts are supported; 4B and Dev need different encoders."
            )
        if (
            meta.get("injection_space", "qwen3-8b-stacked-layers-9-18-27")
            != "qwen3-8b-stacked-layers-9-18-27"
        ):
            raise _invalid("Klein 9B requires Qwen3-8B layers 9, 18, 27.")
        meta["native_injection_space"] = meta.pop(
            "injection_space", "qwen3-8b-stacked-layers-9-18-27"
        )
        defaults = dict(
            schema_version=1,
            family="flux2-klein-9b",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["flux2-klein-9b"][2],
            anchor_semantics="anchor-plus-residual",
        )
        if _integer(meta.get("stacked_dim", 12288), "stacked_dim") != 12288:
            raise _invalid("Klein 9B requires stacked_dim=12288.")
        report.append(f"Registered import: {native_format}, Klein 9B append.")
    elif native_format in {"dsci-anima-post-adapter-v1", "kef-anima-post-adapter-v1"}:
        if meta.get("route") != "append":
            raise _invalid("Anima currently supports append artifacts, not padding replacement.")
        provenance = _optional_json(meta.get("provenance"), "provenance")
        model_id_value = provenance.get("model_identity")
        if model_id_value:
            meta.setdefault(
                "model_identity",
                model_id_value
                if isinstance(model_id_value, str)
                else json.dumps(model_id_value, sort_keys=True),
            )
        defaults = dict(
            schema_version=1,
            family="anima",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["anima"][2],
            anchor_semantics="reference",
        )
        if not {"tokens", "anchor"}.issubset(tensors):
            raise _invalid("Anima requires tokens and anchor tensors.")
        _check_tensor(tensors["tokens"], "tokens")
        defaults["num_tokens"] = tensors["tokens"].shape[0]
        report.append(f"Registered import: {native_format}, append after native adaptation.")
    elif native_format == "kef-zimage-research-v1":
        route = _optional_json(meta.get("route"), "route")
        provenance = _optional_json(meta.get("metadata"), "metadata")
        if (
            route.get("mode") != "append"
            or route.get("carrier_mode") != "separate"
            or route.get("direction_only", False)
        ):
            raise _invalid(
                "Only separate-carrier append Z Image research artifacts (R2-B) are supported."
            )
        if set(tensors) != {"anchor", "delta"}:
            raise _invalid("Z Image research append requires anchor and delta tensors.")
        for key in ("anchor", "delta"):
            _check_tensor(tensors[key], key)
            if tensors[key].ndim == 3 and tensors[key].shape[0] == 1:
                continue
            if tensors[key].ndim != 2:
                raise _invalid(
                    "Z Image research append requires (1, N, 2560) or (N, 2560) tensors."
                )
        if tensors["anchor"].ndim == 3:
            tensors["anchor"] = tensors["anchor"][0]
        if tensors["delta"].ndim == 3:
            tensors["delta"] = tensors["delta"][0]
        tensors["residual"] = tensors.pop("delta")
        defaults = dict(
            schema_version=1,
            family="z-image",
            method="append",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["z-image"][2],
            anchor_semantics="anchor-plus-residual",
            num_tokens=_integer(route.get("num_tokens"), "route.num_tokens"),
        )
        for key in (
            "model_id",
            "model_revision",
            "text_encoder_revision",
            "tokenizer_revision",
        ):
            if key in provenance:
                if key in meta and meta[key] != provenance[key]:
                    raise _invalid(f"Research provenance conflicts with {key}.")
                meta[key] = provenance[key]
        meta["lineage"] = _lineage(provenance)
        report.append("Registered R2-B append import: retained anchor and residual from delta.")
    else:
        defaults = {}
        if native_format is not None and native_format not in COMMON_FORMATS:
            raise GuidanceError(
                "DSCI_METHOD_UNSUPPORTED",
                "Artifact format has no registered native reader.",
                actual=native_format,
                fix="Use a registered append artifact or implement its validated importer.",
            )

    if defaults and tensors:
        first = next(iter(tensors.values()))
        defaults.setdefault("num_tokens", first.shape[0])
        if defaults.get("family") == "krea2":
            defaults.setdefault("num_text_layers", 12)
    if not defaults and meta.get("family") in FAMILY_CONTRACTS:
        family = meta["family"]
        semantics = {
            frozenset({"tokens"}): "none",
            frozenset({"tokens", "anchor"}): "reference",
            frozenset({"anchor", "residual"}): "anchor-plus-residual",
        }.get(frozenset(tensors))
        if semantics:
            first = next(iter(tensors.values()))
            for key, value in dict(
                schema_version=1,
                method="append",
                method_version=1,
                injection_space=FAMILY_CONTRACTS[family][2],
                anchor_semantics=semantics,
                num_tokens=first.shape[0],
            ).items():
                meta.setdefault(key, value)
            if family == "krea2":
                meta.setdefault("num_text_layers", 12)
    for key, value in defaults.items():
        if key == "method" and value == "append" and meta.get(key) == "dsci":
            meta["native_method"] = "dsci"
            meta[key] = value
            continue
        if key in meta and str(meta[key]) != str(value):
            raise _invalid(
                f"Native format conflicts with {key} metadata.",
                expected=value,
                actual=meta[key],
            )
        meta[key] = value
    if migration is not None:
        if migration.get("source_sha256") != digest or not migration.get("evidence"):
            raise _invalid(
                "Migration record must match the file SHA-256 and cite validation evidence."
            )
        imported = migration.get("metadata")
        if not isinstance(imported, Mapping):
            raise _invalid("Migration record requires a metadata mapping.")
        for key, value in imported.items():
            if key in meta and str(meta[key]) != str(value):
                raise _invalid(f"Migration cannot overwrite existing {key} metadata.")
            meta[key] = value
        report.append("Applied a content-bound migration record; original metadata retained.")
    # Historical Qwen writer used method=dsci. Only bind directly when family/encoder
    # provenance is explicit; otherwise leave family unresolved for MODEL matching.
    qwen_declared = meta.get("family") == "qwen-image" or meta.get("encoder") == "qwen2.5-vl"
    if native_format is None and meta.get("method") == "dsci" and qwen_declared:
        if meta.get("token_position", "append") != "append":
            raise _invalid("Only appended legacy Qwen tokens are supported.")
        meta["native_method"] = meta["method"]
        native_defaults = dict(
            schema_version=1,
            family="qwen-image",
            method_version=1,
            injection_space=FAMILY_CONTRACTS["qwen-image"][2],
            anchor_semantics="none",
        )
        for key, value in native_defaults.items():
            if key in meta and str(meta[key]) != str(value):
                raise _invalid(f"Legacy Qwen metadata conflicts with {key}.")
            meta[key] = value
        meta["method"] = "append"
        _check_tensor(tensors.get("tokens"), "tokens")
        count = tensors["tokens"].shape[0]
        if "num_tokens" in meta and _integer(meta["num_tokens"], "num_tokens") != count:
            raise _invalid("Legacy num_tokens disagrees with tokens.")
        meta["num_tokens"] = count
        report.append("Registered legacy Qwen DSCI import with explicit family/encoder provenance.")
    elif (
        native_format is None
        and "schema_version" not in meta
        and meta.get("method") in (None, "dsci", "append")
    ):
        if meta.get("token_position", "append") != "append":
            raise _invalid("This embedding uses a different token position; use an append bank.")
        if set(tensors) != {"tokens"}:
            raise _invalid("Unlabeled embeddings require a single tokens endpoint.")
        _check_tensor(tensors["tokens"], "tokens")
        shape = tuple(tensors["tokens"].shape)
        candidates = tuple(
            family
            for family, (rank, width, _) in FAMILY_CONTRACTS.items()
            if len(shape) == rank and shape[-1] == width and (rank != 3 or shape[1] == 12)
        )
        declared = meta.get("family")
        hints = {"qwen2.5-vl": "qwen-image", "qwen3-8b": "flux2-klein-9b"}
        hinted = hints.get(meta.get("encoder"))
        if meta.get("model") == "flux2-klein-9b":
            hinted = "flux2-klein-9b"
        if hinted and declared and hinted != declared:
            raise _invalid("Embedding model and encoder labels disagree.")
        family = declared or hinted
        if family and family not in candidates:
            raise _invalid("Embedding tensor shape does not match its model label.")
        if family == "flux2-klein-9b" and meta.get("out_layers", "9,18,27") != "9,18,27":
            raise _invalid("Klein 9B requires encoder layers 9, 18, 27.")
        if not candidates:
            raise _invalid("Embedding tensor shape is not supported by the six model routes.")
        if "num_tokens" in meta and _integer(meta["num_tokens"], "num_tokens") != shape[0]:
            raise _invalid("num_tokens disagrees with the embedding tensor.")
        if "injection_space" in meta and (
            not family or meta["injection_space"] != FAMILY_CONTRACTS[family][2]
        ):
            raise _invalid("Embedding declares a different injection endpoint.")
        meta.update(
            schema_version=1,
            family=family or "unresolved",
            method="append",
            method_version=1,
            num_tokens=shape[0],
            anchor_semantics="none",
            injection_space=FAMILY_CONTRACTS[family][2] if family else "model-resolved",
        )
        if len(shape) == 3:
            meta.setdefault("num_text_layers", 12)
        if not family:
            meta["compatible_families"] = candidates
        report.append("Legacy endpoint accepted; unlabeled family is resolved by connected MODEL.")

    if meta.get("anchor_semantics") == "anchor-plus-residual":
        if not {"anchor", "residual"}.issubset(tensors):
            raise _invalid("Missing anchor/residual endpoint tensors.")
        _check_tensor(tensors["anchor"], "anchor")
        _check_tensor(tensors["residual"], "residual")
        if tensors["anchor"].shape != tensors["residual"].shape:
            raise _invalid("Anchor/residual shape mismatch.")
        tokens = tensors["anchor"].float() + tensors["residual"].float()
        if native_format == "kef-zimage-research-v1":
            anchor = tensors["anchor"].float()
            tokens = anchor + (tokens - anchor)
        if "tokens" in tensors:
            raise _invalid(
                "Anchor-plus-residual artifacts must not also specify an ambiguous tokens endpoint."
            )
    else:
        tokens = tensors.get("tokens")
    return tokens, meta, tuple(report)


def resolve_artifact(artifact: GuidanceArtifact, family: str) -> GuidanceArtifact:
    """Bind an unlabeled endpoint to the connected architecture, never its lineage."""
    if artifact.family != "unresolved":
        return artifact
    if family not in artifact.metadata["compatible_families"]:
        raise GuidanceError(
            "DSCI_EMBEDDING_MODEL_MISMATCH",
            f"Embedding layout {tuple(artifact.tokens.shape)} does not fit {family}.",
            fix="Choose an embedding for the connected model.",
        )
    return replace(
        artifact,
        metadata={
            **artifact.metadata,
            "family": family,
            "injection_space": FAMILY_CONTRACTS[family][2],
        },
    )


def load_artifact(
    path: str | Path,
    *,
    migration_metadata: Mapping[str, Any] | None = None,
    max_bytes: int = MAX_ARTIFACT_BYTES,
    expected_sha256: str | None = None,
) -> GuidanceArtifact:
    """Read one immutable byte snapshot; replacing a path changes its hash.

    Legacy .pt uses torch.load(weights_only=True) exclusively. Unannotated legacy
    endpoints are bound to the connected model without inventing training lineage.
    Auxiliary trainer keys (``dsci_training.*`` / ``kef_training.*``) are ignored.
    """
    source = Path(path)
    if source.suffix.lower() not in {".safetensors", ".pt"}:
        raise _invalid("Expected a .safetensors or legacy .pt artifact.", source_name=source.name)
    if not isinstance(max_bytes, int) or isinstance(max_bytes, bool) or max_bytes <= 0:
        raise _invalid("max_bytes must be a positive integer.")
    try:
        with source.open("rb") as handle:
            payload = handle.read(max_bytes + 1)
        if len(payload) > max_bytes:
            raise _invalid(
                "Artifact exceeds the configured file size limit.",
                source_name=source.name,
            )
        digest = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise _invalid(
                "Artifact bytes differ from the required reference SHA-256.",
                source_name=source.name,
                expected=expected_sha256,
                actual=digest,
            )
        if source.suffix.lower() == ".safetensors":
            from safetensors.torch import load

            if len(payload) < 8:
                raise _invalid("Truncated safetensors header.")
            header_size = int.from_bytes(payload[:8], "little")
            if not 2 <= header_size <= min(len(payload) - 8, 16 * 1024 * 1024):
                raise _invalid("Invalid or oversized safetensors metadata header.")
            header = json.loads(payload[8 : 8 + header_size])
            metadata = header.get("__metadata__", {})
            tensors = load(payload)
        else:
            import torch

            if zipfile.is_zipfile(io.BytesIO(payload)):
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    if sum(item.file_size for item in archive.infolist()) > max_bytes:
                        raise _invalid("Legacy archive exceeds the uncompressed size limit.")
            data = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
            if not isinstance(data, dict):
                raise _invalid("Legacy .pt artifact must contain a tensor/metadata dictionary.")
            metadata = data.get("metadata", {})
            if not isinstance(metadata, dict):
                raise _invalid("Legacy metadata must be a dictionary.")
            metadata = dict(metadata)
            tensors = {}
            for key, value in data.items():
                if isinstance(value, torch.Tensor):
                    tensors[key] = value
                elif key != "metadata":
                    if key in metadata and metadata[key] != value:
                        raise _invalid(f"Conflicting legacy metadata for {key}.")
                    metadata[key] = value
        if not isinstance(metadata, dict) or any(not isinstance(key, str) for key in metadata):
            raise _invalid("Artifact metadata must be a string-keyed dictionary.")
        # Strip trainer auxiliary metadata tensors (e.g. kef_training.initial / kef_training.tokens).
        tensors = {
            key: value
            for key, value in tensors.items()
            if not key.startswith(AUXILIARY_TENSOR_PREFIXES)
        }
        native_format = metadata.get("format")
        if native_format == "kef-zimage-research-v1":
            allowed = {"anchor", "delta"}
        elif native_format in {"dsci-qwen-image-append-v1", "kef-qwen-image-append-v1"}:
            allowed = {"tokens", "concept_tokens", "anchor"}
        else:
            allowed = {"tokens", "anchor", "residual"}
        if not set(tensors).issubset(allowed):
            raise _invalid("Unregistered tensor keys; this may be a different artifact method.")
        tokens, normalized, report = _normalize(tensors, metadata, digest, migration_metadata)
        artifact = GuidanceArtifact(tokens, normalized, digest, source.name, tensors, report)
        validate_artifact(artifact)
    except GuidanceError:
        raise
    except ImportError as exc:
        raise _invalid(
            "Artifact reader dependency is missing; install torch and safetensors.",
            source_name=source.name,
        ) from exc
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        AttributeError,
    ) as exc:
        raise _invalid(
            "Artifact could not be safely read or decoded.", source_name=source.name
        ) from exc
    except Exception as exc:
        log_event(
            logging.ERROR,
            "DSCI_ARTIFACT_INVALID",
            "Unexpected artifact reader failure.",
            source_name=source.name,
            exc_info=True,
        )
        raise _invalid(
            "Artifact reader failed; see the local diagnostic log.",
            source_name=source.name,
        ) from exc
    log_event(
        logging.INFO,
        "DSCI_ARTIFACT_LOADED",
        "Artifact validated.",
        source_name=artifact.source_name,
        sha256=artifact.sha256,
        family=artifact.family,
    )
    return artifact
