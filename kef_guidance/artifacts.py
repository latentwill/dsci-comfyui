"""Versioned KEF artifacts, with safe, content-addressed container readers.

Importing this module needs neither torch, safetensors, nor ComfyUI. Tensor
dependencies are loaded only when an artifact is read or validated. No reader
ever enables pickle code execution. Native importers preserve original tensors
and metadata; the unified endpoint is derived only from a registered format.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from .errors import GuidanceError, log_event

SCHEMA_VERSION = 1
COMMON_FORMAT = "kef-guidance-v1"
FAMILY_CONTRACTS = MappingProxyType({
    "qwen-image": (2, 3584, "pre-text-normalization"),
    "krea2": (3, 2560, "pre-text-fusion"),
    "flux2-klein-9b": (2, 12288, "pre-text-projection"),
    "z-image": (2, 2560, "post-qwen3-penultimate-pre-cap-embedder"),
    "anima": (2, 1024, "post-text-adapter"),
})


def _invalid(message: str, **context: Any) -> GuidanceError:
    return GuidanceError("KEF_ARTIFACT_INVALID", message,
                         fix="Re-export a valid artifact or supply a verified migration record.",
                         **context)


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
        return {"source_name": self.source_name, "sha256": self.sha256,
                "family": self.family, "variant": self.metadata.get("variant"),
                "method": self.method, "schema_version": SCHEMA_VERSION,
                "shape": list(self.tokens.shape), "dtype": str(self.tokens.dtype),
                "injection_space": self.metadata["injection_space"],
                "import_report": list(self.import_report)}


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
    meta = artifact.metadata
    for key in ("schema_version", "family", "method", "method_version",
                "injection_space", "num_tokens", "anchor_semantics"):
        if key not in meta:
            raise _invalid(f"Missing required metadata: {key}.", field=key,
                           source_name=artifact.source_name)
    if _integer(meta["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise _invalid("Unsupported artifact schema version.",
                       expected=SCHEMA_VERSION, actual=meta["schema_version"])
    if meta["method"] != "append" or _integer(meta["method_version"], "method_version") != 1:
        raise GuidanceError("KEF_METHOD_UNSUPPORTED", "Only the registered append v1 endpoint is supported.",
                            fix="Use a supported append artifact.", actual=meta["method"])
    if meta["family"] not in FAMILY_CONTRACTS:
        raise _invalid("Unregistered artifact family.", actual=meta["family"])
    rank, width, space = FAMILY_CONTRACTS[meta["family"]]
    _check_tensor(artifact.tokens, "tokens")
    shape = tuple(artifact.tokens.shape)
    if len(shape) != rank or shape[-1] != width or (rank == 3 and shape[1] != 12):
        raise _invalid("Tensor shape does not match the declared family.",
                       family=meta["family"], expected=f"(N,12,{width})" if rank == 3 else f"(N,{width})",
                       actual=shape)
    if meta["injection_space"] != space:
        raise GuidanceError("KEF_METHOD_UNSUPPORTED", "Artifact targets a different injection endpoint.",
                            expected=space, actual=meta["injection_space"],
                            fix="Use the family's registered append endpoint.")
    if _integer(meta["num_tokens"], "num_tokens") != shape[0]:
        raise _invalid("num_tokens metadata disagrees with tensor shape.", actual=shape)
    for key in ("hidden_dim", "text_hidden_dim"):
        if key in meta and _integer(meta[key], key) != width:
            raise _invalid(f"{key} metadata disagrees with tensor width.", expected=width, actual=meta[key])
    if rank == 3 and _integer(meta.get("num_text_layers", 0), "num_text_layers") != 12:
        raise _invalid("Krea 2 requires an explicitly declared 12-layer layout.")
    if meta["anchor_semantics"] not in {"none", "reference", "anchor-plus-residual"}:
        raise _invalid("Unknown anchor semantics.", actual=meta["anchor_semantics"])
    for key, tensor in artifact.tensors.items():
        _check_tensor(tensor, key)
        if tuple(tensor.shape) != shape:
            raise _invalid(f"{key} shape differs from the endpoint tokens.", expected=shape,
                           actual=tuple(tensor.shape))
    if meta["anchor_semantics"] != "none" and "anchor" not in artifact.tensors:
        raise _invalid("Declared anchor semantics require an anchor tensor.")
    if meta["anchor_semantics"] == "anchor-plus-residual" and "residual" not in artifact.tensors:
        raise _invalid("Anchor-plus-residual semantics require a residual tensor.")
    if not re.fullmatch(r"[0-9a-f]{64}", artifact.sha256):
        raise _invalid("Artifact requires a SHA-256 content identity.")


def _normalize(tensors: dict[str, Any], metadata: dict[str, Any], digest: str,
               migration: Mapping[str, Any] | None) -> tuple[Any, dict[str, Any], tuple[str, ...]]:
    meta = dict(metadata)
    report: list[str] = []
    native_format = meta.get("format")
    if native_format == "kef-krea2-layerwise-v1":
        defaults = dict(schema_version=1, family="krea2", method="append", method_version=1,
                        injection_space=FAMILY_CONTRACTS["krea2"][2], anchor_semantics="reference")
        if not {"tokens", "anchor"}.issubset(tensors):
            raise _invalid("Krea layerwise v1 requires tokens and anchor tensors.")
        report.append("Registered lossless import: kef-krea2-layerwise-v1.")
    elif native_format == "kef-z-image-dsci-v2":
        if meta.get("backend") != "z-image":
            raise _invalid("Z Image native backend metadata does not match.")
        defaults = dict(schema_version=1, family="z-image", method="append", method_version=1,
                        injection_space=FAMILY_CONTRACTS["z-image"][2], anchor_semantics="anchor-plus-residual")
        if not {"anchor", "residual"}.issubset(tensors):
            raise _invalid("Z Image DSCI v2 requires anchor and residual tensors.")
        for key in ("anchor", "residual"):
            _check_tensor(tensors[key], key)
        if tensors["anchor"].shape != tensors["residual"].shape:
            raise _invalid("Z Image anchor and residual shapes differ.")
        if not meta.get("model_id") or not re.fullmatch(r"[0-9a-f]{40}", str(meta.get("model_revision", ""))):
            raise _invalid("Z Image DSCI v2 requires model_id and immutable model_revision.")
        report.append("Registered lossless import: kef-z-image-dsci-v2; endpoint is anchor + residual.")
    else:
        defaults = {}
        if native_format not in (None, COMMON_FORMAT):
            raise GuidanceError("KEF_METHOD_UNSUPPORTED", "Artifact format has no registered native reader.",
                                actual=native_format, fix="Use a registered append artifact or implement its validated importer.")
    for key, value in defaults.items():
        if key in meta and str(meta[key]) != str(value):
            raise _invalid(f"Native format conflicts with {key} metadata.", expected=value, actual=meta[key])
        meta[key] = value
    if migration is not None:
        if migration.get("source_sha256") != digest or not migration.get("evidence"):
            raise _invalid("Migration record must match the file SHA-256 and cite validation evidence.")
        imported = migration.get("metadata")
        if not isinstance(imported, Mapping):
            raise _invalid("Migration record requires a metadata mapping.")
        for key, value in imported.items():
            if key in meta and str(meta[key]) != str(value):
                raise _invalid(f"Migration cannot overwrite existing {key} metadata.")
            meta[key] = value
        report.append("Applied a content-bound migration record; original metadata retained.")
    if meta.get("anchor_semantics") == "anchor-plus-residual":
        if not {"anchor", "residual"}.issubset(tensors):
            raise _invalid("Missing anchor/residual endpoint tensors.")
        _check_tensor(tensors["anchor"], "anchor")
        _check_tensor(tensors["residual"], "residual")
        if tensors["anchor"].shape != tensors["residual"].shape:
            raise _invalid("Anchor/residual shape mismatch.")
        # Native v2 evaluates in fp32. Preserve original stored tensors separately.
        tokens = tensors["anchor"].float() + tensors["residual"].float()
        if "tokens" in tensors:
            raise _invalid("Anchor-plus-residual artifacts must not also specify an ambiguous tokens endpoint.")
    else:
        tokens = tensors.get("tokens")
    return tokens, meta, tuple(report)


def load_artifact(path: str | Path, *, migration_metadata: Mapping[str, Any] | None = None,
                  max_bytes: int = 512 * 1024 * 1024) -> GuidanceArtifact:
    """Read one immutable byte snapshot; replacing a path changes its hash.

    Legacy .pt uses torch.load(weights_only=True) exclusively. Unannotated legacy
    banks need a content-bound migration record, never dimension-based inference.
    There is intentionally no path-only or tensor-object cache.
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
            raise _invalid("Artifact exceeds the configured file size limit.", source_name=source.name)
        digest = hashlib.sha256(payload).hexdigest()
        if source.suffix.lower() == ".safetensors":
            from safetensors.torch import load
            if len(payload) < 8:
                raise _invalid("Truncated safetensors header.")
            header_size = int.from_bytes(payload[:8], "little")
            if not 2 <= header_size <= min(len(payload) - 8, 16 * 1024 * 1024):
                raise _invalid("Invalid or oversized safetensors metadata header.")
            header = json.loads(payload[8:8 + header_size])
            metadata = header.get("__metadata__", {})
            tensors = load(payload)
        else:
            import torch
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
        if not set(tensors).issubset({"tokens", "anchor", "residual"}):
            raise _invalid("Unregistered tensor keys; this may be a different artifact method.")
        tokens, normalized, report = _normalize(tensors, metadata, digest, migration_metadata)
        artifact = GuidanceArtifact(tokens, normalized, digest, source.name, tensors, report)
        validate_artifact(artifact)
    except GuidanceError:
        raise
    except ImportError as exc:
        raise _invalid("Artifact reader dependency is missing; install torch and safetensors.", source_name=source.name) from exc
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError) as exc:
        raise _invalid("Artifact could not be safely read or decoded.", source_name=source.name) from exc
    except Exception as exc:
        log_event(logging.ERROR, "KEF_ARTIFACT_INVALID", "Unexpected artifact reader failure.",
                  source_name=source.name, exc_info=True)
        raise _invalid("Artifact reader failed; see the local diagnostic log.", source_name=source.name) from exc
    log_event(logging.INFO, "KEF_ARTIFACT_LOADED", "Artifact validated.",
              source_name=artifact.source_name, sha256=artifact.sha256, family=artifact.family)
    return artifact
