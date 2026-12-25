"""Small, dependency-light ComfyUI node surface for unified DSCI guidance."""

from __future__ import annotations

import hashlib
import importlib
import json
import re
from pathlib import Path


def _core():
    return (
        importlib.import_module(".dsci_guidance", __package__)
        if __package__
        else importlib.import_module("dsci_guidance")
    )


def _module(name):
    return (
        importlib.import_module(f".dsci_guidance.{name}", __package__)
        if __package__
        else importlib.import_module(f"dsci_guidance.{name}")
    )


def _folder_paths():
    try:
        return importlib.import_module("folder_paths")
    except ModuleNotFoundError as exc:
        if exc.name != "folder_paths":
            raise
        raise RuntimeError("This node operation requires ComfyUI.") from exc


def _files():
    try:
        names = _folder_paths().get_filename_list("embeddings")
    except RuntimeError:
        names = []
    return sorted(
        name
        for name in names
        if Path(name).suffix.lower() in {".safetensors", ".pt"}
        and not Path(name).name.startswith("._")
    ) or ["No embeddings found — see README"]


def _path(name):
    if not isinstance(name, str) or name not in _files() or name.startswith("No embeddings found"):
        raise _core().GuidanceError(
            "DSCI_ARTIFACT_INVALID",
            "Select a DSCI embedding file.",
            fix="Put it in ComfyUI/models/embeddings, then refresh the node definitions or restart ComfyUI.",
        )
    path = _folder_paths().get_full_path("embeddings", name)
    if not path or not Path(path).is_file():
        raise _core().GuidanceError(
            "DSCI_ARTIFACT_INVALID",
            f"Embedding file is missing: {Path(name).name}.",
            fix="Refresh ComfyUI's file list and select it again.",
        )
    return path


def _report(value):
    return json.dumps(value.report() if hasattr(value, "report") else value, indent=2)


def _controls():
    return {
        "text_cfg": (
            "FLOAT",
            {
                "default": 1.0,
                "min": 0.0,
                "max": 30.0,
                "step": 0.1,
                "tooltip": "Text guidance. Start at 1 for distilled models. Other values require a negative encoding.",
            },
        ),
        "mix_mode": (
            ["Independent", "Style blend"],
            {
                "tooltip": "Independent: each strength scales its concept directly. Style blend: strengths become relative shares; use Custom concept gain to fade the whole blend."
            },
        ),
        "gain_mode": (
            ["Auto", "Custom"],
            {
                "tooltip": "Auto ties prediction gain to text_cfg (g = c), applying g = 2 at CFG 1 when a Z Image Base embedding is ported to Z Image Turbo. Custom uses concept_gain; neither mode changes text_cfg."
            },
        ),
        "concept_gain": (
            "FLOAT",
            {
                "default": 1.0,
                "min": 0.0,
                "max": 30.0,
                "step": 0.05,
                "tooltip": "Used only in Custom mode. Scales the complete concept effect; 0 gives text-only guidance.",
            },
        ),
    }


def _plan(
    model,
    stack,
    positive,
    negative,
    text_cfg,
    mix_mode,
    gain_mode,
    concept_gain,
    token_strength,
    declared_model_id=None,
):
    core = _core()
    identity = core.resolve_model_identity(model)
    return core.plan_guidance(
        identity,
        stack,
        text_cfg=text_cfg,
        mix_mode=mix_mode,
        gain_mode=gain_mode,
        concept_gain=concept_gain,
        negative_connected=negative is not None,
        token_strength=token_strength,
        declared_model_id=declared_model_id,
    )


class DSCILoadEmbedding:
    CATEGORY = "DSCI"
    FUNCTION = "execute"
    RETURN_TYPES = ("DSCI_EMBEDDING", "STRING")
    RETURN_NAMES = ("embedding", "metadata_report")
    DESCRIPTION = "Load a DSCI concept embedding from models/embeddings. Connect directly to Guidance for one concept, or use Stack to combine multiple concepts."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "embedding_file": (
                    _files(),
                    {
                        "tooltip": "A DSCI artifact for your model family. Ordinary textual-inversion or LoRA files are not DSCI embeddings."
                    },
                )
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, embedding_file, expected_sha256=""):
        try:
            _path(embedding_file)
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        if expected_sha256.strip() and not re.fullmatch(r"[0-9a-f]{64}", expected_sha256.strip()):
            return "expected_sha256 must be 64 lowercase hexadecimal characters."
        return True

    @classmethod
    def IS_CHANGED(cls, embedding_file, expected_sha256=""):
        limit = _module("artifacts").MAX_ARTIFACT_BYTES
        try:
            digest = hashlib.sha256()
            total = 0
            with open(_path(embedding_file), "rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    total += len(chunk)
                    if total > limit:
                        return float("nan")
                    digest.update(chunk)
            return digest.hexdigest()
        except (OSError, ValueError, RuntimeError):
            return float("nan")

    def execute(self, embedding_file, expected_sha256=""):
        artifact = _core().load_artifact(
            _path(embedding_file), expected_sha256=expected_sha256.strip() or None
        )
        return artifact, _report(artifact.to_dict())


class DSCIEmbeddingStack:
    CATEGORY = "DSCI"
    FUNCTION = "execute"
    RETURN_TYPES = ("DSCI_EMBEDDING_STACK",)
    RETURN_NAMES = ("stack",)
    DESCRIPTION = "Connect one to four embeddings and set their strengths. Chain the stack output into another Stack node for more concepts. All embeddings must match the loaded model family."

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            f"strength_{n}": (
                "FLOAT",
                {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 4.0,
                    "step": 0.05,
                    "tooltip": f"Embedding {n}: 0 disables it. In Independent mode, 1 is full effect and 0.5 is half. In Style blend mode, this is a relative share.",
                },
            )
            for n in range(1, 5)
        }
        optional = {
            "stack": (
                "DSCI_EMBEDDING_STACK,KEF_EMBEDDING_STACK",
                {
                    "forceInput": True,
                    "tooltip": "Optional previous stack; adds its concepts before these four slots.",
                },
            )
        }
        optional.update(
            {
                f"embedding_{n}": ("DSCI_EMBEDDING,KEF_EMBEDDING", {"forceInput": True})
                for n in range(1, 5)
            }
        )
        return {"required": required, "optional": optional}

    def execute(
        self,
        strength_1=1,
        strength_2=1,
        strength_3=1,
        strength_4=1,
        stack=None,
        embedding_1=None,
        embedding_2=None,
        embedding_3=None,
        embedding_4=None,
    ):
        core = _core()
        if stack is not None and not isinstance(stack, core.GuidanceStack):
            raise core.GuidanceError(
                "DSCI_ARTIFACT_INVALID",
                "The incoming stack must come from DSCI Embedding Stack.",
            )
        entries = list(stack.entries) if stack is not None else []
        artifacts = (embedding_1, embedding_2, embedding_3, embedding_4)
        strengths = (strength_1, strength_2, strength_3, strength_4)
        for artifact, strength in zip(artifacts, strengths, strict=True):
            if artifact is None:
                continue
            core.validate_artifact(artifact)
            strength = _module("planning").nonnegative(strength, "Embedding strength")
            entries.append(core.StackEntry(artifact, strength, len(entries) + 1))
        return (core.GuidanceStack(entries),)


class DSCIEmbeddingGuidance:
    CATEGORY = "DSCI"
    FUNCTION = "execute"
    RETURN_TYPES = ("GUIDER", "STRING")
    RETURN_NAMES = ("guider", "diagnostic_report")
    DESCRIPTION = "Automatically detect the MODEL and apply each DSCI concept in a separate prediction. Connect Load directly for one embedding or Stack for multiple. Connect guider to SamplerCustomAdvanced."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "stack": (
                    "DSCI_EMBEDDING,DSCI_EMBEDDING_STACK,KEF_EMBEDDING,KEF_EMBEDDING_STACK",
                    {
                        "forceInput": True,
                        "tooltip": "Connect Load directly for one full-strength embedding, or Stack for weighted/multiple embeddings.",
                    },
                ),
                **_controls(),
            },
            "optional": {
                "token_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Input-side anchor interpolation: anchor + s * (tokens - anchor). Requires an artifact with a saved anchor for values in (0, 1). Zero structurally removes all bank rows.",
                    },
                ),
                "negative": (
                    "CONDITIONING",
                    {
                        "tooltip": "Only needed when text_cfg differs from 1. Leave disconnected for distilled models."
                    },
                ),
            },
        }

    def execute(
        self,
        model,
        positive,
        stack,
        text_cfg=1,
        mix_mode="Independent",
        gain_mode="Auto",
        concept_gain=1,
        negative=None,
        token_strength=1.0,
    ):
        core = _core()
        if isinstance(stack, core.GuidanceArtifact):
            stack = core.GuidanceStack([core.StackEntry(stack, 1.0, 1)])
        elif not isinstance(stack, core.GuidanceStack):
            raise core.GuidanceError(
                "DSCI_ARTIFACT_INVALID", "Connect Load DSCI Embedding or DSCI Embedding Stack."
            )
        plan = _plan(
            model,
            stack,
            positive,
            negative,
            text_cfg,
            mix_mode,
            gain_mode,
            concept_gain,
            token_strength,
        )
        guider = _module("runtime").make_guider(model, positive, negative, plan)
        return guider, _report(plan)


class KEFLoadEmbedding(DSCILoadEmbedding):
    DEPRECATED = True
    CATEGORY = "DSCI/Legacy"
    RETURN_TYPES = ("KEF_EMBEDDING", "STRING")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            **super().INPUT_TYPES(),
            "optional": {
                "expected_sha256": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Optional 64-hex SHA-256 checksum for legacy workflows.",
                    },
                )
            },
        }


class KEFEmbeddingStack(DSCIEmbeddingStack):
    DEPRECATED = True
    CATEGORY = "DSCI/Legacy"
    RETURN_TYPES = ("KEF_EMBEDDING_STACK",)


class KEFEmbeddingGuidance(DSCIEmbeddingGuidance):
    DEPRECATED = True
    CATEGORY = "DSCI/Legacy"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "stack": (
                    "KEF_EMBEDDING,KEF_EMBEDDING_STACK,DSCI_EMBEDDING,DSCI_EMBEDDING_STACK",
                    {"forceInput": True},
                ),
                **_controls(),
            },
            "optional": {
                "qwen21_token_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "declared_model_id": ("STRING", {"default": ""}),
                "authorized_transfer": ("STRING", {"default": ""}),
                "negative": ("CONDITIONING",),
            },
        }

    def execute(
        self,
        model,
        positive,
        stack,
        text_cfg=1,
        mix_mode="Independent",
        gain_mode="Auto",
        concept_gain=1,
        negative=None,
        qwen21_token_strength=1.0,
        declared_model_id="",
        authorized_transfer="",
    ):
        del authorized_transfer
        core = _core()
        if isinstance(stack, core.GuidanceArtifact):
            stack = core.GuidanceStack([core.StackEntry(stack, 1.0, 1)])
        elif not isinstance(stack, core.GuidanceStack):
            raise core.GuidanceError(
                "DSCI_ARTIFACT_INVALID", "Connect Load DSCI Embedding or DSCI Embedding Stack."
            )
        plan = _plan(
            model,
            stack,
            positive,
            negative,
            text_cfg,
            mix_mode,
            gain_mode,
            concept_gain,
            qwen21_token_strength,
            declared_model_id=declared_model_id.strip() or None,
        )
        guider = _module("runtime").make_guider(model, positive, negative, plan)
        return guider, _report(plan)
