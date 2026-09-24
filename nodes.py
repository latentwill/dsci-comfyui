"""Small, dependency-light ComfyUI node surface for unified KEF guidance."""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path


def _core():
    return (
        importlib.import_module(".kef_guidance", __package__)
        if __package__
        else importlib.import_module("kef_guidance")
    )


def _module(name):
    return (
        importlib.import_module(f".kef_guidance.{name}", __package__)
        if __package__
        else importlib.import_module(f"kef_guidance.{name}")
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
            "KEF_ARTIFACT_INVALID",
            "Select a KEF embedding file.",
            fix="Put it in ComfyUI/models/embeddings, then refresh the node definitions or restart ComfyUI.",
        )
    path = _folder_paths().get_full_path("embeddings", name)
    if not path or not Path(path).is_file():
        raise _core().GuidanceError(
            "KEF_ARTIFACT_INVALID",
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
                "tooltip": "Text guidance. Start at 1 for any supported model. Other values require a negative encoding; use only with CFG-capable checkpoints.",
            },
        ),
        "mix_mode": (
            ["Independent", "Style blend"],
            {
                "tooltip": "Independent: each strength scales its concept. Style blend: strengths become relative shares; use Custom concept gain to fade the whole blend."
            },
        ),
        "gain_mode": (
            ["Auto", "Custom"],
            {"tooltip": "Auto sets concept gain equal to text CFG. Custom uses concept_gain."},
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


def _plan(model, stack, positive, negative, text_cfg, mix_mode, gain_mode, concept_gain):
    core = _core()
    identity = core.resolve_model_identity(model)
    conditioning = _module("conditioning")
    if positive is not None:
        conditioning.validate_conditioning(positive, identity.family)
    if negative is not None:
        conditioning.validate_conditioning(negative, identity.family, "Negative")
    conditioning.validate_options(getattr(model, "model_options", {}))
    return core.plan_guidance(
        identity,
        stack,
        text_cfg=text_cfg,
        mix_mode=mix_mode,
        gain_mode=gain_mode,
        concept_gain=concept_gain,
        negative_connected=negative is not None,
    )


class KEFLoadEmbedding:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KEF_EMBEDDING", "STRING")
    RETURN_NAMES = ("embedding", "metadata_report")
    DESCRIPTION = "Load a KEF concept embedding from models/embeddings. Use one Load node per concept, then connect them to KEF Embedding Stack."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "embedding_file": (
                    _files(),
                    {
                        "tooltip": "A KEF artifact for your model family. Ordinary textual-inversion or LoRA files are not KEF embeddings."
                    },
                )
            }
        }

    @classmethod
    def VALIDATE_INPUTS(cls, embedding_file):
        try:
            _path(embedding_file)
        except (ValueError, RuntimeError) as exc:
            return str(exc)
        return True

    @classmethod
    def IS_CHANGED(cls, embedding_file):
        # Bound memory and I/O just as the reader does; hash bytes, not mtime.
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

    def execute(self, embedding_file):
        artifact = _core().load_artifact(_path(embedding_file))
        return artifact, _report(artifact.to_dict())


class KEFEmbeddingStack:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KEF_EMBEDDING_STACK",)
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
                "KEF_EMBEDDING_STACK",
                {
                    "forceInput": True,
                    "tooltip": "Optional previous stack; adds its concepts before these four slots.",
                },
            )
        }
        optional.update(
            {f"embedding_{n}": ("KEF_EMBEDDING", {"forceInput": True}) for n in range(1, 5)}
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
                "KEF_ARTIFACT_INVALID",
                "The incoming stack must come from KEF Embedding Stack.",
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


class KEFEmbeddingGuidance:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("GUIDER", "STRING")
    RETURN_NAMES = ("guider", "diagnostic_report")
    DESCRIPTION = "Automatically detect the MODEL and apply each KEF concept in a separate prediction. Connect guider to SamplerCustomAdvanced. Keep defaults to start; use original text conditioning without an earlier KEF Apply node."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "stack": ("KEF_EMBEDDING_STACK", {"forceInput": True}),
                **_controls(),
            },
            "optional": {
                "negative": (
                    "CONDITIONING",
                    {
                        "tooltip": "Only needed when text_cfg differs from 1. Leave disconnected for distilled models."
                    },
                )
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
    ):
        plan = _plan(
            model,
            stack,
            positive,
            negative,
            text_cfg,
            mix_mode,
            gain_mode,
            concept_gain,
        )
        guider = _module("runtime").make_guider(model, positive, negative, plan)
        return guider, _report(plan)


class KEFModelEmbeddingInfo:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    OUTPUT_NODE = True
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("diagnostic_report",)
    DESCRIPTION = "Check model detection, embedding compatibility and effective strengths without sampling. Connect positive conditioning to also validate the encoder output."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"model": ("MODEL",), **_controls()},
            "optional": {
                "stack": ("KEF_EMBEDDING_STACK", {"forceInput": True}),
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
            },
        }

    def execute(
        self,
        model,
        text_cfg=1,
        mix_mode="Independent",
        gain_mode="Auto",
        concept_gain=1,
        stack=None,
        positive=None,
        negative=None,
    ):
        if stack is None:
            stack = _core().GuidanceStack()
        plan = _plan(
            model,
            stack,
            positive,
            negative,
            text_cfg,
            mix_mode,
            gain_mode,
            concept_gain,
        )
        details = plan.report()
        details["conditioning_checked"] = positive is not None
        report = _report(details)
        return {"ui": {"text": [report]}, "result": (report,)}
