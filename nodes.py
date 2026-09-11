"""Clean ComfyUI node surface for KEF embedding guidance."""
from __future__ import annotations
import hashlib, importlib, json, math
from pathlib import Path

def _core(): return importlib.import_module(".kef_guidance", __package__) if __package__ else importlib.import_module("kef_guidance")
def _folder_paths():
    try: return importlib.import_module("folder_paths")
    except ModuleNotFoundError as exc: raise RuntimeError("This node operation requires ComfyUI.") from exc
def _files():
    try: names = _folder_paths().get_filename_list("embeddings")
    except RuntimeError: names = []
    return [n for n in names if Path(n).suffix.lower() in {".safetensors", ".pt"}] or ["none"]
def _path(name):
    if not name or name == "none": raise ValueError("KEF_ARTIFACT_INVALID: Put a KEF artifact in ComfyUI/models/embeddings.")
    path = _folder_paths().get_full_path("embeddings", name)
    if not path or not Path(path).is_file(): raise ValueError(f"KEF_ARTIFACT_INVALID: Missing artifact: {Path(name).name}")
    return path
def _report(value): return value if isinstance(value, str) else json.dumps(value.report() if hasattr(value, "report") else value, indent=2, default=str)
def _global(conditioning, name):
    if not isinstance(conditioning, (list, tuple)) or len(conditioning) != 1: raise ValueError(f"KEF_CONDITIONING_MISMATCH: {name} must be one global text-conditioning entry.")
    tensor, metadata = conditioning[0]
    if len(getattr(tensor, "shape", ())) != 3 or not isinstance(metadata, dict): raise ValueError(f"KEF_CONDITIONING_MISMATCH: {name} is not model-native rank-3 text conditioning.")
    if {"area", "mask", "start_percent", "end_percent", "control", "gligen", "hooks"}.intersection(metadata): raise ValueError(f"KEF_CONDITIONING_MISMATCH: {name} uses an unqualified pathway.")
def _controls(): return {"text_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1}), "mix_mode": (["Independent", "Style blend"],), "gain_mode": (["Auto", "Custom"],), "concept_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.05})}

class KEFLoadEmbedding:
    CATEGORY, FUNCTION, RETURN_TYPES, RETURN_NAMES = "KEF/Embeddings", "execute", ("KEF_EMBEDDING", "STRING"), ("embedding", "metadata_report")
    @classmethod
    def INPUT_TYPES(cls): return {"required": {"embedding_file": (_files(),)}}
    @classmethod
    def IS_CHANGED(cls, embedding_file): return hashlib.sha256(Path(_path(embedding_file)).read_bytes()).hexdigest()
    def execute(self, embedding_file):
        artifact = _core().load_artifact(_path(embedding_file)); return artifact, _report(artifact.to_dict())

class KEFEmbeddingStack:
    CATEGORY, FUNCTION, RETURN_TYPES, RETURN_NAMES = "KEF/Embeddings", "execute", ("KEF_EMBEDDING_STACK",), ("stack",)
    @classmethod
    def INPUT_TYPES(cls):
        required = {f"strength_{n}": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}) for n in range(1, 5)}
        optional = {"stack": ("KEF_EMBEDDING_STACK",)} | {f"embedding_{n}": ("KEF_EMBEDDING",) for n in range(1, 5)}
        return {"required": required, "optional": optional}
    def execute(self, strength_1=1, strength_2=1, strength_3=1, strength_4=1, stack=None, embedding_1=None, embedding_2=None, embedding_3=None, embedding_4=None):
        core = _core(); entries = list(stack.entries) if stack else []
        for artifact, strength in zip((embedding_1, embedding_2, embedding_3, embedding_4), (strength_1, strength_2, strength_3, strength_4)):
            if artifact is None: continue
            if not isinstance(artifact, core.GuidanceArtifact) or not math.isfinite(float(strength)) or strength < 0: raise ValueError("KEF_ARTIFACT_INVALID: Each slot needs a valid artifact and finite nonnegative strength.")
            entries.append(core.StackEntry(artifact, float(strength), len(entries) + 1))
        return (core.GuidanceStack(entries),)

class KEFEmbeddingGuidance:
    CATEGORY, FUNCTION, RETURN_TYPES, RETURN_NAMES = "KEF/Embeddings", "execute", ("GUIDER", "STRING"), ("guider", "diagnostic_report")
    @classmethod
    def INPUT_TYPES(cls): return {"required": {"model": ("MODEL",), "positive": ("CONDITIONING",), "stack": ("KEF_EMBEDDING_STACK",), **_controls()}, "optional": {"negative": ("CONDITIONING",)}}
    def execute(self, model, positive, stack, text_cfg=1, mix_mode="Independent", gain_mode="Auto", concept_gain=1, negative=None):
        _global(positive, "Positive")
        if negative is not None: _global(negative, "Negative")
        core = _core(); core.plan_guidance(core.resolve_model_identity(model), stack, text_cfg=text_cfg, mix_mode=mix_mode, gain_mode=gain_mode, concept_gain=concept_gain, negative_connected=negative is not None, require_runtime=True)
        raise RuntimeError("KEF_RUNTIME_UNAVAILABLE: No native endpoint is qualified in this release.")

class KEFModelEmbeddingInfo:
    CATEGORY, FUNCTION, OUTPUT_NODE, RETURN_TYPES, RETURN_NAMES = "KEF/Embeddings", "execute", True, ("STRING",), ("diagnostic_report",)
    @classmethod
    def INPUT_TYPES(cls): return {"required": {"model": ("MODEL",), **_controls()}, "optional": {"stack": ("KEF_EMBEDDING_STACK",), "positive": ("CONDITIONING",), "negative": ("CONDITIONING",)}}
    def execute(self, model, text_cfg=1, mix_mode="Independent", gain_mode="Auto", concept_gain=1, stack=None, positive=None, negative=None):
        if positive is not None: _global(positive, "Positive")
        if negative is not None: _global(negative, "Negative")
        core = _core(); plan = core.plan_guidance(core.resolve_model_identity(model), stack or core.GuidanceStack(()), text_cfg=text_cfg, mix_mode=mix_mode, gain_mode=gain_mode, concept_gain=concept_gain, negative_connected=negative is not None)
        report = _report(plan); return {"ui": {"text": [report]}, "result": (report,)}
