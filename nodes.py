"""ComfyUI V1 nodes for Kinamix DSCI concept embeddings.

Core nodes:
  - KinamixLoadEmbedding: Load a .safetensors/.pt embedding
  - KinamixApplyEmbedding: Inject concept tokens into conditioning (DFG interpolation)
  - KinamixDFG: Decomposed Flow Guidance (positive/negative split)
  - KinamixMultiEmbedding: Load and blend multiple embeddings

V-Only (model patch):
  - KinamixVOnlyApply + KinamixVOnlyPatch: K-zero + V-scale on attn2

V2 Strength Strategies:
  - KinamixApplyEmbeddingQwen: Primary node for Qwen embeddings (strength control)
  - KinamixGatedAttn1Apply + KinamixGatedAttn1Patch: K-scaling on attn1 (MMDiT)
"""

import copy
import hashlib
import importlib
import json
import logging
import math
from pathlib import Path


class _LazyFolderPaths:
    """Keep node discovery importable outside an installed ComfyUI runtime."""

    def __getattr__(self, name):
        try:
            module = importlib.import_module("folder_paths")
        except ModuleNotFoundError as exc:
            if exc.name != "folder_paths":
                raise
            raise RuntimeError("This operation requires ComfyUI's folder_paths module.") from exc
        return getattr(module, name)


folder_paths = _LazyFolderPaths()


def _local_module(name):
    return importlib.import_module(f".{name}", __package__) if __package__ else importlib.import_module(name)


def load_embedding(*args, **kwargs):
    return _local_module("embedding").load_embedding(*args, **kwargs)


def apply_embedding(*args, **kwargs):
    return _local_module("embedding").apply_embedding(*args, **kwargs)


_KEF_LOG = logging.getLogger("kef.comfyui")


def _kef_operation(operation):
    """Log validation failures without including tensor or prompt payloads."""
    from functools import wraps

    @wraps(operation)
    def wrapped(*args, **kwargs):
        try:
            return operation(*args, **kwargs)
        except Exception as exc:
            code = getattr(exc, "code", "KEF_NODE_ERROR")
            _KEF_LOG.error(json.dumps({"event": "node_error", "code": str(code),
                                       "node": operation.__qualname__, "message": str(exc)}),
                           exc_info=not isinstance(exc, (ValueError, RuntimeError)))
            raise
    return wrapped


def _kef_files():
    try:
        files = folder_paths.get_filename_list("embeddings")
    except RuntimeError:
        files = []
    return [name for name in files if Path(name).suffix.lower() in (".safetensors", ".pt", ".pth")] or ["none"]


def _kef_path(embedding_file):
    if not embedding_file or embedding_file == "none":
        raise ValueError("KEF_ARTIFACT_INVALID: Place a KEF artifact in ComfyUI/models/embeddings and refresh the file list.")
    path = folder_paths.get_full_path("embeddings", embedding_file)
    if path is None or not Path(path).is_file():
        raise ValueError(f"KEF_ARTIFACT_INVALID: Embedding file is missing: {Path(embedding_file).name}")
    return path


def _kef_report(value):
    if hasattr(value, "report"):
        value = value.report()
    elif hasattr(value, "to_dict"):
        value = value.to_dict()
    return value if isinstance(value, str) else json.dumps(value, indent=2, default=str)


def _check_global_conditioning(conditioning, label):
    if not isinstance(conditioning, (list, tuple)) or not conditioning:
        raise ValueError(f"KEF_CONDITIONING_MISMATCH: {label} must contain global model-native text conditioning.")
    unsupported = {"area", "mask", "start_percent", "end_percent", "timestep_start", "timestep_end",
                   "control", "gligen", "concat_latent_image", "concat_mask", "reference_latents",
                   "reference_image", "hooks"}
    for item in conditioning:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or not isinstance(item[1], dict):
            raise ValueError(f"KEF_CONDITIONING_MISMATCH: {label} is not a ComfyUI CONDITIONING sequence.")
        if len(getattr(item[0], "shape", ())) != 3:
            raise ValueError(f"KEF_CONDITIONING_MISMATCH: {label} requires rank-3 text features.")
        found = sorted(unsupported.intersection(item[1]))
        if found:
            raise ValueError(f"KEF_CONDITIONING_MISMATCH: {label} uses unsupported regional, scheduled, reference, or hook metadata: {', '.join(found)}.")
    if len(conditioning) != 1:
        raise ValueError(f"KEF_CONDITIONING_MISMATCH: {label} must have one global text conditioning entry; composed conditioning is not qualified.")


def _check_guidance_conflicts(model):
    options = getattr(model, "model_options", {}) or {}
    if not isinstance(options, dict):
        raise ValueError("KEF_GUIDANCE_CONFLICT: MODEL has an unsupported model_options contract.")
    conflicts = [key for key in ("sampler_cfg_function", "sampler_pre_cfg_function", "sampler_post_cfg_function") if options.get(key)]
    if conflicts:
        raise ValueError("KEF_GUIDANCE_CONFLICT: Remove competing sampler guidance hooks: " + ", ".join(conflicts))


def _guidance_controls():
    return {
        "text_cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.1,
                              "tooltip": "Positive text versus negative guidance. Distilled profiles require 1."}),
        "mix_mode": (["Independent", "Style blend"], {"tooltip": "Independent: strengths multiply each concept effect. Style blend: strengths are relative shares; gain controls total effect."}),
        "gain_mode": (["Auto", "Custom"], {"tooltip": "Auto resolves the model/profile policy. Custom uses concept_gain."}),
        "concept_gain": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 30.0, "step": 0.05,
                                  "tooltip": "Advanced: total prediction-space concept gain; used only in Custom mode."}),
    }


class KEFLoadEmbedding:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KEF_EMBEDDING", "STRING")
    RETURN_NAMES = ("embedding", "metadata_report")
    DESCRIPTION = "Load and validate a KEF artifact. Legacy files need explicit migration metadata when their native contract is unknown."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"embedding_file": (_kef_files(),)}}

    @classmethod
    def IS_CHANGED(cls, embedding_file):
        digest = hashlib.sha256()
        with open(_kef_path(embedding_file), "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @_kef_operation
    def execute(self, embedding_file):
        artifact = _local_module("kef_guidance").load_artifact(_kef_path(embedding_file))
        report = {"file": Path(artifact.source_name).name, "sha256": artifact.sha256,
                  "shape": list(artifact.tokens.shape), "dtype": str(artifact.tokens.dtype),
                  "metadata": artifact.metadata}
        return artifact, _kef_report(report)


class KEFEmbeddingStack:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KEF_EMBEDDING_STACK",)
    RETURN_NAMES = ("stack",)
    DESCRIPTION = "Chain stacks to add more slots. Every connected artifact is validated, including strength-zero slots."

    @classmethod
    def INPUT_TYPES(cls):
        required = {}
        optional = {"stack": ("KEF_EMBEDDING_STACK",)}
        for slot in range(1, 5):
            required[f"strength_{slot}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                "tooltip": "Independent mode: effect multiplier. Style blend mode: relative share. Zero disables this slot's prediction."})
            optional[f"embedding_{slot}"] = ("KEF_EMBEDDING",)
        return {"required": required, "optional": optional}

    @_kef_operation
    def execute(self, strength_1=1.0, strength_2=1.0, strength_3=1.0, strength_4=1.0,
                stack=None, embedding_1=None, embedding_2=None, embedding_3=None, embedding_4=None):
        core = _local_module("kef_guidance")
        if stack is not None and not isinstance(stack, core.GuidanceStack):
            raise ValueError("KEF_ARTIFACT_INVALID: Incoming stack must come from KEF Embedding Stack.")
        entries = list(stack.entries) if stack is not None else []
        offset = max((entry.slot or index for index, entry in enumerate(entries, start=1)), default=0)
        for slot, (artifact, strength) in enumerate(zip(
            (embedding_1, embedding_2, embedding_3, embedding_4),
            (strength_1, strength_2, strength_3, strength_4)), start=1):
            if artifact is None:
                continue
            if not math.isfinite(float(strength)) or strength < 0:
                raise ValueError(f"KEF_ARTIFACT_INVALID: Slot {slot} strength must be finite and nonnegative.")
            if not isinstance(artifact, core.GuidanceArtifact):
                raise ValueError(f"KEF_ARTIFACT_INVALID: Slot {slot} must come from Load KEF Embedding.")
            entries.append(core.StackEntry(artifact, strength=float(strength), slot=offset + slot))
        return (core.GuidanceStack(entries),)


class KEFEmbeddingGuidance:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("GUIDER", "STRING")
    RETURN_NAMES = ("guider", "diagnostic_report")
    DESCRIPTION = "Build prediction-space guidance for SamplerCustomAdvanced. Native model routes must be explicitly qualified; pending routes raise an actionable error."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), "positive": ("CONDITIONING",),
                             "stack": ("KEF_EMBEDDING_STACK",), **_guidance_controls()},
                "optional": {"negative": ("CONDITIONING",)}}

    @_kef_operation
    def execute(self, model, positive, stack, text_cfg=1.0, mix_mode="Independent",
                gain_mode="Auto", concept_gain=1.0, negative=None):
        core = _local_module("kef_guidance")
        _check_global_conditioning(positive, "Positive")
        if negative is not None:
            _check_global_conditioning(negative, "Negative")
        _check_guidance_conflicts(model)
        identity = core.resolve_model_identity(model)
        plan = core.plan_guidance(identity, stack, text_cfg=text_cfg, mix_mode=mix_mode,
                                  gain_mode=gain_mode, concept_gain=concept_gain,
                                  negative_connected=negative is not None, require_runtime=True)
        factory = getattr(core, "create_guider", None)
        if not callable(factory):
            raise RuntimeError("KEF_RUNTIME_UNAVAILABLE: This release provides validated guidance planning but no qualified native ComfyUI GUIDER. Use KEF Model & Embedding Info to inspect compatibility; install a release with a qualified adapter before sampling.")
        guider = factory(model=model, positive=positive, negative=negative, plan=plan)
        return guider, _kef_report(plan)


class KEFModelEmbeddingInfo:
    CATEGORY = "KEF/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("diagnostic_report",)
    OUTPUT_NODE = True
    DESCRIPTION = "Inspect identity, compatibility, strengths, gain, and predicted branch count without sampling. A successful plan does not qualify native sampling."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",), **_guidance_controls()},
                "optional": {"stack": ("KEF_EMBEDDING_STACK",), "positive": ("CONDITIONING",),
                             "negative": ("CONDITIONING",)}}

    @_kef_operation
    def execute(self, model, text_cfg=1.0, mix_mode="Independent", gain_mode="Auto",
                concept_gain=1.0, stack=None, positive=None, negative=None):
        core = _local_module("kef_guidance")
        if positive is not None:
            _check_global_conditioning(positive, "Positive")
        if negative is not None:
            _check_global_conditioning(negative, "Negative")
        _check_guidance_conflicts(model)
        identity = core.resolve_model_identity(model)
        plan = core.plan_guidance(identity, stack if stack is not None else core.GuidanceStack([]),
                                  text_cfg=text_cfg, mix_mode=mix_mode, gain_mode=gain_mode,
                                  concept_gain=concept_gain, negative_connected=negative is not None,
                                  require_runtime=False)
        report = _kef_report(plan) + "\n\nInspection only. Native sampler readiness is separate from a valid guidance plan."
        if positive is None:
            report += "\nPositive conditioning was not connected; its contract was not inspected."
        else:
            report += "\nOnly the global conditioning structure was inspected; native endpoint equivalence is not verified here."
        return {"ui": {"text": [report]}, "result": (report,)}


class KinamixLoadEmbedding:
    """Load a trained Kinamix DSCI concept embedding."""

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("KINAMIX_EMBEDDING",)
    RETURN_NAMES = ("embedding",)

    @classmethod
    def INPUT_TYPES(s):
        file_list = folder_paths.get_filename_list("embeddings")
        return {
            "required": {
                "embedding_file": (file_list if file_list else ["none"],),
            },
            "optional": {
                "embedding_file_override": ("STRING", {
                    "default": "",
                    "forceInput": True,
                }),
            },
        }

    def execute(self, embedding_file, embedding_file_override=""):
        file = embedding_file_override if embedding_file_override else embedding_file
        if file == "none":
            raise ValueError("No embedding files found in models/embeddings/")
        full_path = folder_paths.get_full_path("embeddings", file)
        result = load_embedding(full_path)
        return (result,)


class KinamixApplyEmbedding:
    """Apply a loaded Kinamix DSCI concept embedding to conditioning.

    Strength uses DFG-style interpolation in conditioning space:
        output = text + strength * (text_plus_concept - text)

    This gives smooth control — strength is NOT binary like magnitude scaling.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.03,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.005,
                    "round": 0.001,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        result = apply_embedding(conditioning, embedding, strength)
        return (result,)


class KinamixDFG:
    """Decomposed Flow Guidance — apply concept with independent concept_scale.

    Computes the concept direction in conditioning space and applies it
    at a controllable scale, independent of KSampler's cfg:

        output = text_cond + concept_scale * (text_plus_concept - text_cond)

    strength controls ONLY concept influence. KSampler cfg controls
    text guidance as normal. Two independent knobs.

    strength=0.0  → no concept (same as text-only)
    strength=0.01 → subtle concept influence (cinematic)
    strength=0.05 → moderate concept
    strength=1.0  → full concept injection
    strength>1.0  → amplified concept (extrapolation)

    Outputs: positive conditioning (wire to KSampler positive) and
    negative (wire to KSampler negative for text coherence).
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING", "CONDITIONING")
    RETURN_NAMES = ("positive", "negative")

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.03,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.005,
                    "round": 0.001,
                }),
            },
            "optional": {
                "negative_conditioning": ("CONDITIONING",),
            },
        }

    def execute(self, conditioning, embedding, strength, negative_conditioning=None):
        import torch

        num_concept = embedding["tokens"].shape[0]
        emb_dim = embedding["tokens"].shape[-1]
        encoder = embedding.get("encoder", "unknown")

        # Validate dim match
        if conditioning:
            cond_dim = conditioning[0][0].shape[-1]
            if emb_dim != cond_dim:
                raise ValueError(
                    f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                    f"conditioning dim {cond_dim} — this embedding was "
                    f"trained for a different encoder"
                )

        print(f"[Kinamix DFG] strength={strength:.3f}, tokens={num_concept}, "
              f"dim={emb_dim}, encoder={encoder}")

        positive = copy.deepcopy(conditioning)

        for i, (cond_tensor, metadata) in enumerate(positive):
            # Build text+concept (full strength tokens appended)
            tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
            tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
            text_plus_concept = torch.cat([cond_tensor, tokens], dim=1)

            # Build text-only (zero-padded to same seq length)
            padding = torch.zeros_like(tokens)
            text_only = torch.cat([cond_tensor, padding], dim=1)

            # DFG: apply strength to the concept direction only
            positive_cond = text_only + strength * (text_plus_concept - text_only)

            concept_dir_norm = (text_plus_concept - text_only).norm().item()
            print(f"[Kinamix DFG]   cond[{i}]: {list(cond_tensor.shape)} → {list(positive_cond.shape)}, "
                  f"concept_direction_norm={concept_dir_norm:.4f}, "
                  f"applied_norm={concept_dir_norm * strength:.4f}")

            # Extend attention masks if present
            for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
                if mask_key in metadata:
                    mask = metadata[mask_key]
                    ones = torch.ones(mask.shape[0], num_concept,
                                     dtype=mask.dtype, device=mask.device)
                    metadata[mask_key] = torch.cat([mask, ones], dim=1)

            positive[i] = (positive_cond, metadata)

        # Negative: custom negative prompt or text-only baseline
        if negative_conditioning is not None:
            negative = copy.deepcopy(negative_conditioning)
        else:
            negative = copy.deepcopy(conditioning)

        return (positive, negative)


class KinamixMultiEmbedding:
    """Load and blend multiple embeddings into conditioning.

    Applies up to 4 embeddings sequentially with individual strengths.
    Each embedding's tokens are appended to the conditioning sequence.
    Unused slots (empty string) are skipped.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        file_list = folder_paths.get_filename_list("embeddings")
        options = file_list if file_list else ["none"]
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding_1": (options,),
                "strength_1": ("FLOAT", {
                    "default": 0.03, "min": 0.0, "max": 5.0,
                    "step": 0.005, "round": 0.001,
                }),
            },
            "optional": {
                "embedding_2": (options,),
                "strength_2": ("FLOAT", {
                    "default": 0.03, "min": 0.0, "max": 5.0,
                    "step": 0.005, "round": 0.001,
                }),
                "embedding_3": (options,),
                "strength_3": ("FLOAT", {
                    "default": 0.03, "min": 0.0, "max": 5.0,
                    "step": 0.005, "round": 0.001,
                }),
                "embedding_4": (options,),
                "strength_4": ("FLOAT", {
                    "default": 0.03, "min": 0.0, "max": 5.0,
                    "step": 0.005, "round": 0.001,
                }),
            }
        }

    def execute(self, conditioning, embedding_1, strength_1,
                embedding_2=None, strength_2=1.0,
                embedding_3=None, strength_3=1.0,
                embedding_4=None, strength_4=1.0):
        result = conditioning
        for emb_file, strength in [
            (embedding_1, strength_1),
            (embedding_2, strength_2),
            (embedding_3, strength_3),
            (embedding_4, strength_4),
        ]:
            if emb_file is None or emb_file == "none" or emb_file == "":
                continue
            full_path = folder_paths.get_full_path("embeddings", emb_file)
            embedding = load_embedding(full_path)
            result = apply_embedding(result, embedding, strength)
        return (result,)


class KinamixVOnlyApply:
    """V-Only Apply — prepare concept embedding for model patch.

    Appends concept tokens at full strength and stores V-Only parameters
    in conditioning metadata. Must be paired with Kinamix V-Only Patch
    on the model pathway for the strength to take effect.

    Without the model patch, concept tokens are at full strength.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import prepare_v_only
        result = prepare_v_only(conditioning, embedding, strength)
        return (result,)


class KinamixVOnlyPatch:
    """V-Only Model Patch — perfectly linear concept strength via attention.

    Patches the model's cross-attention layers so concept tokens' K vectors
    are zeroed (text-only routing) and V vectors are scaled by strength.
    Since V blending is post-softmax, strength maps 1:1 to output.

    Requires conditioning prepared by Kinamix V-Only Apply.
    Same topology as IP-Adapter — patches MODEL, compatible with any KSampler.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_v_only_attn_patch

        # Read V-Only params from conditioning metadata
        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_v_only_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix V-Only Patch] Warning: no concept tokens found in conditioning. "
                  "Make sure to use Kinamix V-Only Apply first.")
            return (model,)

        print(f"[Kinamix V-Only Patch] Patching attention: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_v_only_attn_patch(num_concept, strength)
        patched.set_model_attn2_patch(patch_fn)

        return (patched,)


class KinamixApplyEmbeddingQwen:
    """Apply Kinamix embedding to Qwen conditioning with strength control.

    Primary node for Qwen-Image (Flux 2 Klein) embeddings. Uses noise
    corruption for smooth concept strength control on MMDiT architectures.

    strength (0-1): How much concept direction is preserved.
      Noise corruption degrades the angular signature softmax locks onto.
      0.0 → no concept (baseline)
      0.5 → moderate (sweet spot)
      1.0 → full concept

    Model-agnostic: works on any MMDiT/joint-attention architecture.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.75, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "curve": ("FLOAT", {
                    "default": 1.25, "min": 1.0, "max": 5.0,
                    "step": 0.25, "round": 0.01,
                }),
                "prompt_adapt": ("BOOLEAN", {"default": True}),
                "concept_tint": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 5.0,
                    "step": 0.1, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, seed, curve=1.25, prompt_adapt=True, concept_tint=0.0):
        from .scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength, seed, curve, prompt_adapt=prompt_adapt, concept_tint=concept_tint)
        return (result,)


class KinamixGatedAttn1Apply:
    """Gated attn1 Apply — prepare concept embedding for MMDiT attention gating.

    Must be paired with Kinamix Gated attn1 Patch on the model pathway.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.5, "min": 0.0, "max": 1.0,
                    "step": 0.05, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import prepare_gated_attn1
        result = prepare_gated_attn1(conditioning, embedding, strength)
        return (result,)


class KinamixGatedAttn1Patch:
    """Gated attn1 Model Patch — MMDiT-compatible concept attention gating.

    Patches attn1 (joint attention) to scale concept K vectors by strength.
    Handles both 3D and 4D tensors for MMDiT compatibility.
    Requires conditioning prepared by Kinamix Gated attn1 Apply.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_gated_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_gated_attn1_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Gated attn1] Warning: no concept tokens found. "
                  "Use Kinamix Gated attn1 Apply first.")
            return (model,)

        print(f"[Kinamix Gated attn1] Patching attn1: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_gated_attn1_patch(num_concept, strength)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)




class KinamixCorridorKVApply:
    """Corridor KV Apply — per-token gating based on cosine distance.

    More distinctive concept tokens (further from text-mean direction)
    get higher gates at lower strengths. Must be paired with
    Kinamix Corridor KV Patch on the model pathway.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.5,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            },
            "optional": {
                "temperature": ("FLOAT", {
                    "default": 0.15,
                    "min": 0.01,
                    "max": 1.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, temperature=0.15):
        from .scaling import prepare_corridor_kv
        return (prepare_corridor_kv(conditioning, embedding, strength, temperature),)


class KinamixCorridorKVPatch:
    """Corridor KV Model Patch — per-token gating in attn1.

    Reads per-token gates from conditioning metadata and patches attn1
    to scale each concept token's K and V by its individual gate value.
    Requires conditioning prepared by Kinamix Corridor KV Apply.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_corridor_kv_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        gates = metadata.get("kinamix_corridor_gates", None)

        if num_concept == 0 or gates is None:
            print("[Kinamix Corridor KV] Warning: no concept tokens or gates found. "
                  "Use Kinamix Corridor KV Apply first.")
            return (model,)

        print(f"[Kinamix Corridor KV] Patching attn1: {num_concept} concept tokens, "
              f"gates={gates.squeeze().tolist()}")

        patched = model.clone()
        patch_fn = make_corridor_kv_attn1_patch(num_concept, gates)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)


class KinamixDoubleBlockApply:
    """Double Block Apply — prepare concept for hidden state injection.

    Stores concept tokens and strength in conditioning metadata.
    Must be paired with Kinamix Double Block Patch on the model.

    Unlike attention patches (which fight softmax or never fire on MMDiT),
    double_block patches fire AFTER each transformer block and modify
    hidden states directly. Concept direction is added as a scaled
    residual to the image stream.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0,
                    "step": 0.01, "round": 0.001,
                }),
            },
            "optional": {
                "block_start": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1.0,
                    "step": 0.1, "round": 0.01,
                }),
                "block_end": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 1.0,
                    "step": 0.1, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, block_start=0.0, block_end=1.0):
        from .scaling import prepare_double_block_steering
        result = prepare_double_block_steering(conditioning, embedding, strength)
        # Store block range in metadata
        for i, (cond_tensor, metadata) in enumerate(result):
            metadata["kinamix_db_block_start"] = block_start
            metadata["kinamix_db_block_end"] = block_end
            result[i] = (cond_tensor, metadata)
        return (result,)


class KinamixDoubleBlockPatch:
    """Double Block Model Patch — concept injection into hidden states.

    Patches set_model_patch("double_block") which fires AFTER each
    MMDiT transformer block on Flux/Qwen-Image architectures.

    Adds concept mean direction as a scaled residual to the image
    hidden state stream. Bypasses softmax — concept enters generation
    pathway directly regardless of attention competition.

    block_start/block_end control which fraction of transformer blocks
    receive injection (0.0=first, 1.0=last). Default: all blocks.

    Requires conditioning prepared by Kinamix Double Block Apply.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_double_block_patch

        _, metadata = conditioning[0]
        concept_tokens = metadata.get("kinamix_db_concept_tokens")
        strength = metadata.get("kinamix_db_strength", 0.0)
        block_start = metadata.get("kinamix_db_block_start", 0.0)
        block_end = metadata.get("kinamix_db_block_end", 1.0)

        if concept_tokens is None:
            print("[Kinamix Double Block] Warning: no concept tokens found. "
                  "Use Kinamix Double Block Apply first.")
            return (model,)

        print(f"[Kinamix Double Block] Patching double_block: "
              f"strength={strength:.3f}, blocks={block_start:.1f}-{block_end:.1f}")

        patched = model.clone()

        # Discover number of double blocks from the model's diffusion_model
        diff_model = patched.model.diffusion_model
        if hasattr(diff_model, 'double_blocks'):
            num_blocks = len(diff_model.double_blocks)
        elif hasattr(diff_model, 'joint_blocks'):
            num_blocks = len(diff_model.joint_blocks)
        else:
            num_blocks = 19  # fallback: common MMDiT block count

        print(f"[Kinamix Double Block] Registering patch_replace on {num_blocks} blocks")

        # Register as block replacement for each double block
        # set_model_patch_replace stores in patches_replace["dit"][("double_block", i)]
        for i in range(num_blocks):
            patch_fn = make_double_block_patch(concept_tokens, strength, block_start, block_end, i, num_blocks)
            patched.set_model_patch_replace(patch_fn, "dit", "double_block", i)

        return (patched,)


class KinamixPostInputApply:
    """Post Input Apply — prepare concept for pre-attention injection.

    Stores concept tokens and strength in conditioning metadata.
    Must be paired with Kinamix Post Input Patch on the model.

    Fires ONCE after input projection, before any transformer blocks.
    No compounding across blocks — single injection point.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0,
                    "step": 0.01, "round": 0.001,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        import copy
        result = copy.deepcopy(conditioning)
        for i, (cond_tensor, metadata) in enumerate(result):
            metadata["kinamix_pi_concept_tokens"] = embedding["tokens"]
            metadata["kinamix_pi_strength"] = strength
            result[i] = (cond_tensor, metadata)
        return (result,)


class KinamixPostInputPatch:
    """Post Input Model Patch — concept injection before transformer blocks.

    Patches set_model_post_input_patch which fires ONCE after initial
    input projection on Flux/Qwen-Image MMDiT architectures.

    Adds concept mean direction as a scaled residual to all image tokens
    in the projected embedding space, before any attention computation.
    Single injection — no compounding across blocks.

    Requires conditioning prepared by Kinamix Post Input Apply.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_post_input_patch

        _, metadata = conditioning[0]
        concept_tokens = metadata.get("kinamix_pi_concept_tokens")
        strength = metadata.get("kinamix_pi_strength", 0.0)

        if concept_tokens is None:
            print("[Kinamix Post Input] Warning: no concept tokens found. "
                  "Use Kinamix Post Input Apply first.")
            return (model,)

        print(f"[Kinamix Post Input] Patching post_input: strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_post_input_patch(concept_tokens, strength)
        patched.set_model_post_input_patch(patch_fn)

        return (patched,)


class KinamixActivationSteeringApply:
    """Activation Steering Apply — prepare concept for residual injection.

    Stores concept tokens and strength in conditioning metadata.
    Must be paired with Kinamix Activation Steering Patch on the model.

    Unlike attention-based methods that fight softmax, activation steering
    adds concept direction as a residual to attention OUTPUT at every
    transformer block. Works on all tokens (image + text), independent
    of prompt length.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "conditioning": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "strength": ("FLOAT", {
                    "default": 0.1, "min": 0.0, "max": 1.0,
                    "step": 0.01, "round": 0.001,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        import copy
        result = copy.deepcopy(conditioning)
        for i, (cond_tensor, metadata) in enumerate(result):
            metadata["kinamix_steering_tokens"] = embedding["tokens"]
            metadata["kinamix_steering_strength"] = strength
            result[i] = (cond_tensor, metadata)
        return (result,)


class KinamixActivationSteeringPatch:
    """Activation Steering Model Patch — concept residual at every block.

    Patches attn1 OUTPUT (post-attention) to add concept direction as a
    residual to all tokens. Bypasses softmax — concept enters generation
    pathway directly regardless of prompt length.

    Requires conditioning prepared by Kinamix Activation Steering Apply.
    """

    CATEGORY = "Kinamix/Embeddings"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "model": ("MODEL",),
                "conditioning": ("CONDITIONING",),
            }
        }

    def execute(self, model, conditioning):
        from .scaling import make_activation_steering_patch

        _, metadata = conditioning[0]
        concept_tokens = metadata.get("kinamix_steering_tokens")
        strength = metadata.get("kinamix_steering_strength", 0.0)

        if concept_tokens is None:
            print("[Kinamix Activation Steering] Warning: no concept tokens found. "
                  "Use Kinamix Activation Steering Apply first.")
            return (model,)

        print(f"[Kinamix Activation Steering] Patching attn1 output: "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_activation_steering_patch(concept_tokens, strength)
        patched.set_model_attn1_output_patch(patch_fn)

        return (patched,)
