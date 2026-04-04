"""ComfyUI V1 nodes for Kinamix DSCI concept embeddings.

Nodes:
  - KinamixLoadEmbedding: Load a single .safetensors/.pt embedding
  - KinamixApplyEmbedding: Inject concept tokens into conditioning
  - KinamixCFGDecomp: Split into positive (text+concept) and negative (text-only)
  - KinamixMultiEmbedding: Load and blend multiple embeddings with per-embedding strength

CFG Decomposition Workflow:
  CLIP Encode → KinamixCFGDecomp → positive/negative → KSampler
  Set KSampler cfg_scale = concept_scale (sweet spot 3.5)

  v_guided = v_text + cfg * (v_concept - v_text)
"""

import copy
import folder_paths

from .embedding import apply_embedding, load_embedding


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


class KinamixSlerp:
    """Spherical interpolation — smooth concept strength via angular rotation.

    Interpolates concept tokens on the hypersphere between the text mean
    direction and the trained concept direction. Preserves embedding norm,
    giving perceptually uniform strength response.

    strength=0.0  → concept positions = text mean (no concept)
    strength=0.5  → midpoint on great circle
    strength=1.0  → original trained concept tokens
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
        from .scaling import apply_slerp
        result = apply_slerp(conditioning, embedding, strength)
        return (result,)


class KinamixOrtho:
    """Orthogonal projection — isolate and scale concept's unique contribution.

    Decomposes concept tokens into parallel (shared with text) and perpendicular
    (concept-unique) components. Scales only the perpendicular part, giving
    precise control over what the concept adds beyond text.

    strength=0.0  → concept positions = text mean (no unique contribution)
    strength=0.5  → half the concept's unique signal
    strength=1.0  → text mean + full perpendicular component
    strength>1.0  → amplified unique component (extrapolation)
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
                    "default": 1.0,
                    "min": 0.0,
                    "max": 5.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        from .scaling import apply_ortho
        result = apply_ortho(conditioning, embedding, strength)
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


class KinamixGatedApply:
    """Post-Softmax Gating Apply — prepare concept embedding for attention gating.

    Appends concept tokens at full strength and stores gating parameters
    in conditioning metadata. Must be paired with Kinamix Gated Patch
    on the model pathway for the strength to take effect.

    This achieves linear strength scaling by gating attention weights
    AFTER softmax, then renormalizing. Numerically verified: strength
    maps proportionally to concept attention mass across the full 0-1 range.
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
        from .scaling import prepare_gated
        result = prepare_gated(conditioning, embedding, strength)
        return (result,)


class KinamixGatedPatch:
    """Post-Softmax Gating Model Patch — linear concept strength via attention gating.

    Replaces the model's cross-attention computation so that after softmax,
    concept token attention weights are multiplied by strength and renormalized.
    This gives perfectly linear strength control across the full 0-1 range.

    Requires conditioning prepared by Kinamix Gated Apply.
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
        import math
        import torch
        import torch.nn.functional as F
        from .scaling import make_gated_attn_replace

        # Read gated params from conditioning metadata
        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_gated_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Gated Patch] Warning: no concept tokens found in conditioning. "
                  "Make sure to use Kinamix Gated Apply first.")
            return (model,)

        print(f"[Kinamix Gated Patch] Patching attention: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        gated_fn = make_gated_attn_replace(num_concept, strength)

        try:
            # Try to discover block structure from the model
            model_inner = patched.model
            blocks_patched = 0

            # MMDiT / DiT models: check for transformer blocks
            if hasattr(model_inner, 'diffusion_model'):
                diff_model = model_inner.diffusion_model

                # Try common MMDiT block structures
                for attr_name in ['double_blocks', 'joint_blocks',
                                  'transformer_blocks', 'blocks']:
                    blocks = getattr(diff_model, attr_name, None)
                    if blocks is not None:
                        for i in range(len(blocks)):
                            patched.set_model_attn2_replace(gated_fn, attr_name, i)
                            blocks_patched += 1
                        break

                # UNet-style: input_blocks, middle_block, output_blocks
                if blocks_patched == 0:
                    for block_name in ['input', 'middle', 'output']:
                        block_list = getattr(diff_model, f'{block_name}_blocks',
                                           getattr(diff_model, f'{block_name}_block', None))
                        if block_list is not None:
                            count = len(block_list) if hasattr(block_list, '__len__') else 1
                            for i in range(count):
                                try:
                                    patched.set_model_attn2_replace(gated_fn, block_name, i)
                                    blocks_patched += 1
                                except Exception:
                                    pass

            if blocks_patched > 0:
                print(f"[Kinamix Gated Patch] Registered attn2_replace on {blocks_patched} blocks")
            else:
                # Fallback: use attn2_patch with logit-bias approximation
                print("[Kinamix Gated Patch] Could not enumerate blocks for attn2_replace. "
                      "Falling back to attn2_patch with logit-bias approximation.")
                bias = 10.0 * (strength - 1.0) if strength > 0 else -100.0

                def logit_bias_patch(q, k, v, extra_options):
                    k = k.clone()
                    v = v.clone()
                    if strength == 0.0:
                        k[:, -num_concept:, :] = 0
                        v[:, -num_concept:, :] = 0
                    else:
                        k_scale = math.exp(max(bias, -20.0))
                        k[:, -num_concept:, :] *= k_scale
                        v[:, -num_concept:, :] *= strength
                    return (q, k, v)

                patched.set_model_attn2_patch(logit_bias_patch)
                print(f"[Kinamix Gated Patch] Fallback: logit-bias patch applied "
                      f"(k_scale={math.exp(max(bias, -20.0)):.6f})")

        except Exception as e:
            print(f"[Kinamix Gated Patch] Error during block discovery: {e}")
            print("[Kinamix Gated Patch] Falling back to V-Only patch behavior")
            from .scaling import make_v_only_attn_patch
            patch_fn = make_v_only_attn_patch(num_concept, strength)
            patched.set_model_attn2_patch(patch_fn)

        return (patched,)
