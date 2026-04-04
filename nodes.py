"""ComfyUI V1 nodes for Kinamix DSCI concept embeddings.

Core nodes:
  - KinamixLoadEmbedding: Load a .safetensors/.pt embedding
  - KinamixApplyEmbedding: Inject concept tokens into conditioning (DFG interpolation)
  - KinamixDFG: Decomposed Flow Guidance (positive/negative split)
  - KinamixMultiEmbedding: Load and blend multiple embeddings

V-Only (model patch):
  - KinamixVOnlyApply + KinamixVOnlyPatch: K-zero + V-scale on attn2

V2 Strength Strategies:
  - KinamixNoiseCorrupt: Text-mean interpolation for smooth concept strength
  - KinamixGatedAttn1Apply + KinamixGatedAttn1Patch: K-scaling on attn1 (MMDiT)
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


class KinamixNoiseCorrupt:
    """Noise Corruption — destroy concept direction with norm-matched noise.

    Gaussian noise corrupts the angular signature softmax locks onto.
    Magnitude suppression makes low-strength tokens invisible.

    strength=0.0  → no concept (baseline)
    strength=0.25 → subtle (just above noise floor)
    strength=0.50 → moderate (sweet spot)
    strength=0.75 → strong
    strength=1.0  → full concept

    Model-agnostic: works on any MMDiT architecture.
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
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
            },
            "optional": {
                "curve": ("FLOAT", {
                    "default": 1.25, "min": 1.0, "max": 5.0,
                    "step": 0.25, "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength, seed, curve=1.0):
        from .scaling import apply_noise_corrupt
        result = apply_noise_corrupt(conditioning, embedding, strength, seed, curve)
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


class KinamixDualKVApply:
    """Dual KV Apply — prepare concept embedding for MMDiT dual KV gating.

    Appends concept tokens at full strength and stores Dual KV parameters
    in conditioning metadata. Must be paired with Kinamix Dual KV Patch
    on the model pathway for the strength to take effect.

    Dual KV scales BOTH K and V, providing double suppression:
    at strength=0, K=0 and V=0 guarantee zero concept contribution.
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
        from .scaling import prepare_dual_kv
        return (prepare_dual_kv(conditioning, embedding, strength),)


class KinamixOutputDFG:
    """Output DFG — perfectly linear concept strength via multi-conditioning.

    Creates two conditioning entries and lets ComfyUI's calc_cond_batch blend
    the model outputs:

        Entry A: text + concept tokens, weight = strength
        Entry B: text only,             weight = 1 - strength

    The concept contribution is cfg * s * (ε_concept - ε_text) — perfectly
    linear in s. No model patch required; works with any KSampler.

    Trade-off: ~50% more compute than single-conditioning strategies because
    two model passes are required (one per conditioning entry).

    strength=0.0 → pure text (Entry B only)
    strength=0.5 → equal blend
    strength=1.0 → full concept (Entry A only)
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
        from .scaling import apply_output_dfg
        return (apply_output_dfg(conditioning, embedding, strength),)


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


class KinamixDualKVPatch:
    """Dual KV Model Patch — MMDiT-compatible concept attention gating.

    Patches attn1 (joint attention) to scale BOTH concept K and V vectors
    by strength. Handles both 3D and 4D tensors for MMDiT compatibility.
    Requires conditioning prepared by Kinamix Dual KV Apply.

    At strength=0: K=0 AND V=0 → guaranteed zero concept contribution.
    At strength=1: unchanged → full concept influence.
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
        from .scaling import make_dual_kv_attn1_patch

        _, metadata = conditioning[0]
        num_concept = metadata.get("kinamix_num_concept", 0)
        strength = metadata.get("kinamix_dual_kv_strength", 1.0)

        if num_concept == 0:
            print("[Kinamix Dual KV] Warning: no concept tokens found. "
                  "Use Kinamix Dual KV Apply first.")
            return (model,)

        print(f"[Kinamix Dual KV] Patching attn1: {num_concept} concept tokens, "
              f"strength={strength:.3f}")

        patched = model.clone()
        patch_fn = make_dual_kv_attn1_patch(num_concept, strength)
        patched.set_model_attn1_patch(patch_fn)

        return (patched,)


