"""3-way CFG decomposition via model patch.

KinamixCFGTriApply — overrides the KSampler's CFG combine with:
    v = v_uncond + cfg*(v_text - v_uncond) + concept_scale*(v_full - v_text)

- v_uncond : user's real negative prompt (ComfyUI already runs this)
- v_full   : positive + concept tokens    (ComfyUI already runs this)
- v_text   : positive WITHOUT concept     (third forward, done inside the
             sampler_cfg_function via comfy.samplers.calc_cond_batch)

Works with any standard KSampler — no new sampler node. Cost: 3 transformer
forwards per denoising step instead of 2.
"""

from __future__ import annotations

import copy


def _append_concept(conditioning: list, embedding: dict) -> list:
    """Append concept tokens at full trained magnitude (no interpolation)."""
    import torch

    num_concept = embedding["tokens"].shape[0]
    result = copy.deepcopy(conditioning)
    for i, (cond_tensor, metadata) in enumerate(result):
        tokens = (
            embedding["tokens"]
            .unsqueeze(0)
            .expand(cond_tensor.shape[0], -1, -1)
            .to(dtype=cond_tensor.dtype, device=cond_tensor.device)
        )
        combined = torch.cat([cond_tensor, tokens], dim=1)
        for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
            if mask_key in metadata:
                mask = metadata[mask_key]
                ones = torch.ones(
                    mask.shape[0],
                    num_concept,
                    dtype=mask.dtype,
                    device=mask.device,
                )
                metadata[mask_key] = torch.cat([mask, ones], dim=1)
        result[i] = (combined, metadata)
    return result


def _make_cfg_tri_fn(text_only_cond, concept_scale: float):
    """Build a sampler_cfg_function closure bound to the text-only cond.

    The closure carries a `call_count` attribute so tests (and Exp 30's
    sanity check) can confirm the sampler hook actually fires on MMDiT
    — if it doesn't, the whole velocity-residual strategy is dead.
    """

    def cfg_tri(args):
        # ComfyUI passes predictions in x0/denoised space. Keys vary slightly
        # between versions — accept either.
        v_full = args.get("cond_denoised", args.get("cond"))
        v_uncond = args.get("uncond_denoised", args.get("uncond"))
        cond_scale = args["cond_scale"]
        x = args["input"]
        timestep = args["timestep"]
        model = args["model"]
        model_options = args.get("model_options", {})

        # Third forward: positive prompt WITHOUT concept tokens.
        from comfy.samplers import calc_cond_batch

        (v_text,) = calc_cond_batch(
            model, [text_only_cond], x, timestep, model_options
        )

        cfg_tri.call_count += 1
        if cfg_tri.call_count == 1:
            print(
                f"[Kinamix CFG-Tri] cfg_fn fired (step 1): "
                f"cfg={cond_scale:.2f}, concept_scale={concept_scale:.2f}"
            )

        # Three-way combine — linear in x0 space.
        return (
            v_uncond
            + cond_scale * (v_text - v_uncond)
            + concept_scale * (v_full - v_text)
        )

    cfg_tri.call_count = 0
    return cfg_tri


class KinamixCFGTriApply:
    """Patch MODEL with 3-way CFG (text / text+concept / negative).

    Wire the returned `positive` to KSampler.positive and your own negative
    CLIPTextEncode to KSampler.negative. KSampler.cfg controls text guidance
    and this node's concept_scale controls concept amplification
    independently — matching the lab's preview_cfg.py two-knob design.

    Cost: 3 transformer forwards per denoising step (vs 2 for standard CFG).
    """

    CATEGORY = "Kinamix/Embeddings/CFGTri"
    FUNCTION = "execute"
    RETURN_TYPES = ("MODEL", "CONDITIONING")
    RETURN_NAMES = ("model", "positive")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "positive": ("CONDITIONING",),
                "embedding": ("KINAMIX_EMBEDDING",),
                "concept_scale": ("FLOAT", {
                    "default": 3.5,
                    "min": 0.0,
                    "max": 10.0,
                    "step": 0.1,
                    "round": 0.01,
                }),
            },
        }

    def execute(self, model, positive, embedding, concept_scale):
        emb_dim = embedding["tokens"].shape[-1]
        cond_dim = positive[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim}"
            )

        text_only_cond = copy.deepcopy(positive)                  # no concept
        positive_full = _append_concept(positive, embedding)      # + concept

        print(
            f"[Kinamix CFG-Tri] patching model: "
            f"concept_scale={concept_scale:.2f}, "
            f"num_concept={embedding['tokens'].shape[0]}, dim={emb_dim}"
        )

        patched = model.clone()
        cfg_fn = _make_cfg_tri_fn(text_only_cond, concept_scale)
        patched.set_model_sampler_cfg_function(cfg_fn)

        return (patched, positive_full)


NODE_CLASS_MAPPINGS = {
    "KinamixCFGTriApply": KinamixCFGTriApply,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixCFGTriApply": "Kinamix CFG-Tri Apply (3-pass)",
}
