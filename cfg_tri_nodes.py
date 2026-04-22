"""3-way CFG decomposition via model patch.

KinamixCFGTriApply — overrides the KSampler's CFG combine with:
    v = v_uncond + cfg*(v_text - v_uncond) + concept_scale*(v_full - v_text)

- v_uncond : user's real negative prompt (ComfyUI already runs this)
- v_full   : positive + concept tokens    (ComfyUI already runs this)
- v_text   : positive WITHOUT concept     (third forward, done inside the
             sampler_cfg_function via comfy.samplers.calc_cond_batch)

Works with any standard KSampler — no new sampler node. Cost: 3 transformer
forwards per denoising step instead of 2.

The text-only cond is derived at cfg-time from `args["input_cond"]` (the
already-processed positive cond ComfyUI hands to the cfg_function) by
slicing the trailing `num_concept` tokens off each CONDCrossAttn tensor.
That avoids re-running `convert_cond` / `process_conds` inside the closure
and sidesteps the raw-vs-processed cond format mismatch that otherwise
blows up calc_cond_batch.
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


def _strip_concept_from_processed_cond(input_cond: list, num_concept: int) -> list:
    """Return a processed-cond list with the trailing num_concept tokens removed.

    `input_cond` is the form ComfyUI passes into the cfg_function: a list of
    dicts, each with `model_conds` (dict of CONDRegular/CONDCrossAttn objects
    keyed by name), plus optional mask-style keys at the dict level.

    We slice along dim=-2 of any tensor whose sequence length exceeds
    num_concept — that's the cross_attn / encoder-hidden-states stream
    where `_append_concept` added tokens. Pooled outputs and scalars are
    left alone.
    """
    import torch

    out = []
    for c in input_cond:
        new_c = {k: v for k, v in c.items() if k != "model_conds"}
        new_model_conds = {}
        for key, mc in c.get("model_conds", {}).items():
            tensor = getattr(mc, "cond", None)
            if (
                torch.is_tensor(tensor)
                and tensor.ndim >= 2
                and tensor.shape[-2] > num_concept
            ):
                stripped = tensor[..., :-num_concept, :].contiguous()
                new_model_conds[key] = mc._copy_with(stripped)
            else:
                new_model_conds[key] = mc
        new_c["model_conds"] = new_model_conds

        for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
            mask = new_c.get(mask_key)
            if torch.is_tensor(mask) and mask.shape[-1] > num_concept:
                new_c[mask_key] = mask[..., :-num_concept].contiguous()

        out.append(new_c)
    return out


def _make_cfg_tri_fn(num_concept: int, concept_scale: float):
    """Build a sampler_cfg_function closure that derives text-only cond
    from the processed positive cond ComfyUI passes in each step.

    ComfyUI's sampler_cfg_function contract (see comfy/samplers.py
    cfg_function): the callback must return **epsilon-form** output
    (noise prediction), because the caller does
    `cfg_result = x - fn(args)` to recover the x0 prediction. Returning
    x0-form here would get inverted into nonsense and the sampler
    denoises in the wrong direction — pure noise output was the symptom.

    We combine the three forwards in epsilon space: `args["cond"]` and
    `args["uncond"]` are already epsilon-form (x - cond_pred); for the
    extra text-only forward we compute its epsilon from the x0 that
    calc_cond_batch returns.

    The closure carries a `call_count` attribute so tests (and Exp 30's
    sanity check) can confirm the sampler hook actually fires on MMDiT
    — if it doesn't, the whole velocity-residual strategy is dead.
    """

    def cfg_tri(args):
        eps_full = args["cond"]      # x - cond_pred  (epsilon form)
        eps_uncond = args["uncond"]  # x - uncond_pred (epsilon form)
        cond_scale = args["cond_scale"]
        x = args["input"]
        timestep = args["timestep"]
        model = args["model"]
        model_options = args.get("model_options", {})
        input_cond = args["input_cond"]

        text_only_cond = _strip_concept_from_processed_cond(
            input_cond, num_concept
        )

        # Third forward: positive prompt WITHOUT concept tokens.
        # calc_cond_batch returns x0 predictions; convert to epsilon.
        from comfy.samplers import calc_cond_batch

        (x0_text,) = calc_cond_batch(
            model, [text_only_cond], x, timestep, model_options
        )
        eps_text = x - x0_text

        cfg_tri.call_count += 1
        if cfg_tri.call_count == 1:
            print(
                f"[Kinamix CFG-Tri] cfg_fn fired (step 1): "
                f"cfg={cond_scale:.2f}, concept_scale={concept_scale:.2f}"
            )

        # Three-way combine in epsilon space. ComfyUI inverts to x0 via
        # `cfg_result = x - fn(args)`, so returning epsilon is required.
        return (
            eps_uncond
            + cond_scale * (eps_text - eps_uncond)
            + concept_scale * (eps_full - eps_text)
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

        num_concept = int(embedding["tokens"].shape[0])
        positive_full = _append_concept(positive, embedding)      # + concept

        print(
            f"[Kinamix CFG-Tri] patching model: "
            f"concept_scale={concept_scale:.2f}, "
            f"num_concept={num_concept}, dim={emb_dim}"
        )

        patched = model.clone()
        cfg_fn = _make_cfg_tri_fn(num_concept, concept_scale)
        patched.set_model_sampler_cfg_function(cfg_fn)

        return (patched, positive_full)


NODE_CLASS_MAPPINGS = {
    "KinamixCFGTriApply": KinamixCFGTriApply,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "KinamixCFGTriApply": "Kinamix CFG-Tri Apply (3-pass)",
}
