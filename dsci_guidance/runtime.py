"""ComfyUI GUIDER integration; imported only when a sampler node is executed."""

from __future__ import annotations

from .conditioning import (
    append_anima_processed,
    append_conditioning,
    prepare_conditioning,
    validate_conditioning,
    validate_options,
)
from .errors import GuidanceError
from .qwen import compose_normalized
from .scheduling import prepare_sampling_sigmas


def make_guider(model, positive, negative, plan):
    try:
        from comfy.samplers import CFGGuider, calc_cond_batch
    except ImportError as exc:
        raise GuidanceError(
            "DSCI_RUNTIME_UNAVAILABLE",
            "ComfyUI sampling APIs are unavailable.",
            fix="Install this repository in custom_nodes and update ComfyUI.",
        ) from exc
    if not callable(getattr(model, "clone", None)) or not callable(
        getattr(model, "is_dynamic", None)
    ):
        raise GuidanceError(
            "DSCI_MODEL_UNSUPPORTED", "Connect a native ComfyUI MODEL (ModelPatcher)."
        )
    validate_options(model.model_options)
    family = plan.identity.family
    validate_conditioning(positive, family)
    if negative is not None:
        validate_conditioning(negative, family, "Negative")
    has_concepts = any(branch.artifact is not None for branch in plan.branches)
    normalize_qwen = family == "qwen-image" and plan.text_cfg > 1
    if has_concepts:
        positive = prepare_conditioning(positive, family)
        if any(branch.key == "negative" for branch in plan.branches):
            negative = prepare_conditioning(negative, family)

    class DSCIGuider(CFGGuider):
        def sample(self, noise, latent_image, sampler, sigmas, *args, **kwargs):
            self.__dict__.pop("_anima_cache", None)
            try:
                sigmas = prepare_sampling_sigmas(
                    self.model_patcher, plan.identity, latent_image, sigmas
                )
                return super().sample(noise, latent_image, sampler, sigmas, *args, **kwargs)
            finally:
                for name in ("conds", "inner_model", "loaded_models", "_anima_cache"):
                    self.__dict__.pop(name, None)

        def predict_noise(self, x, timestep, model_options=None, seed=None):
            options = self.model_options if model_options is None else model_options
            validate_options(options)
            if not has_concepts and not normalize_qwen:
                return super().predict_noise(x, timestep, options, seed)
            sources = []
            for branch in plan.branches:
                conditions = self.conds[branch.key]
                if family == "anima" and branch.artifact is not None:
                    import torch

                    if not torch.is_inference_mode_enabled():
                        append_anima_processed(conditions, branch.artifact, plan.token_strength)
                    refs = tuple(
                        (
                            condition,
                            condition.get("model_conds"),
                            condition.get("model_conds", {}).get("c_crossattn"),
                            getattr(
                                condition.get("model_conds", {}).get("c_crossattn"), "cond", None
                            ),
                        )
                        for condition in conditions
                    )
                    signature = tuple(tuple(id(value) for value in row) for row in refs)
                    cache = self.__dict__.setdefault("_anima_cache", {})
                    cached = cache.get(branch.key)
                    if cached is None or cached[0] is not conditions or cached[1] != signature:
                        appended = append_anima_processed(
                            conditions, branch.artifact, plan.token_strength
                        )
                        cached = (conditions, signature, refs, appended)
                        cache[branch.key] = cached
                    conditions = cached[3]
                sources.append(conditions)
            predictions = calc_cond_batch(self.inner_model, sources, x, timestep, options)
            predictions = {
                branch.key: prediction
                for branch, prediction in zip(plan.branches, predictions, strict=True)
            }
            if normalize_qwen:
                return compose_normalized(plan, predictions, x, timestep)
            return plan.compose(predictions)

    guider = DSCIGuider(model.clone())
    guider.set_cfg(plan.text_cfg)
    guider.plan = plan
    if not has_concepts and not normalize_qwen:
        conditions = {"positive": positive}
        if negative is not None:
            conditions["negative"] = negative
        guider.inner_set_conds(conditions)
        return guider
    conditions = {}
    for branch in plan.branches:
        source = negative if branch.key == "negative" else positive
        if branch.artifact is not None:
            source = append_conditioning(source, branch.artifact, plan.token_strength)
        conditions[branch.key] = [
            [
                tensor,
                {
                    **metadata,
                    "prompt_type": "negative" if branch.key == "negative" else "positive",
                },
            ]
            for tensor, metadata in source
        ]
    guider.inner_set_conds(conditions)
    return guider
