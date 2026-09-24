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


def make_guider(model, positive, negative, plan):
    try:
        from comfy.samplers import CFGGuider, calc_cond_batch
    except ImportError as exc:
        raise GuidanceError(
            "KEF_RUNTIME_UNAVAILABLE",
            "ComfyUI sampling APIs are unavailable.",
            fix="Install this repository in custom_nodes and update ComfyUI.",
        ) from exc
    if not callable(getattr(model, "clone", None)) or not callable(
        getattr(model, "is_dynamic", None)
    ):
        raise GuidanceError(
            "KEF_MODEL_UNSUPPORTED", "Connect a native ComfyUI MODEL (ModelPatcher)."
        )
    validate_options(model.model_options)
    family = plan.identity.family
    validate_conditioning(positive, family)
    if negative is not None:
        validate_conditioning(negative, family, "Negative")
    has_concepts = any(branch.artifact is not None for branch in plan.branches)
    if has_concepts:
        positive = prepare_conditioning(positive, family)
        if negative is not None:
            negative = prepare_conditioning(negative, family)

    class KEFGuider(CFGGuider):
        def sample(self, *args, **kwargs):
            try:
                return super().sample(*args, **kwargs)
            finally:
                # Native cleanup restores patches, but some ComfyUI versions
                # retain processed GPU conditions on the guider after errors.
                # Cached KEF nodes must not keep those per-run tensors alive.
                for name in ("conds", "inner_model", "loaded_models"):
                    self.__dict__.pop(name, None)

        def predict_noise(self, x, timestep, model_options=None, seed=None):
            options = self.model_options if model_options is None else model_options
            validate_options(options)
            sources = []
            for branch in plan.branches:
                conditions = self.conds[branch.key]
                if family == "anima" and branch.artifact is not None:
                    conditions = append_anima_processed(conditions, branch.artifact)
                sources.append(conditions)
            # calc_cond_batch returns ComfyUI denoised predictions for every model
            # type; never mix raw velocity/epsilon with this representation.
            predictions = calc_cond_batch(self.inner_model, sources, x, timestep, options)
            return plan.compose(
                {
                    branch.key: prediction
                    for branch, prediction in zip(plan.branches, predictions, strict=True)
                }
            )

    guider = KEFGuider(model.clone())
    guider.set_cfg(plan.text_cfg)
    guider.plan = plan
    conditions = {}
    for branch in plan.branches:
        source = negative if branch.key == "negative" else positive
        if branch.artifact is not None:
            source = append_conditioning(source, branch.artifact)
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
    # Inherit ComfyUI's model loading, condition processing, cancellation and
    # cleanup lifecycle. No global monkey patches or forward hooks are installed.
    guider.inner_set_conds(conditions)
    return guider
