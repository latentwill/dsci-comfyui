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
    """Apply a loaded Kinamix DSCI concept embedding to conditioning."""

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
                    "max": 2.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            }
        }

    def execute(self, conditioning, embedding, strength):
        result = apply_embedding(conditioning, embedding, strength)
        return (result,)


class KinamixDFG:
    """Decomposed Flow Guidance — split into positive (text+concept) and negative.

    Takes text conditioning + embedding and outputs both:
    - positive: text with concept tokens injected (scaled by strength)
    - negative: text-only baseline, or custom negative prompt if provided

    Wire positive → KSampler positive, negative → KSampler negative.
    KSampler cfg_scale acts as concept_scale (try 2.0-4.0, sweet spot 3.5).

    Optional negative_conditioning: provide a separate CLIP Encode with your
    negative prompt. If not connected, uses the original text conditioning
    (standard DFG decomposition).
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
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                    "round": 0.01,
                }),
            },
            "optional": {
                "negative_conditioning": ("CONDITIONING",),
            },
        }

    def execute(self, conditioning, embedding, strength, negative_conditioning=None):
        # Positive = text + concept tokens
        positive = apply_embedding(conditioning, embedding, strength)
        # Negative = custom negative prompt if provided, otherwise text-only baseline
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
                    "default": 1.0, "min": 0.0, "max": 2.0,
                    "step": 0.05, "round": 0.01,
                }),
            },
            "optional": {
                "embedding_2": (options,),
                "strength_2": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0,
                    "step": 0.05, "round": 0.01,
                }),
                "embedding_3": (options,),
                "strength_3": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0,
                    "step": 0.05, "round": 0.01,
                }),
                "embedding_4": (options,),
                "strength_4": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 2.0,
                    "step": 0.05, "round": 0.01,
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
