"""Kinamix DSCI concept embeddings — loader and conditioning injection."""

import copy
from pathlib import Path

import torch


def load_embedding(path: str) -> dict:
    """Load a DSCI .emb file and return concept tokens for injection."""
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupted or invalid embedding file: {path}") from exc
    method = data["method"]
    if method != "dsci":
        raise ValueError(
            f"Only DSCI embeddings are supported, got '{method}'"
        )
    name = Path(path).stem
    return {"tokens": data["tokens"], "method": method, "name": name}


def apply_embedding(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Inject concept tokens into conditioning with strength scaling."""
    result = copy.deepcopy(conditioning)

    for i, (cond_tensor, metadata) in enumerate(result):
        scaled = embedding["tokens"] * strength
        scaled = scaled.unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        combined = torch.cat([cond_tensor, scaled], dim=1)

        if "cross_attn_mask" in metadata:
            num_concept = embedding["tokens"].shape[0]
            mask = metadata["cross_attn_mask"]
            ones = torch.ones(
                mask.shape[0], num_concept, dtype=mask.dtype, device=mask.device
            )
            metadata["cross_attn_mask"] = torch.cat([mask, ones], dim=1)

        result[i] = (combined, metadata)

    return result
