"""Kinamix DSCI concept embeddings — loader and conditioning injection.

Supports .safetensors (recommended) and legacy .pt formats.
"""

import copy
from pathlib import Path

import torch


def load_embedding(path: str) -> dict:
    """Load a DSCI embedding file and return concept tokens for injection.

    Supports:
        .safetensors — recommended, safe format (no arbitrary code execution)
        .pt — legacy torch.save format (backward compat)
    """
    path = str(path)
    ext = Path(path).suffix.lower()

    if ext == ".safetensors":
        from safetensors.torch import load_file
        data = load_file(path)
        # safetensors stores flat tensors — reconstruct the dict
        tokens = data.get("tokens")
        if tokens is None:
            raise ValueError(f"No 'tokens' key found in safetensors file: {path}")
        name = Path(path).stem
        return {"tokens": tokens, "method": "dsci", "name": name}

    # Legacy .pt format
    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise ValueError(f"Corrupted or invalid embedding file: {path}") from exc

    method = data.get("method", "dsci")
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
    """Inject concept tokens into conditioning with strength scaling.

    Tokens are appended to the conditioning sequence and attention masks
    are extended to include the new positions. Handles both standard
    ComfyUI mask key (cross_attn_mask) and Qwen-Image mask key
    (encoder_hidden_states_mask).
    """
    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]
    token_norm = embedding["tokens"].norm().item()

    print(f"[Kinamix] apply_embedding: {num_concept} tokens, strength={strength:.2f}, "
          f"token_norm={token_norm:.4f}, scaled_norm={token_norm * strength:.4f}")

    for i, (cond_tensor, metadata) in enumerate(result):
        print(f"[Kinamix]   cond[{i}]: shape={list(cond_tensor.shape)}, "
              f"dtype={cond_tensor.dtype}, device={cond_tensor.device}")
        print(f"[Kinamix]   metadata keys: {list(metadata.keys())}")

        scaled = embedding["tokens"] * strength
        scaled = scaled.unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        scaled = scaled.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
        combined = torch.cat([cond_tensor, scaled], dim=1)

        print(f"[Kinamix]   combined: {list(cond_tensor.shape)} → {list(combined.shape)}")

        # Extend attention masks — check all known mask keys
        mask_found = False
        for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
            if mask_key in metadata:
                mask = metadata[mask_key]
                ones = torch.ones(
                    mask.shape[0], num_concept,
                    dtype=mask.dtype, device=mask.device,
                )
                metadata[mask_key] = torch.cat([mask, ones], dim=1)
                mask_found = True
                print(f"[Kinamix]   mask '{mask_key}': {list(mask.shape)} → {list(metadata[mask_key].shape)}")

        if not mask_found:
            print(f"[Kinamix]   WARNING: no attention mask found — tokens may be ignored!")

        result[i] = (combined, metadata)

    return result
