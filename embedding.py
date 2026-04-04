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

    Returns dict with keys:
        tokens: Tensor [num_tokens, hidden_dim]
        method: str ("dsci")
        name: str (filename stem)
        encoder: str | None (e.g. "qwen3-8b", "qwen2.5-vl")
        hidden_dim: int
        num_tokens: int
    """
    path = str(path)
    ext = Path(path).suffix.lower()

    if ext == ".safetensors":
        from safetensors.torch import load_file
        from safetensors import safe_open
        data = load_file(path)
        tokens = data.get("tokens")
        if tokens is None:
            raise ValueError(f"No 'tokens' key found in safetensors file: {path}")
        # Read safetensors metadata header
        meta = {}
        with safe_open(path, framework="pt") as f:
            meta = f.metadata() or {}
        name = Path(path).stem
        return {
            "tokens": tokens,
            "method": meta.get("method", "dsci"),
            "name": name,
            "encoder": meta.get("encoder"),
            "hidden_dim": tokens.shape[-1],
            "num_tokens": tokens.shape[0],
        }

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
    tokens = data["tokens"]
    name = Path(path).stem
    return {
        "tokens": tokens,
        "method": method,
        "name": name,
        "encoder": data.get("encoder"),
        "hidden_dim": tokens.shape[-1],
        "num_tokens": tokens.shape[0],
    }


def apply_embedding(
    conditioning: list,
    embedding: dict,
    strength: float,
) -> list:
    """Inject concept tokens into conditioning using interpolation blending.

    Instead of scaling token magnitude (which doesn't affect attention),
    we blend between text-only and text+concept conditioning tensors:

        output = text_cond * (1 - strength) + text_plus_concept * strength

    This produces smooth, continuous control over concept influence because
    it operates on the hidden state values directly, not on attention weights.

    strength=0.0 → pure text conditioning (no concept)
    strength=1.0 → full concept injection
    strength=0.5 → 50/50 blend of text and text+concept
    """
    if strength == 0.0:
        return copy.deepcopy(conditioning)

    result = copy.deepcopy(conditioning)
    num_concept = embedding["tokens"].shape[0]
    emb_dim = embedding["tokens"].shape[-1]
    token_norm = embedding["tokens"].norm().item()

    # Validate embedding dim matches conditioning dim
    if conditioning:
        cond_dim = conditioning[0][0].shape[-1]
        if emb_dim != cond_dim:
            encoder = embedding.get("encoder", "unknown")
            raise ValueError(
                f"Embedding dim {emb_dim} ({encoder}) doesn't match "
                f"conditioning dim {cond_dim} — this embedding was "
                f"trained for a different encoder"
            )

    print(f"[Kinamix] apply_embedding: {num_concept} tokens, dim={emb_dim}, "
          f"strength={strength:.2f}, token_norm={token_norm:.4f}, "
          f"encoder={embedding.get('encoder', 'unknown')}")

    for i, (cond_tensor, metadata) in enumerate(result):
        print(f"[Kinamix]   cond[{i}]: shape={list(cond_tensor.shape)}, "
              f"dtype={cond_tensor.dtype}, device={cond_tensor.device}")
        print(f"[Kinamix]   metadata keys: {list(metadata.keys())}")

        # Build text+concept conditioning (full strength tokens)
        tokens = embedding["tokens"].unsqueeze(0).expand(cond_tensor.shape[0], -1, -1)
        tokens = tokens.to(dtype=cond_tensor.dtype, device=cond_tensor.device)
        text_plus_concept = torch.cat([cond_tensor, tokens], dim=1)

        # Build text-only conditioning (zero-padded to same length)
        padding = torch.zeros_like(tokens)
        text_only_padded = torch.cat([cond_tensor, padding], dim=1)

        # Interpolate: blend between text-only and text+concept
        combined = text_only_padded * (1.0 - strength) + text_plus_concept * strength

        print(f"[Kinamix]   interpolation: {list(cond_tensor.shape)} → {list(combined.shape)}, "
              f"strength={strength:.2f}")

        # Extend attention masks if present
        for mask_key in ("cross_attn_mask", "encoder_hidden_states_mask"):
            if mask_key in metadata:
                mask = metadata[mask_key]
                ones = torch.ones(
                    mask.shape[0], num_concept,
                    dtype=mask.dtype, device=mask.device,
                )
                metadata[mask_key] = torch.cat([mask, ones], dim=1)
                print(f"[Kinamix]   mask '{mask_key}': extended")

        result[i] = (combined, metadata)

    return result
