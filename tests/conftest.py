"""Shared fixtures for kinamix-embeddings-comfyui tests."""

from __future__ import annotations

import pytest
import torch


@pytest.fixture
def tmp_emb_dir(tmp_path):
    """Temporary directory simulating ComfyUI/models/kinamix_embeddings/."""
    return tmp_path


@pytest.fixture
def make_emb_file(tmp_emb_dir):
    """Factory fixture: creates a .emb file with given parameters."""

    def _make(
        name: str = "test_concept",
        method: str = "dsci",
        num_tokens: int = 4,
        hidden_dim: int = 3584,
        token_values: torch.Tensor | None = None,
    ) -> str:
        if token_values is None:
            token_values = torch.randn(num_tokens, hidden_dim)
        payload = {
            "method": method,
            "hidden_dim": hidden_dim,
            "tokens": token_values,
        }
        path = str(tmp_emb_dir / f"{name}.emb")
        torch.save(payload, path)
        return path

    return _make


@pytest.fixture
def valid_emb_path(make_emb_file):
    """A valid DSCI .emb file with 4 tokens of dim 3584."""
    return make_emb_file(name="valid_concept", num_tokens=4)


@pytest.fixture
def make_embedding_dict():
    """Factory fixture: creates an embedding dict as returned by load_embedding."""

    def _make(
        num_tokens: int = 4,
        hidden_dim: int = 3584,
        token_values: torch.Tensor | None = None,
    ) -> dict:
        if token_values is None:
            token_values = torch.randn(num_tokens, hidden_dim)
        return {"tokens": token_values, "method": "dsci", "name": "test_concept"}

    return _make


@pytest.fixture
def make_conditioning():
    """Factory fixture: creates mock ComfyUI CONDITIONING data."""

    def _make(
        batch_size: int = 1,
        seq_len: int = 77,
        hidden_dim: int = 3584,
        include_mask: bool = False,
    ) -> list:
        cond_tensor = torch.randn(batch_size, seq_len, hidden_dim)
        metadata = {"pooled_output": torch.randn(batch_size, hidden_dim)}
        if include_mask:
            metadata["cross_attn_mask"] = torch.ones(
                batch_size, seq_len, dtype=torch.long
            )
        return [(cond_tensor, metadata)]

    return _make
