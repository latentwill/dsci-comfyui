"""Tests for embedding loader."""

import pytest
import torch

from embedding import load_embedding


class TestLoadValidDsciEmb:
    """Behavior: When a user loads a trained concept embedding, the system extracts the concept tokens for injection.
    Business rule: Only DSCI embeddings are supported; tokens must be 2D with hidden_dim=3584.
    """

    def test_load_valid_dsci_emb(self, valid_emb_path):
        result = load_embedding(valid_emb_path)

        assert result["method"] == "dsci"
        assert result["tokens"].shape == (4, 3584)
        assert result["name"] == "valid_concept"
        assert isinstance(result["tokens"], torch.Tensor)


class TestRejectNonDsciEmb:
    """Behavior: When a user accidentally loads a PECV/VCE embedding, they get a clear error."""

    def test_reject_non_dsci_emb(self, make_emb_file):
        pecv_path = make_emb_file(name="pecv_concept", method="pecv")

        with pytest.raises(ValueError, match="(?i)dsci") as exc_info:
            load_embedding(pecv_path)

        assert "pecv" in str(exc_info.value).lower()


class TestHandleCorruptedAndMissingFiles:
    """Behavior: When a user points to a bad file, they get actionable error messages."""

    def test_load_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_embedding("/nonexistent/path/missing.emb")

    def test_load_corrupted_file(self, tmp_emb_dir):
        corrupted_path = str(tmp_emb_dir / "corrupted.emb")
        with open(corrupted_path, "w") as f:
            f.write("this is not a torch file")

        with pytest.raises(ValueError, match="(?i)(corrupted|invalid)"):
            load_embedding(corrupted_path)
