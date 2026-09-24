"""One-time explicit provenance import for historical, unlabelled Qwen DSCI files.

Run only for an embedding you know was trained for Qwen Image:
    python -m kef_guidance.import_qwen SOURCE OUTPUT.safetensors
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .artifacts import COMMON_FORMAT, MAX_ARTIFACT_BYTES, load_artifact
from .errors import GuidanceError


def import_qwen(source, destination):
    """Preserve learned tokens and record the user's explicit family declaration."""
    source, destination = Path(source), Path(destination)
    if destination.suffix.lower() != ".safetensors":
        raise GuidanceError("KEF_ARTIFACT_INVALID", "The output must end in .safetensors.")
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination.name}")
    digest = hashlib.sha256()
    total = 0
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            total += len(chunk)
            if total > MAX_ARTIFACT_BYTES:
                raise GuidanceError(
                    "KEF_ARTIFACT_INVALID", "Source exceeds the artifact size limit."
                )
            digest.update(chunk)
    identity = digest.hexdigest()
    artifact = load_artifact(
        source,
        migration_metadata={
            "source_sha256": identity,
            "evidence": "User explicitly identified the source as a Qwen Image DSCI training export.",
            "metadata": {"family": "qwen-image"},
        },
    )
    from safetensors.torch import save

    metadata = dict(artifact.metadata)
    metadata.update(
        format=COMMON_FORMAT,
        migration_source_sha256=identity,
        migration_evidence="user-declared-qwen-image-training-origin",
    )
    serialized = {
        key: value if isinstance(value, str) else json.dumps(value)
        for key, value in metadata.items()
    }
    payload = save({"tokens": artifact.tokens.contiguous()}, metadata=serialized)
    # Exclusive creation prevents accidental overwrites, including racing callers.
    with destination.open("xb") as handle:
        handle.write(payload)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        output = import_qwen(args.source, args.destination)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Imported {output.name}. Copy it to ComfyUI/models/embeddings.")


if __name__ == "__main__":
    main()
