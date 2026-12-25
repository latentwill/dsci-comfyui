import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("name,count", [("one-concept", 1), ("two-concept", 2)])
def test_workflow_fragments_have_consistent_typed_links(name, count):
    path = Path(__file__).resolve().parents[1] / "workflows" / f"{name}.json"
    data = json.loads(path.read_text())
    nodes = {node["id"]: node for node in data["nodes"]}
    assert len(nodes) == count + (2 if count == 1 else 3)
    for link_id, source_id, source_slot, target_id, target_slot, kind in data["links"]:
        source = nodes[source_id]["outputs"][source_slot]
        target = nodes[target_id]["inputs"][target_slot]
        assert source["type"] == kind
        assert kind in target["type"].split(",")
        assert link_id in source["links"]
        assert target["link"] == link_id
    guidance = next(n for n in nodes.values() if n["type"] == "DSCIEmbeddingGuidance")
    assert guidance["inputs"][0]["link"] is None
    assert guidance["inputs"][1]["link"] is None


def test_qwen21_workflows_use_dsci_nodes_and_token_strength():
    wf_dir = Path(__file__).resolve().parents[1] / "workflows"
    api = json.loads((wf_dir / "qwen-image-2.1-api.json").read_text())
    assert api["6"]["class_type"] == "DSCILoadEmbedding"
    assert api["8"]["class_type"] == "DSCIEmbeddingGuidance"
    assert api["8"]["inputs"]["token_strength"] == 0.5
    visual = json.loads((wf_dir / "qwen-image-2.1.json").read_text())
    types = {n["type"] for n in visual["nodes"]}
    assert {"DSCILoadEmbedding", "DSCIEmbeddingGuidance"}.issubset(types)
    guidance = next(n for n in visual["nodes"] if n["type"] == "DSCIEmbeddingGuidance")
    assert guidance["widgets_values_named"]["token_strength"] == 0.5
