import json
from pathlib import Path

import pytest


@pytest.mark.parametrize("name,count", [("one-concept", 1), ("two-concept", 2)])
def test_workflow_fragments_have_consistent_typed_links(name, count):
    path = Path(__file__).resolve().parents[1] / "workflows" / f"{name}.json"
    data = json.loads(path.read_text())
    nodes = {node["id"]: node for node in data["nodes"]}
    assert len(nodes) == count + 3
    for link_id, source_id, source_slot, target_id, target_slot, kind in data["links"]:
        source = nodes[source_id]["outputs"][source_slot]
        target = nodes[target_id]["inputs"][target_slot]
        assert source["type"] == target["type"] == kind
        assert link_id in source["links"]
        assert target["link"] == link_id
    guidance = next(n for n in nodes.values() if n["type"] == "KEFEmbeddingGuidance")
    assert guidance["widgets_values"] == [1, "Independent", "Auto", 1]
    assert guidance["inputs"][0]["link"] is None  # Native MODEL supplied by user.
    assert guidance["inputs"][1]["link"] is None
