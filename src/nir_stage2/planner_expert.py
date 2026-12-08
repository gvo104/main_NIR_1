"""Triggers and diagnostic context for expert planning."""

import json

from .tree import read_json


def stagnation_context(directory, tree, parent_id):
    nodes = {node["node_id"]: node for node in tree["nodes"]}
    node = nodes[parent_id]
    if node["parent_id"] is None or node["status"] != "PASS":
        return None

    def validation(node_id):
        return read_json(directory / "nodes" / node_id / "validation.json")

    result = validation(parent_id)
    if result["status"] != "PASS":
        return None
    vector = result.get("prediction_vector_sha256")
    recent = [(parent_id, result.get("mae"))]
    while node["parent_id"] is not None:
        ancestor_id = node["parent_id"]
        node = nodes[ancestor_id]
        ancestor = validation(ancestor_id)
        if (
            vector
            and ancestor["status"] == "PASS"
            and vector == ancestor.get("prediction_vector_sha256")
        ):
            return {"reason": "repeated_predictions", "ancestor_id": ancestor_id}
        if len(recent) < 3:
            mae = ancestor.get("mae") if ancestor["status"] == "PASS" else None
            recent.append((ancestor_id, mae))
    if len(recent) == 3:
        current, previous, earliest = (mae for _, mae in recent)
        if (
            None not in (current, previous, earliest)
            and current >= previous >= earliest
        ):
            return {
                "reason": "mae_stagnation",
                "path": [
                    {"node_id": node, "mae": mae} for node, mae in reversed(recent)
                ],
            }
    return None


def diagnostic_prompt(prompt, diagnostic):
    return (
        prompt
        + "\n# Planning diagnostic\n"
        + json.dumps(diagnostic, sort_keys=True, ensure_ascii=False)
        + "\nAddress the diagnostic while following the original planning contract. "
        "Return the complete packet in the requested JSON format.\n"
    )
