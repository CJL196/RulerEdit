"""Source-only correspondence checks for two descriptions of one edit."""

import copy

import numpy as np


def paired_rulers(geometry, primary, companion, coupling):
    """Return final MOVE/RESIZE geometry, rejecting independent/conflicting edits."""
    if set((primary["kind"], companion["kind"])) != {"move", "resize"}:
        raise ValueError("A dual plan requires one MOVE and one RESIZE ruler")
    if not isinstance(coupling, dict) or set(coupling) != {
        "type", "source_start", "source_end", "transport_resize", "description",
    }:
        raise ValueError("Dual rulers require an explicit source correspondence")
    if coupling["type"] not in ("final_extent", "translated_span"):
        raise ValueError("Unsupported ruler correspondence")
    if type(coupling["transport_resize"]) is not bool or not isinstance(coupling["description"], str) or not coupling["description"].strip():
        raise ValueError("Describe the fixed/moving endpoints and their correspondence")
    for key in ("R0", "R1"):
        if primary["ruler"]["controls"][key] != companion["ruler"]["controls"][key]:
            raise ValueError("Dual rulers must use the same R0/R1")
    result = {item["kind"]: copy.deepcopy(item["ruler"]) for item in (primary, companion)}
    move, resize = result["move"], result["resize"]
    source = []
    for key in ("source_start", "source_end"):
        point = geometry.lift(coupling[key])
        if point["xyz"] is None:
            raise ValueError("Correspondence endpoints require source center depth")
        source.append(np.asarray(point["xyz"]))
    start, end = source
    delta = np.asarray(move["direction"]) * move["length"]
    endpoints = np.asarray(resize["endpoints"])
    if coupling["transport_resize"]:
        if coupling["type"] != "translated_span":
            raise ValueError("Only a translated span ruler can move its anchor")
        endpoints = endpoints + delta
        resize.update(
            endpoints=endpoints.tolist(), midpoint=endpoints.mean(axis=0).tolist(),
            target_pixels=geometry.project(endpoints).tolist(),
            anchor_transport_camera=delta.tolist(),
        )
    if coupling["type"] == "final_extent":
        if np.linalg.norm(end - start) < 1e-8:
            raise ValueError("A final-extent correspondence needs a nonzero source span")
        expected = np.asarray([start, end + delta])
    else:
        expected = np.asarray([start + delta, end + delta])
    # A small numerical tolerance is not permission for two different target states.
    error = float(np.linalg.norm(endpoints - expected, axis=1).max())
    tolerance = max(1e-7, move["reference_length"] * .001)
    if error > tolerance:
        raise ValueError(
            f"MOVE/RESIZE conflict: endpoint error {error / move['reference_length']:.6f} d "
            "(maximum 0.001 d); derive the companion from the primary ruler"
        )
    result["consistency"] = {
        "type": coupling["type"], "endpoint_error_d": error / move["reference_length"],
        "tolerance_d": .001, "source_only": True, "description": coupling["description"],
    }
    return result
