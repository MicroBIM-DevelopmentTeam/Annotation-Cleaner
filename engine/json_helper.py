"""
JSON helper functions for reading problem data and saving optimization results.
"""

import json
import numpy as np
from .polygon_utils import translate_polygon, unpack_xy


def load_problem_data(json_path):
    """
    Load movables and fixed obstacles from JSON file.

    Args:
        json_path: Path to the JSON file

    Returns:
        Tuple of (movables, fixed_obstacles, placement_bounds)
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    movables = []
    fixed_obstacles = []

    for item in data:
        origin = np.array([item["Origin"]["X"], item["Origin"]["Y"]])
        origin_z = item["Origin"]["Z"]
        verts_absolute = np.array([[v["X"], v["Y"]] for v in item["Vertices"]])
        # Absolute verts = rotate(local_verts, rotation) + origin.
        # Undo both to recover true local verts so downstream
        # translate_polygon(verts, pos, rotation) works correctly.
        verts_translated = verts_absolute - origin
        rotation = item["RotationAngle"]
        if rotation != 0:
            cos_r = np.cos(-rotation)
            sin_r = np.sin(-rotation)
            rot_inv = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
            verts_local = verts_translated @ rot_inv.T
        else:
            verts_local = verts_translated

        element = {
            "verts": verts_local,
            "ElementId": item["ElementId"],
            "RotationAngle": item["RotationAngle"],
            "ElementType": item["ElementType"],
            "SegmentIndex": item["SegmentIndex"]
        }

        if item.get("IsMovable"):
            if "HostElementId" in item:
                element["HostElementId"] = item["HostElementId"]
            element["target"] = origin
            element["origin_z"] = origin_z
            movables.append(element)
        else:
            element["center"] = origin
            element["ElementType"] = item["ElementType"]
            fixed_obstacles.append(element)

    # Compute placement bounds from the data
    all_coords = []
    for item in data:
        for v in item["Vertices"]:
            all_coords.append([v["X"], v["Y"]])

    all_coords = np.array(all_coords)
    x_min, y_min = all_coords.min(axis=0)
    x_max, y_max = all_coords.max(axis=0)

    # Add a modest margin (10% of the range on each side).
    x_range = x_max - x_min
    y_range = y_max - y_min
    margin_x = 0.1 * x_range
    margin_y = 0.1 * y_range

    placement_bounds = (
        (x_min - margin_x, x_max + margin_x),
        (y_min - margin_y, y_max + margin_y),
    )

    return movables, fixed_obstacles, placement_bounds


def build_output_data(xvec, movables, overlapping_indices=None):
    """
    Build the output data list (same structure as save_optimized_output but returns
    the list instead of writing to file).
    """
    pts = unpack_xy(xvec)
    output_data = []

    for i, p in enumerate(pts):
        movable = movables[i]
        verts_absolute = translate_polygon(
            movable["verts"], p, movable["RotationAngle"]
        )
        state = "not_solved" if (overlapping_indices is not None and i in overlapping_indices) else "solved"
        element = {
            "ElementId": movable["ElementId"],
            "IsMovable": True,
            "RotationAngle": movable["RotationAngle"],
            "Origin": {
                "X": float(p[0]),
                "Y": float(p[1]),
                "Z": float(movable["origin_z"]),
            },
            "Vertices": [
                {"X": float(v[0]), "Y": float(v[1])}
                for v in verts_absolute
            ],
            "ElementType": movable["ElementType"],
            "SegmentIndex": movable["SegmentIndex"],
            "state": state,
        }
        if "HostElementId" in movable:
            element["HostElementId"] = movable["HostElementId"]
        output_data.append(element)

    return output_data
