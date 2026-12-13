import json

import numpy as np
import pytest

from engine.json_helper import load_problem_data
from engine.pipe_visibility import PipeVisibility
from engine.pipeline import run_optimization_core


def pipe(key, start, end):
    return {
        "ElementType": "Pipe",
        "ElementId": key,
        "RotationAngle": 0,
        "center": [0, 0],
        "verts": [[start, -1], [end, -1], [end, 2], [start, 2]],
    }


def tag(x, host=1):
    return {
        "ElementType": "Tag",
        "ElementId": 10,
        "SegmentIndex": -1,
        "target": np.array([x, 0.5]),
        "origin_z": 2,
        "HostElementId": host,
        "verts": [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]],
        "RotationAngle": 0,
    }


def place(labels, fixed, optimizer="grid", radius=6):
    return run_optimization_core(
        labels,
        fixed,
        ((0, 6), (0, 1)),
        min_separation=0,
        optimizer=optimizer,
        max_search_radius=radius,
        search_step=0.5,
    )


@pytest.mark.parametrize("optimizer", ["grid", "greedy"])
def test_clear_host_link_beats_nearby_crossing_even_if_target_itself_fits(optimizer):
    # Current location is physically valid, but its host is behind another pipe.
    run = place([tag(3.5)], [pipe(1, 0, 0.2), pipe(2, 2.7, 3)], optimizer)
    row = run["output_data"][0]
    assert run["num_pipe_crossings"] == 0
    assert row["state"] == "solved"
    assert 0.7 <= row["Origin"]["X"] <= 2.2


@pytest.mark.parametrize("optimizer", ["grid", "greedy"])
def test_nearest_crossing_is_allowed_if_no_visible_slot_fits(optimizer):
    # The wall leaves no room for a label between itself and the host.
    run = place([tag(2.8)], [pipe(1, 0, 0.2), pipe(2, 0.6, 2.95)], optimizer)
    assert run["num_overlaps"] == 0
    assert run["num_pipe_crossings"] == 1
    row = run["output_data"][0]
    assert row["state"] == "solved"
    assert row["Origin"]["X"] == pytest.approx(3.5)


def test_competition_for_last_visible_cell_uses_only_one_crossing():
    a, b = tag(1.5), tag(2.6)
    b["ElementId"] = 11
    run = place([b, a], [pipe(1, 0, 0.2), pipe(2, 2.7, 3)])
    assert [v["Origin"]["X"] for v in run["output_data"]] == [3.5, 1.5]
    assert run["num_pipe_crossings"] == 1
    assert run["num_overlaps"] == 0


@pytest.mark.parametrize("optimizer", ["grid", "greedy"])
@pytest.mark.parametrize("radius", [0, 0.1, 0.6])
def test_crossing_cannot_bypass_radius_or_obstacle(optimizer, radius):
    run = place([tag(2.8)], [pipe(1, 0, 0.2), pipe(2, 0.6, 2.95)], optimizer, radius)
    assert run["output_data"][0]["state"] == "not_solved"
    assert run["output_data"][0]["Origin"]["X"] == 2.8
    assert run["num_overlaps"] == 1


def test_host_exemption_and_fallback_for_unmatched_host():
    known, missing, null = tag(1.5), tag(1.5, 999), tag(1.5, None)
    visibility = PipeVisibility(
        [known, missing, null], [pipe(1, 0, 0.2), pipe(2, 2.7, 3)]
    )
    assert visibility.host_count == 1
    # Only the known host is exempt when a link goes through it.
    positions = [[-1, 0.5], [1.5, 0.5], [4, 0.5]]
    assert visibility.visible(known, positions).tolist() == [True, True, False]
    for mov in [missing, null]:
        assert visibility.visible(mov, positions).tolist() == [False, True, False]


def test_host_id_survives_json_round_trip(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            [
                {
                    "ElementType": "Tag",
                    "HostElementId": 123,
                    "ElementId": 2,
                    "SegmentIndex": 0,
                    "RotationAngle": 0,
                    "IsMovable": True,
                    "Origin": {"X": 0, "Y": 0, "Z": 0},
                    "Vertices": [{"X": x, "Y": y} for x, y in tag(0)["verts"]],
                }
            ]
        )
    )
    run = run_optimization_core(*load_problem_data(source))
    assert run["output_data"][0]["HostElementId"] == 123


def test_host_exemption_covers_all_segments_of_same_pipe():
    label = tag(1.5)
    visibility = PipeVisibility(
        [label], [pipe(1, 0, 0.2), pipe(1, 3.2, 3.3), pipe(2, 4.5, 4.8)]
    )
    assert visibility.visible(label, [[4, 0.5], [5, 0.5]]).tolist() == [True, False]
