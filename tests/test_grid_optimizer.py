import json
from pathlib import Path

import numpy as np
import pytest
import shapely as sh

from engine.grid_optimizer import Grid, grid_optimize_region
from engine.json_helper import load_problem_data
from engine.pipeline import run_optimization_core


def label(key, xy, width=1, height=1, rotation=0):
    return {
        "ElementId": key,
        "SegmentIndex": 0,
        "target": np.asarray(xy, dtype=float),
        "RotationAngle": rotation,
        "verts": np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        * [width / 2, height / 2],
    }


def test_rectangular_grid_has_equal_partial_edges_and_clearance():
    grid = Grid.centered((0, 0, 11, 6.8), (2, 1), 0)
    assert tuple(grid.shape) == (5, 6)
    np.testing.assert_allclose(grid.corner, [0.5, 0.4])
    grid = Grid.centered((0, 0, 6.4, 1), (2, 1), 0.2)
    positions, _ = grid.candidates(sh.box(-1, -0.5, 1, 0.5), np.zeros(2), 0.2, 10)
    np.testing.assert_allclose(positions, [[1, 0.5], [3.2, 0.5], [5.4, 0.5]])


@pytest.mark.parametrize("scale", [0.1, 1, 10])
def test_relative_clearance_scales_with_shorter_grid_side(scale):
    # Two 4 x 2 labels must occupy adjacent cells with a 5% gap of 0.1.
    labels = [
        label(i, (4 * scale, 0), width=4 * scale, height=2 * scale) for i in (1, 2)
    ]
    result, _, missing = grid_optimize_region(
        labels, [], sh.box(0, 0, 8.1 * scale, 2 * scale), 0.05, radius=5 * scale
    )
    assert not missing
    np.testing.assert_allclose(sorted(result[::2] / scale), [2, 6.1])


@pytest.mark.parametrize("optimizer", ["grid", "greedy"])
def test_relative_clearance_from_fixed_geometry(optimizer):
    # A 0.075 gap is enough at 2% of 2 units but too small at 5%.
    mov = label(1, (4.075, 2), width=4, height=2)
    mov.update(origin_z=0, ElementType="Tag")
    fixed = dict(label(2, (1, 2), width=2, height=2), center=[1, 2])
    for fraction, should_move in [(0.02, False), (0.05, True)]:
        run = run_optimization_core(
            [mov],
            [fixed],
            ((0, 12), (0, 4)),
            min_separation=fraction,
            optimizer=optimizer,
            search_step=0.5,
            max_search_radius=6,
        )
        placed = run["output_data"][0]
        assert placed["state"] == "solved"
        x = placed["Origin"]["X"]
        assert (x > 4.075) == should_move
        assert x - 4 >= fraction * 2 - 1e-9


def test_masks_reserve_multiple_units_and_skip_empty_rotated_corners():
    grid = Grid.centered((0, 0, 3, 3), (1, 1), 0)
    _, cells = grid.candidates(sh.box(-1, -1, 1, 1), np.ones(2), 0, 5)
    assert cells.shape == (4, 4)
    diagonal = sh.Polygon([(-1.45, -1.35), (-1.35, -1.45), (1.45, 1.35), (1.35, 1.45)])
    _, cells = grid.candidates(diagonal, np.ones(2), 0, 5)
    assert set(cells[0]) == {0, 1, 3, 4, 5, 7, 8}


def test_preserve_valid_off_grid_origins():
    movables = [label(1, (1.3, 1.7)), label(2, (2.6, 1.7))]
    result, original, missing = grid_optimize_region(
        movables, [], sh.box(0, 0, 5, 5), 0.2
    )
    assert not missing
    np.testing.assert_array_equal(result, original)


def test_global_assignment_leaves_the_only_reachable_cell_for_constrained_label():
    # Both targets cross the bottom edge. Label 1 can take either spot.
    movables = [label(1, (0.9, 0.4)), label(2, (0.2, 0.4))]
    result, _, missing = grid_optimize_region(
        movables, [], sh.box(0, 0, 2, 1), 0, radius=0.8
    )
    assert not missing
    np.testing.assert_allclose(result, [1.5, 0.5, 0.5, 0.5])


def test_rotated_label_uses_actual_origin_and_protects_degenerate_text():
    mov = label(1, (2, 1), width=2, height=1, rotation=np.pi / 2)
    mov["verts"][:, 1] += 0.5
    line = label(2, (1.5, 1), width=0, height=2)
    result, _, missing = grid_optimize_region(
        [mov, line], [], sh.box(0, 0, 3.2, 2), 0.1
    )
    assert missing == {1}
    np.testing.assert_allclose(result[2:], line["target"])
    # Origin lies at the right edge, half a unit from the rotated center.
    assert np.isclose(result[0], 1.0) or np.isclose(result[0], 3.2)
    assert np.isclose(result[1], 1)


def test_shared_target_is_order_independent_with_real_gap():
    group = [label(k, (1.6, 0.5)) for k in [5, 1, 3]]
    a, _, missing = grid_optimize_region(group, [], sh.box(0, 0, 3.2, 1), 0.1)
    b, _, _ = grid_optimize_region(group[::-1], [], sh.box(0, 0, 3.2, 1), 0.1)
    assert not missing
    np.testing.assert_array_equal(a.reshape(-1, 2), b.reshape(-1, 2)[::-1])
    np.testing.assert_allclose(sorted(a[::2]), [0.5, 1.6, 2.7])


def test_infeasible_radius_preserves_failed_target_without_blocking_a_winner():
    labels = [label(1, (0.1, 0.5)), label(2, (1.5, 0.5))]
    result, original, missing = grid_optimize_region(
        labels, [], sh.box(0, 0, 2, 1), 0, radius=0.2
    )
    np.testing.assert_array_equal(result, original)
    assert missing == {0}


def test_sample4_placements_clear_all_geometry_and_preserve_rotation():
    path = Path(__file__).parent / "data" / "AnnotationCleaner_CurveLoops4.json"
    movables, fixed, bounds = load_problem_data(path)
    separation = 0.05
    run = run_optimization_core(
        movables, fixed, bounds, optimizer="grid", min_separation=separation
    )
    assert run["num_overlaps"] == 0
    out = run["output_data"]
    assert len(out) == 638
    assert sum(v["state"] == "solved" for v in out) == 633
    for mov, row in zip(movables, out):
        assert row["RotationAngle"] == mov["RotationAngle"]
        if row["state"] == "not_solved":
            np.testing.assert_array_equal(
                [row["Origin"]["X"], row["Origin"]["Y"]], mov["target"]
            )

    # Independently verify clearance, including the five zero-area line segments.
    items = out + [
        item for item in json.loads(path.read_text()) if not item["IsMovable"]
    ]
    shapes = [
        sh.MultiPoint([(p["X"], p["Y"]) for p in item["Vertices"]]).convex_hull
        for item in items
    ]
    # This fixture's unpadded grid unit is 2.012111... on both axes.
    gap = separation * 2.012111111111
    left, right = sh.STRtree(shapes).query(
        shapes[: len(out)], predicate="dwithin", distance=gap - 1e-8
    )
    assert all(i == j or out[i]["state"] == "not_solved" for i, j in zip(left, right))


def test_adaptive_limits_expand_blocker_and_leave_remote_label_capped(monkeypatch):
    import engine.grid_optimizer as grid

    vertices = np.asarray(sh.box(-0.2, -0.2, 0.2, 0.2).exterior.coords)

    def pool(cells):
        positions = np.column_stack((cells, np.zeros(len(cells))))
        return grid.CandidatePool(
            positions,
            cells[:, None],
            np.arange(len(cells), dtype=float),
            np.zeros(len(cells), dtype=bool),
            vertices,
        )

    pools = [pool(np.array([0])), pool(np.arange(130)), pool(np.arange(200, 340))]
    originals = sh.box(np.arange(3), -10, np.arange(3) + 0.5, -9)
    attempts = []

    def assign(choices, *args, allow_missing, **kwargs):
        if allow_missing:
            return [choices[1], choices[-1]], []
        attempts.append(np.bincount([c.owner for c in choices]).tolist())
        if len(attempts) == 4:
            return [choices[0], choices[2], choices[-1]], []
        return None

    monkeypatch.setattr(grid, "_assign", assign)
    grid._adaptive_assign(pools, originals, np.zeros(3, bool), 0, None)
    assert attempts == [[1, 30, 30], [1, 60, 30], [1, 120, 30], [1, 130, 140]]


def test_adaptive_assignment_finds_first_move_beyond_initial_limit():
    from engine.grid_optimizer import CandidatePool, _adaptive_assign

    # A stationary label blocks the first 30 positions of the moving label.
    vertices = np.asarray(sh.box(-0.25, -0.25, 0.25, 0.25).exterior.coords)
    positions = np.column_stack((np.arange(31), np.zeros(31)))
    pools = [
        CandidatePool(
            positions[:n],
            np.arange(n)[:, None],
            np.arange(n, dtype=float),
            np.zeros(n, dtype=bool),
            vertices,
        )
        for n in (31, 0)
    ]
    originals = np.array([sh.box(-5, -5, -4, -4), sh.box(-0.5, -1, 29.5, 1)])
    selected, kept = _adaptive_assign(
        pools, originals, np.array([False, True]), 0, None
    )
    assert list(kept) == [1]
    assert len(selected) == 1
    np.testing.assert_array_equal(selected[0].position, [30, 0])
