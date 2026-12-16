import numpy as np
import pytest
import shapely as sh

from engine.grid_optimizer import CandidatePool, _regional_assign
from engine.pipe_regions import pipe_regions


def test_intersecting_pipe_bands_and_grouping():
    pipes = [sh.LineString([(0, y), (30, y)]) for y in (0, 2, 10)]
    pipes.extend(sh.LineString([(x, 0), (x, 30)]) for x in (0, 20))
    pipes.append(sh.LineString([(0, 0), (30, 30)]))
    regions = pipe_regions(pipes, 2)
    np.testing.assert_allclose(regions.y, [6])
    np.testing.assert_allclose(regions.x, [10])
    assert regions.indices([(2, 0), (2, 2), (15, 0), (5, 8), (15, 8)]).tolist() == [
        0,
        0,
        1,
        2,
        3,
    ]


@pytest.mark.parametrize("workers", [1, 2])
def test_competing_regions_repair_shared_position(workers):
    vertices = np.asarray(sh.box(-0.25, -0.25, 0.25, 0.25).exterior.coords)

    def pool(xs):
        return CandidatePool(
            np.column_stack([xs, np.zeros(len(xs))]),
            np.array(xs)[:, None],
            np.arange(len(xs), dtype=float),
            np.zeros(len(xs), dtype=bool),
            vertices,
        )

    pools = [pool([0]), pool([0, 1]), pool([5]), pool([6]), pool([7])]
    originals = sh.box(np.arange(5), -10, np.arange(5) + 0.5, -9)
    selected, kept = _regional_assign(
        pools,
        originals,
        np.zeros(5, bool),
        0.1,
        np.zeros(5, bool),
        np.arange(5),
        workers,
    )
    assert not kept
    assert {c.owner: c.position[0] for c in selected} == dict(
        enumerate([0, 1, 5, 6, 7])
    )


@pytest.mark.parametrize("fixed_count, split", [(2999, False), (3000, True)])
def test_combined_object_threshold(tmp_path, monkeypatch, fixed_count, split):
    from engine import pipeline
    from utiles import plotting

    monkeypatch.setattr(plotting, "plot_before", lambda *a, **kw: None)
    monkeypatch.setattr(plotting, "plot_after", lambda *a, **kw: None)
    optimize = pipeline.grid_optimize_region

    def check_regions(*args, **kwargs):
        assert (kwargs["regions"] is not None) == split
        return optimize(*args, **kwargs)

    monkeypatch.setattr(pipeline, "grid_optimize_region", check_regions)

    monkeypatch.chdir(tmp_path)
    mov = {
        "ElementId": 1,
        "SegmentIndex": 0,
        "ElementType": "Tag",
        "target": np.array([1.0, 1.0]),
        "origin_z": 0,
        "RotationAngle": 0,
        "verts": np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]]),
    }
    obstacle = {"center": np.array([2.5, 2.5]), "verts": mov["verts"]}
    pipeline.run_optimization_core(
        [mov], [obstacle] * fixed_count, ((0, 3), (0, 3)), debug=True, plot_prefix="demo_"
    )
    assert (tmp_path / "plots" / "demo_regions.png").exists() == split


def test_many_boundary_conflicts_keep_global_label_indices():
    # 65 independent pairs each request one cell in two separate regions.
    # Enough distant labels remain fixed to exercise recursive repair.
    vertices = np.asarray(sh.box(-0.25, -0.25, 0.25, 0.25).exterior.coords)
    pools = []
    for i in range(270):
        x = i - 1 if i < 130 and i % 2 else i
        pools.append(
            CandidatePool(
                np.array([[x, 0], [x + 1, 0]]),
                np.array([[x], [x + 1]]),
                np.array([0.0, 1.0]),
                np.zeros(2, bool),
                vertices,
            )
        )
    originals = sh.box(np.arange(270), -10, np.arange(270) + 0.5, -9)
    selected, kept = _regional_assign(
        pools,
        originals,
        np.zeros(270, bool),
        0.1,
        np.zeros(270, bool),
        np.arange(270) % 2,
        1,
    )
    assert not kept
    assert sorted(c.owner for c in selected) == list(range(270))
    assert sorted(c.position[0] for c in selected) == list(range(270))


def test_overloaded_region_merges_only_across_local_edge():
    from engine.pipe_regions import PipeRegions

    regions = PipeRegions(np.array([5.0]), np.array([5.0]))
    # A 16-unit label cannot fit in 10 free units. The right neighbor
    # has more spare space than the upper one.
    regions.merge_tight(
        ((0, 10), (0, 10)),
        [(1, 1), (1, 6)],
        np.array([[4, 4], [2, 2]]),
        [sh.box(0, 0, 3, 5)],
    )
    assert regions.indices([(1, 1), (6, 1), (1, 6), (6, 6)]).tolist() == [0, 0, 2, 3]
    edges = list(regions.boundaries(((0, 10), (0, 10))))
    assert [(5, 0), (5, 5)] not in edges
    assert [(5, 5), (5, 10)] in edges


def test_retry_reopens_neighbor_when_only_move_is_blocked():
    from engine.grid_optimizer import _retry_blocked

    vertices = np.asarray(sh.box(-0.25, -0.25, 0.25, 0.25).exterior.coords)

    def pool(xs):
        return CandidatePool(
            np.column_stack([xs, np.zeros(len(xs))]),
            np.array(xs)[:, None],
            np.arange(len(xs), dtype=float),
            np.zeros(len(xs), dtype=bool),
            vertices,
        )

    pools = [pool([0]), pool([0, 1]), pool([5])]
    originals = sh.box(np.arange(3), -10, np.arange(3) + 0.5, -9)
    initial = [pools[i].choices(i, 0, 1)[0] for i in (1, 2)]
    selected, kept = _retry_blocked(
        (initial, []), pools, originals, np.zeros(3, bool), 0.1, np.zeros(3, bool)
    )
    assert not kept
    assert {c.owner: c.position[0] for c in selected} == {0: 0, 1: 1, 2: 5}
