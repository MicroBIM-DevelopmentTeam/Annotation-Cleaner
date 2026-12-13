import numpy as np

from engine.greedy_optimizer import greedy_optimize_region
from engine.verification import verify_overlaps_shapely


def test_greedy_basic():
    """Test greedy placement with a simple scenario."""

    # Create a region
    region_boundary = [(0, 0), (50, 0), (50, 50), (0, 50), (0, 0)]

    # Create some fixed obstacles
    fixed_obstacles = [
        {
            "ElementId": "fixed_1",
            "center": [25, 25],
            "verts": [[-5, -5], [5, -5], [5, 5], [-5, 5]],
            "RotationAngle": 0.0,
        },
    ]

    # Create movables - some overlapping with each other and the fixed obstacle
    movables = [
        {
            "ElementId": "mov_0",
            "target": np.array([24, 24]),
            "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "RotationAngle": 0.0,
        },
        {
            "ElementId": "mov_1",
            "target": np.array([26, 26]),
            "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "RotationAngle": 0.0,
        },
        {
            "ElementId": "mov_2",
            "target": np.array([25, 25]),
            "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "RotationAngle": 0.0,
        },
        {
            "ElementId": "mov_3",
            "target": np.array([10, 10]),
            "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "RotationAngle": 0.0,
        },
        {
            "ElementId": "mov_4",
            "target": np.array([10, 10]),
            "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "RotationAngle": 0.0,
        },  # Same as mov_3!
    ]

    result, _, _ = greedy_optimize_region(
        movables,
        fixed_obstacles,
        region_boundary=region_boundary,
        region_index=0,
        min_separation=0.5,
        search_step=0.5,
        max_search_radius=30.0,
    )
    assert not verify_overlaps_shapely(result, movables, fixed_obstacles)


def test_greedy_crowded():
    """Test greedy placement in a crowded region."""

    # Small region
    region_boundary = [(0, 0), (30, 0), (30, 30), (0, 30), (0, 0)]

    # Pipe through the middle
    fixed_obstacles = [
        {
            "ElementId": "pipe_h",
            "ElementType": "Pipe",
            "center": [15, 15],
            "verts": [[-15, -1], [15, -1], [15, 1], [-15, 1]],
            "RotationAngle": 0.0,
        },
    ]

    # Many movables, all targeting positions near the pipe
    movables = []
    for i in range(10):
        movables.append(
            {
                "ElementId": f"mov_{i}",
                "target": np.array([5 + i * 2, 15]),  # All along the pipe!
                "verts": [[-1.5, -1.5], [1.5, -1.5], [1.5, 1.5], [-1.5, 1.5]],
                "RotationAngle": 0.0,
            }
        )

    result, _, _ = greedy_optimize_region(
        movables,
        fixed_obstacles,
        region_boundary=region_boundary,
        region_index=0,
        min_separation=0.5,
        search_step=0.5,
        max_search_radius=20.0,
    )
    assert not verify_overlaps_shapely(result, movables, fixed_obstacles)


def test_greedy_clustered():
    """Test clustered targets inside a large obstacle."""

    region_boundary = [(0, 0), (40, 0), (40, 40), (0, 40), (0, 0)]

    fixed_obstacles = [
        {
            "ElementId": "obs_1",
            "center": [20, 20],
            "verts": [[-8, -8], [8, -8], [8, 8], [-8, 8]],
            "RotationAngle": 0.0,
        },
    ]

    rng = np.random.default_rng(42)
    # Movables clustered at center (all overlapping)
    movables = []
    for i in range(8):
        movables.append(
            {
                "ElementId": f"mov_{i}",
                "target": np.array(
                    [20 + rng.standard_normal(), 20 + rng.standard_normal()]
                ),
                "verts": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
                "RotationAngle": 0.0,
            }
        )

    result, _, _ = greedy_optimize_region(
        movables,
        fixed_obstacles,
        region_boundary=region_boundary,
        region_index=0,
        min_separation=0.5,
        search_step=1.0,
    )
    assert not verify_overlaps_shapely(result, movables, fixed_obstacles)
