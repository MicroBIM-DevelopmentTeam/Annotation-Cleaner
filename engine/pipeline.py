"""Placement and verification across the whole drawing."""

import time

import numpy as np
from shapely.geometry import box

from .greedy_optimizer import get_movable_polygon, greedy_optimize_region
from .grid_optimizer import grid_geometry, grid_optimize_region
from .json_helper import build_output_data
from .pipe_regions import pipe_regions
from .pipe_visibility import PipeVisibility
from .verification import verify_overlaps_shapely

DEFAULT_OPTIMIZER = "grid"
DEFAULT_MIN_SEPARATION = 0.01
PIPE_REGION_THRESHOLD = 7000


def run_optimization_core(
    movables,
    fixed_obstacles,
    placement_bounds,
    min_separation=DEFAULT_MIN_SEPARATION,
    search_step=None,
    max_search_radius=None,
    debug=False,
    optimizer=DEFAULT_OPTIMIZER,
    plot_prefix="",
    pipe_tolerance=4.0,
    workers=4,
):
    """Place labels with min_separation expressed as a fraction of the shorter unit side."""
    if optimizer not in ("greedy", "grid"):
        raise ValueError(f"Unknown optimizer: {optimizer}")

    if debug and movables:
        from utiles.plotting import plot_before

        plot_before(
            movables, fixed_obstacles, placement_bounds, plot_prefix=plot_prefix
        )

    start = time.perf_counter()
    (xmin, xmax), (ymin, ymax) = placement_bounds
    drawing = box(xmin, ymin, xmax, ymax)
    visibility = PipeVisibility(movables, fixed_obstacles)
    print(f"Loaded {len(movables)} movables and {len(fixed_obstacles)} fixed obstacles")
    print(
        f"Visibility from host: {visibility.host_count}, "
        f"from input origin: {len(movables) - visibility.host_count}"
    )
    print(f"Running {optimizer} placement...")

    if optimizer == "grid":
        regions = None
        total_objects = len(movables) + len(fixed_obstacles)
        if pipe_tolerance is not None and total_objects > PIPE_REGION_THRESHOLD:
            regions = pipe_regions(visibility.tree.geometries, pipe_tolerance)
        if regions is not None and movables and (len(regions.x) or len(regions.y)):
            regions.merge_tight(
                placement_bounds,
                [m["target"] for m in movables],
                np.array([np.ptp(m["verts"], axis=0) for m in movables]),
                visibility.outlines,
            )
        if debug and regions is not None and movables:
            from utiles.plotting import plot_regions

            before_plot = time.perf_counter()
            plot_regions(regions, movables, visibility, placement_bounds, plot_prefix)
            start += time.perf_counter() - before_plot
        result, original, unresolved = grid_optimize_region(
            movables,
            fixed_obstacles,
            drawing,
            min_separation,
            max_search_radius,
            visibility=visibility,
            regions=regions,
            workers=workers,
        )
    elif movables:
        _, _, gap = grid_geometry(movables, min_separation)
        dims = np.array([np.ptp(m["verts"], axis=0) for m in movables])
        if search_step is None:
            search_step = float(np.clip(dims.min() * 0.2, 0.05, 2.0))
        if max_search_radius is None:
            max_search_radius = float(np.clip(np.median(dims.max(axis=1)) * 4, 2, 25))
        result, original, _ = greedy_optimize_region(
            movables,
            fixed_obstacles,
            region_boundary=list(drawing.exterior.coords),
            min_separation=gap,
            search_step=search_step,
            max_search_radius=max_search_radius,
            visibility=visibility,
        )
        unresolved = set()
    else:
        result, original, unresolved = np.array([]), np.array([]), set()

    overlaps = verify_overlaps_shapely(result, movables, fixed_obstacles)
    for kind, first, second, _ in overlaps:
        unresolved.add(first)
        if kind == "mov-mov":
            unresolved.add(second)

    # Recheck every output, including unchanged labels and failed assignments.
    crossings = set()
    for i, (mov, pos) in enumerate(zip(movables, result.reshape(-1, 2))):
        polygon = get_movable_polygon(mov, pos)
        if polygon is None or polygon.is_empty or not drawing.covers(polygon):
            unresolved.add(i)
        if not visibility.visible(mov, pos)[0]:
            crossings.add(i)

    elapsed = time.perf_counter() - start
    distances = np.linalg.norm((result - original).reshape(-1, 2), axis=1)
    if debug and movables:
        from utiles.plotting import plot_after

        plot_after(
            result,
            original,
            movables,
            fixed_obstacles,
            placement_bounds,
            overlapping_indices=unresolved,
            plot_prefix=plot_prefix,
            elapsed=elapsed,
        )

    return {
        "output_data": build_output_data(result, movables, unresolved),
        "num_overlaps": len(overlaps),
        "num_pipe_crossings": len(crossings),
        "avg_displacement": float(distances.mean()) if len(distances) else 0.0,
        "total_time": elapsed,
    }
