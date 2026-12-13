"""Shared annotation placement pipeline."""

import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from shapely.geometry import Polygon as ShapelyPolygon

from .json_helper import build_output_data
from .region_simple import split_into_regions
from .greedy_optimizer import (
    greedy_optimize_with_regions,
    pull_movables_into_region,
    get_movable_polygon,
)
from .verification import verify_overlaps_shapely


def combine_region_results(all_results, all_x0s, movables_per_region, original_movables):
    """
    Combine optimization results from all regions back into a single result array.
    """
    n_total = len(original_movables)
    combined_result = np.zeros(n_total * 2)
    combined_x0 = np.zeros(n_total * 2)

    # Use (ElementId, SegmentIndex) as composite key to handle elements with same ElementId
    element_to_idx = {(m["ElementId"], m["SegmentIndex"]): i for i, m in enumerate(original_movables)}

    for result, x0, movables in zip(all_results, all_x0s, movables_per_region):
        for local_idx, mov in enumerate(movables):
            original_idx = element_to_idx[(mov["ElementId"], mov["SegmentIndex"])]
            combined_result[original_idx * 2] = result[local_idx * 2]
            combined_result[original_idx * 2 + 1] = result[local_idx * 2 + 1]
            combined_x0[original_idx * 2] = x0[local_idx * 2]
            combined_x0[original_idx * 2 + 1] = x0[local_idx * 2 + 1]

    return combined_result, combined_x0, element_to_idx


def _pull_inside_regions(movables_per_region, regions_info, pull_min_margin):
    # ========== PRE-PROCESSING ==========
    print("\n" + "=" * 80)
    print("STAGE 1.5: Pull movables fully inside their assigned regions")
    print("=" * 80)

    total_adjusted = 0

    def pull_region(args):
        region_idx, movs, region_info = args
        if len(movs) == 0 or region_info.get("shapely_polygon") is None:
            return region_idx, 0
        adjusted = pull_movables_into_region(movs, region_info["shapely_polygon"], min_margin=pull_min_margin)
        return region_idx, adjusted

    with ThreadPoolExecutor() as executor:
        futures = {
            executor.submit(pull_region, (i, movs, ri)): i
            for i, (movs, ri) in enumerate(zip(movables_per_region, regions_info))
        }
        for future in as_completed(futures):
            region_idx, adjusted = future.result()
            if adjusted > 0:
                print(f"  Region {region_idx}: Pulled {adjusted} movables inside")
                total_adjusted += adjusted

    if total_adjusted > 0:
        print(f"  Total: {total_adjusted} movables adjusted")
    else:
        print("  All movables already inside their regions")


def run_optimization_core(
    movables, fixed_obstacles, placement_bounds,
    use_regions=None,
    pipe_buffer=0.5,
    min_region_area=10.0,
    region_split_separation=0.001,
    pull_min_margin=0.1,
    min_separation=0.01,
    search_step=None,
    max_search_radius=None,
    debug=False,
):
    """Optimize annotations loaded from the input file.

    Args:
        movables, fixed_obstacles, placement_bounds: from load_problem_data
        use_regions: None=auto (split if pipes>0 and movables>15),
                     True=force splitting, False=skip splitting and pulling
        pipe_buffer: buffer around pipes used to separate regions (split stage)
        min_region_area: drop split regions smaller than this
        region_split_separation: object-to-pipe clearance at split stage
        pull_min_margin: margin from region boundary in pull-inside stage
        min_separation: object-to-object & object-to-fixed clearance at optimize stage
        search_step: spiral/grid step (None = auto-tune from object sizes)
        max_search_radius: max distance an object may travel (None = auto-tune)
        debug: when True, save before/after visualization PNGs
               (regions_before.png, regions_after.png, before.png, after.png)
    """
    # Keep original target positions for the "before" plot
    # before pull/optimize mutates them.
    if debug:
        debug_original_targets = [np.array(m["target"]).copy() for m in movables]
    print(f"Loaded {len(movables)} movables and {len(fixed_obstacles)} fixed obstacles")
    print(f"Placement bounds: X={placement_bounds[0]}, Y={placement_bounds[1]}")

    n_pipes = sum(1 for obs in fixed_obstacles if obs.get("ElementType") == "Pipe")
    print(f"Pipes: {n_pipes}")

    total_start_time = time.time()

    # ========== SPLIT INTO REGIONS ==========
    print("\n" + "=" * 80)
    print("STAGE 1: Prepare placement regions")
    print("=" * 80)

    start_time = time.time()
    # Only an explicit opt-out disables pulling.
    pull_inside = use_regions is not False
    if use_regions is None:
        use_regions = n_pipes > 0 and len(movables) > 15

    if use_regions:
        fixed_per_region, movables_per_region, regions_info = split_into_regions(
            movables, fixed_obstacles, placement_bounds,
            pipe_buffer=pipe_buffer,
            min_region_area=min_region_area,
            min_separation=region_split_separation,
        )
        if len(regions_info) <= 1:
            print("Found fewer than two regions, falling back to single-region mode")
            use_regions = False
    else:
        print("Region splitting disabled — treating whole area as a single region")

    if not use_regions:
        all_fixed_single = [obs for obs in fixed_obstacles if obs.get("center") is not None]
        (xmin, xmax), (ymin, ymax) = placement_bounds
        single_boundary = [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax), (xmin, ymin)]
        single_poly = ShapelyPolygon(single_boundary)
        regions_info = [{"index": 0, "boundary": single_boundary, "area": single_poly.area, "shapely_polygon": single_poly}]
        movables_per_region = [movables]
        fixed_per_region = [all_fixed_single]

    split_time = time.time() - start_time
    print(f"\nRegion setup completed in {split_time:.2f} seconds")
    print(f"Created {len(regions_info)} regions:")

    total_movables = 0
    total_fixed = 0
    for i, r in enumerate(regions_info):
        n_mov = len(movables_per_region[i])
        n_fix = len(fixed_per_region[i])
        n_pipes_region = sum(1 for obs in fixed_per_region[i] if obs.get("ElementType") == "Pipe")
        total_movables += n_mov
        total_fixed += n_fix
        print(f"  Region {i}: area={r['area']:.2f}, movables={n_mov}, fixed={n_fix}, pipes={n_pipes_region}")
    print(f"Total: {total_movables} movables, {total_fixed} fixed obstacle assignments")

    if pull_inside:
        _pull_inside_regions(movables_per_region, regions_info, pull_min_margin)

    # ========== AUTO-TUNE ==========
    _obj_dims = []
    for mov in movables:
        verts = np.array(mov["verts"])
        w = float(verts[:, 0].max() - verts[:, 0].min())
        h = float(verts[:, 1].max() - verts[:, 1].min())
        _obj_dims.append((w, h))

    _min_dims = [min(w, h) for w, h in _obj_dims]
    _max_dims = [max(w, h) for w, h in _obj_dims]
    if search_step is None:
        search_step = float(np.clip(np.min(_min_dims) * 0.2, 0.05, 2.0))
    if max_search_radius is None:
        # Use median (not max) so one large object doesn't inflate the radius for everyone.
        max_search_radius = float(np.clip(np.median(_max_dims) * 4.0, 2.0, 25.0))

    print(f"\nAuto-tuned parameters from {len(_obj_dims)} objects:\n"
          f"  obj smallest dim: min={min(_min_dims):.3f}, median={np.median(_min_dims):.3f}, max={max(_min_dims):.3f}\n"
          f"  obj largest dim:  min={min(_max_dims):.3f}, median={np.median(_max_dims):.3f}, max={max(_max_dims):.3f}\n"
          f"  → search_step={search_step:.3f}, max_search_radius={max_search_radius:.2f}, min_separation={min_separation}")

    # ========== OPTIMIZE ==========
    print("\n" + "=" * 80)
    print("STAGE 2: Greedy placement optimization")
    print("=" * 80)

    start_time = time.time()
    all_results, all_x0s = greedy_optimize_with_regions(
        movables_per_region, fixed_per_region, regions_info,
        min_separation=min_separation, search_step=search_step, max_search_radius=max_search_radius,
    )
    opt_time = time.time() - start_time
    print(f"\nGreedy optimization completed in {opt_time:.2f} seconds ({opt_time/60:.2f} minutes)")

    # ========== COMBINE RESULTS ==========
    print("\n" + "=" * 80)
    print("STAGE 3: Combining and verifying results")
    print("=" * 80)

    combined_result, combined_x0, element_to_idx = combine_region_results(all_results, all_x0s, movables_per_region, movables)

    all_fixed = [obs for obs in fixed_obstacles if obs.get("center") is not None]

    # ========== VERIFICATION ==========
    print("\nVerifying results...")
    shapely_overlaps = verify_overlaps_shapely(combined_result, movables, all_fixed)
    print(f"Shapely-based overlap check: {len(shapely_overlaps)} overlaps")

    # ========== METRICS ==========
    displacement_metric = np.linalg.norm((combined_result - combined_x0).reshape(-1, 2), axis=1).mean()

    overlapping_indices = set()
    for ov in shapely_overlaps:
        ov_type, idx1, idx2, area = ov
        overlapping_indices.add(idx1)
        if ov_type == "mov-mov":
            overlapping_indices.add(idx2)

    # Also mark movables whose final polygon extends outside their assigned region
    # as not_solved — these are objects the optimizer couldn't place inside.
    outside_region_count = 0
    for region_idx, region_movables in enumerate(movables_per_region):
        region_poly = regions_info[region_idx].get("shapely_polygon")
        if region_poly is None:
            continue
        for mov in region_movables:
            orig_idx = element_to_idx[(mov["ElementId"], mov["SegmentIndex"])]
            pos = combined_result[orig_idx * 2: orig_idx * 2 + 2]
            mp = get_movable_polygon(mov, pos)
            if mp is None or not region_poly.contains(mp):
                if orig_idx not in overlapping_indices:
                    outside_region_count += 1
                overlapping_indices.add(orig_idx)
    if outside_region_count > 0:
        print(f"  {outside_region_count} additional movables outside their region — marked not_solved")

    total_time = time.time() - total_start_time

    # Build output data
    output_data = build_output_data(combined_result, movables, overlapping_indices)

    # ========== DEBUG VISUALIZATIONS ==========
    if debug:
        from .plotting import plot_result
        from .region_plots import plot_regions_with_positions

        print("\nGenerating debug visualizations...")
        # Build per-region original-position lists for "before" plot
        debug_original_positions = []
        for region_movables in movables_per_region:
            region_pos = []
            for mov in region_movables:
                oi = element_to_idx[(mov["ElementId"], mov["SegmentIndex"])]
                region_pos.append(debug_original_targets[oi])
            debug_original_positions.append(region_pos)

        plot_regions_with_positions(
            regions_info, movables_per_region, fixed_per_region,
            debug_original_positions, placement_bounds,
            filename="regions_before.png",
        )

        # Per-region final positions for "after" plot
        debug_final_positions = []
        for region_movables in movables_per_region:
            region_pos = []
            for mov in region_movables:
                oi = element_to_idx[(mov["ElementId"], mov["SegmentIndex"])]
                region_pos.append(combined_result[oi * 2: oi * 2 + 2])
            debug_final_positions.append(region_pos)

        plot_regions_with_positions(
            regions_info, movables_per_region, fixed_per_region,
            debug_final_positions, placement_bounds,
            filename="regions_after.png",
        )

        plot_result(
            combined_result, np.asarray(debug_original_targets).ravel(), movables,
            fixed_obstacles,
            placement_bounds,
            overlapping_indices=overlapping_indices,
        )
        print("Debug PNGs saved in plots/ regions_before.png, regions_after.png, before.png, after.png")

    print(f"\nTotal time: {total_time:.2f}s")
    print(f"Average displacement: {displacement_metric:.4f}")
    print(f"Final overlaps: {len(shapely_overlaps)}")

    return {
        "output_data": output_data,
        "num_overlaps": len(shapely_overlaps),
        "avg_displacement": float(displacement_metric),
        "total_time": float(total_time),
    }
