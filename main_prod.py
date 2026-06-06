"""
Production execution script for object placement optimization.

Same pipeline as main.py — reads input JSON, runs the full region-splitting +
greedy placement optimization, and writes output JSON — but with all debugging
plots and visualizations stripped out.

Usage:
    python3 main_prod.py [-h] [options] [input.json] [output.json]

Run with --help to see all tunable parameters.
"""

import argparse
import json
import sys

from json_helper import load_problem_data
from main import _run_optimization_core


def parse_args():
    p = argparse.ArgumentParser(
        description="Optimize object placement (no plots).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", default="AnnotationCleaner_CurveLoops.json",
                   help="Input JSON file")
    p.add_argument("output", nargs="?", default="output.json",
                   help="Output JSON file")
    p.add_argument("--debug", action="store_true",
                   help="Save before/after visualization PNGs "
                        "(regions_before.png, regions_after.png, before.png, after.png).")

    # ---- Region splitting ----
    rg = p.add_argument_group("Region splitting")
    rg.add_argument("--no-regions", action="store_true",
                    help="Disable region splitting; treat the whole area as one region. "
                         "Avoids cross-region overlaps caused by per-region optimization.")
    rg.add_argument("--force-regions", action="store_true",
                    help="Force region splitting even when the auto-heuristic would skip it.")
    rg.add_argument("--pipe-buffer", type=float, default=0.5,
                    help="Buffer around pipes when splitting into regions.")
    rg.add_argument("--min-region-area", type=float, default=10.0,
                    help="Drop split regions smaller than this area.")
    rg.add_argument("--region-split-separation", type=float, default=0.001,
                    help="Object-to-pipe clearance applied during region splitting.")

    # ---- Pull-inside stage ----
    pl = p.add_argument_group("Pull movables inside region")
    pl.add_argument("--pull-min-margin", type=float, default=0.1,
                    help="Margin from region boundary when pulling objects inside.")

    # ---- Greedy optimizer ----
    op = p.add_argument_group("Greedy placement")
    op.add_argument("--min-separation", type=float, default=0.01,
                    help="Minimum gap between objects (and between object and fixed obstacles).")
    op.add_argument("--search-step", type=float, default=None,
                    help="Spiral/grid step size. Default: auto-tuned from object sizes.")
    op.add_argument("--max-search-radius", type=float, default=None,
                    help="Max distance an object may travel from its target. "
                         "Default: auto-tuned (median object size × 4, capped at 25).")

    return p.parse_args()


def main():
    args = parse_args()

    if args.no_regions and args.force_regions:
        print("error: --no-regions and --force-regions are mutually exclusive", file=sys.stderr)
        return False

    use_regions = None  # auto
    if args.no_regions:
        use_regions = False
    elif args.force_regions:
        use_regions = True

    print(f"Loading data from {args.input}...")
    movables, fixed_obstacles, placement_bounds = load_problem_data(args.input)

    result = _run_optimization_core(
        movables, fixed_obstacles, placement_bounds,
        use_regions=use_regions,
        pipe_buffer=args.pipe_buffer,
        min_region_area=args.min_region_area,
        region_split_separation=args.region_split_separation,
        pull_min_margin=args.pull_min_margin,
        min_separation=args.min_separation,
        search_step=args.search_step,
        max_search_radius=args.max_search_radius,
        debug=args.debug,
    )

    print(f"\nSaving output to {args.output}...")
    with open(args.output, "w") as f:
        json.dump(result["output_data"], f, indent=2)
    print(f"Saved {args.output}")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total time:          {result['total_time']:.2f}s")
    print(f"Average displacement: {result['avg_displacement']:.4f}")
    print(f"Final overlaps:       {result['num_overlaps']}")

    return result["num_overlaps"] == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
