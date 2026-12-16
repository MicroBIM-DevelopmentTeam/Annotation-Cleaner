"""Run annotation cleaning with optional debug plots."""

import argparse
import json
import math
import sys
from pathlib import Path

from engine.json_helper import load_problem_data
from engine.pipeline import (
    DEFAULT_MIN_SEPARATION,
    DEFAULT_OPTIMIZER,
    run_optimization_core,
)


def parse_args():
    p = argparse.ArgumentParser(
        description="Optimize object placement.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", default="AnnotationCleaner_CurveLoops.json",
                   help="Input JSON file")
    p.add_argument("--output", default="output.json",
                   help="Output JSON file")
    p.add_argument("--allow-overlaps", default=True, action="store_true",
                   help="Warn and exit successfully if overlaps remain after saving.")
    p.add_argument("--debug", action="store_true",
                   help="Save before/after and grid region visualization PNGs in plots/ "
                        "using the input filename as a prefix.")

    op = p.add_argument_group("Placement")
    op.add_argument("--optimizer", choices=("greedy", "grid"), default=DEFAULT_OPTIMIZER,
                    help="Choose greedy search or joint grid placement.")
    op.add_argument("--min-separation", type=float, default=DEFAULT_MIN_SEPARATION,
                    help="Minimum gap between labels and from fixed obstacles as a fraction "
                         "of the shorter grid unit side (0.05 means 5%%).")
    op.add_argument("--search-step", type=float, default=None,
                    help="Greedy search step. Grid mode derives cell sizes from the rotated outlines.")
    op.add_argument("--max-search-radius", type=float, default=None,
                    help="Max distance an object may travel from its target. "
                         "Grid mode can expand an automatic radius once, up to 25.")

    op.add_argument("--pipe-tolerance", type=float, default=4.0,
                    help="Group adjacent parallel pipes within this centerline distance in drawing units.")
    op.add_argument("--workers", type=int, default=4, help="Maximum parallel grid region processes.")
    op.add_argument("--no-pipe-regions", action="store_true", help="Solve the whole grid jointly.")

    args = p.parse_args()
    if not math.isfinite(args.pipe_tolerance) or args.pipe_tolerance < 0:
        p.error("--pipe-tolerance must be finite and nonnegative")
    if args.workers < 1:
        p.error("--workers must be positive")
    if args.optimizer == "grid" and args.search_step is not None:
        p.error("--search-step applies only to --optimizer greedy")
    if not math.isfinite(args.min_separation) or args.min_separation < 0:
        p.error("--min-separation must be a finite nonnegative fraction")
    if args.max_search_radius is not None and args.max_search_radius < 0:
        p.error("search radius must be nonnegative")
    return args


def main():
    args = parse_args()

    print(f"Loading data from {args.input}...")
    movables, fixed_obstacles, placement_bounds = load_problem_data(args.input)

    result = run_optimization_core(
        movables, fixed_obstacles, placement_bounds,
        optimizer=args.optimizer,
        min_separation=args.min_separation,
        search_step=args.search_step,
        max_search_radius=args.max_search_radius,
        debug=args.debug,
        pipe_tolerance=None if args.no_pipe_regions else args.pipe_tolerance,
        workers=args.workers,
        plot_prefix=f"{Path(args.input).stem}_",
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
    print(f"Pipe crossings:       {result['num_pipe_crossings']}")
    unresolved = sum(item["state"] == "not_solved" for item in result["output_data"])
    print(f"Unresolved labels:    {unresolved} / {len(result['output_data'])}")

    conflicts = result["num_overlaps"]
    if conflicts and args.allow_overlaps:
        print("Warning: unresolved overlaps remain. Review the saved output.", file=sys.stderr)
        return True
    return not conflicts


if __name__ == "__main__":
    from multiprocessing import freeze_support

    freeze_support()
    success = main()
    sys.exit(0 if success else 1)
