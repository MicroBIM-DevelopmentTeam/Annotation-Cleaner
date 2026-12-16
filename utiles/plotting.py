"""
Plotting functions for visualizing optimization results.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from engine.polygon_utils import get_convex_hull_vertices, translate_polygon, unpack_xy

from .plot_paths import plot_path


def plot_before(movables, fixed_obstacles, placement_bounds, plot_prefix=""):
    """Save the input drawing before placement begins."""
    fig1, ax1 = plt.subplots(1, 1, figsize=(10, 8))
    ax1.set_aspect("equal")
    ax1.set_xlim(placement_bounds[0])
    ax1.set_ylim(placement_bounds[1])
    ax1.grid(True, alpha=0.3)
    ax1.set_title("Before Optimization", fontsize=14, fontweight="bold")

    # plot fixed obstacles
    for idx, obs in enumerate(fixed_obstacles):
        if obs.get("center") is None:
            continue
        poly = translate_polygon(obs["verts"], obs["center"], obs["RotationAngle"])
        poly_hull = get_convex_hull_vertices(poly, closed=True)
        polygon_patch = Polygon(
            poly_hull[:-1],
            closed=True,
            facecolor="red",
            alpha=0.3,
            edgecolor="darkred",
            linewidth=0.5,
            label="Fixed Obstacles" if idx == 0 else "",
        )
        ax1.add_patch(polygon_patch)
        if obs.get("ElementType") == "Pipe":
            ax1.plot(poly_hull[:, 0], poly_hull[:, 1], "yellow", linewidth=0.25)
        else:
            ax1.plot(poly_hull[:, 0], poly_hull[:, 1], "darkred", linewidth=0.25)

    # plot movables at INITIAL positions
    for i, movable in enumerate(movables):
        p = movable["target"]
        poly = translate_polygon(movable["verts"], p, movable["RotationAngle"])
        poly_hull = get_convex_hull_vertices(poly, closed=True)
        polygon_patch = Polygon(
            poly_hull[:-1],
            closed=True,
            facecolor="blue",
            alpha=0.4,
            edgecolor="darkblue",
            linewidth=0.5,
            label="Movable Objects" if i == 0 else "",
        )
        ax1.add_patch(polygon_patch)
        ax1.plot(poly_hull[:, 0], poly_hull[:, 1], "darkblue", linewidth=0.25)

        t = p
        hull_verts_calc = get_convex_hull_vertices(poly, closed=False)
        if len(hull_verts_calc) > 0:
            centroid = np.mean(hull_verts_calc, axis=0)
        else:
            centroid = p
        ax1.plot(
            t[0], t[1], "g*", markersize=1, label="Target Points" if i == 0 else ""
        )
        ax1.plot(
            [centroid[0], t[0]], [centroid[1], t[1]], "g--", alpha=0.5, linewidth=0.25
        )

    ax1.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(plot_path(f"{plot_prefix}before.png"), dpi=600, bbox_inches="tight")
    plt.close(fig1)
    print(f"Saved {plot_prefix}before.png")


def plot_after(
    xvec, xvec_initial, movables, fixed_obstacles, placement_bounds,
    overlapping_indices=None, plot_prefix="", elapsed=None,
):
    """Save the optimized drawing and its summary."""
    pts = unpack_xy(xvec)
    pts_initial = unpack_xy(xvec_initial)
    fig2, ax2 = plt.subplots(1, 1, figsize=(10, 8))
    ax2.set_aspect("equal")
    ax2.set_xlim(placement_bounds[0])
    ax2.set_ylim(placement_bounds[1])
    ax2.grid(True, alpha=0.3)
    solved = len(movables) - len(overlapping_indices if overlapping_indices is not None else ())
    summary = f"Total movables {len(movables):,}    |    Solved {solved:,}"
    if elapsed is not None:
        summary = f"Execution time {elapsed:.2f} s    |    {summary}"
    ax2.set_title("After Optimization", fontsize=14, fontweight="bold", pad=26)
    ax2.text(0.5, 1, summary, transform=ax2.transAxes, ha="center", va="bottom",
             fontsize=10, color="#334155")

    # plot fixed obstacles (same as before)
    for idx, obs in enumerate(fixed_obstacles):
        if obs.get("center") is None:
            continue
        poly = translate_polygon(obs["verts"], obs["center"], obs["RotationAngle"])
        poly_hull = get_convex_hull_vertices(poly, closed=True)
        polygon_patch = Polygon(
            poly_hull[:-1],
            closed=True,
            facecolor="red",
            alpha=0.3,
            edgecolor="darkred",
            linewidth=0.5,
            label="Fixed Obstacles" if idx == 0 else "",
        )
        ax2.add_patch(polygon_patch)
        if obs.get("ElementType") == "Pipe":
            ax2.plot(poly_hull[:, 0], poly_hull[:, 1], "yellow", linewidth=0.25)
        else:
            ax2.plot(poly_hull[:, 0], poly_hull[:, 1], "darkred", linewidth=0.25)

    # plot movables at OPTIMIZED positions
    solved_labeled = False
    not_solved_labeled = False
    for i, p in enumerate(pts):
        poly = translate_polygon(movables[i]["verts"], p, movables[i]["RotationAngle"])
        poly_hull = get_convex_hull_vertices(poly, closed=True)
        is_overlapping = overlapping_indices is not None and i in overlapping_indices
        if is_overlapping:
            facecolor, edgecolor = "red", "darkred"
            label = "Not Solved" if not not_solved_labeled else ""
            not_solved_labeled = True
        else:
            facecolor, edgecolor = "blue", "darkblue"
            label = "Solved" if not solved_labeled else ""
            solved_labeled = True
        polygon_patch = Polygon(
            poly_hull[:-1],
            closed=True,
            facecolor=facecolor,
            alpha=0.4,
            edgecolor=edgecolor,
            linewidth=0.5,
            label=label,
        )
        ax2.add_patch(polygon_patch)
        ax2.plot(poly_hull[:, 0], poly_hull[:, 1], edgecolor, linewidth=0.25)

        # Show ORIGINAL target point (where the object wanted to be)
        # This shows the displacement from original target to final position
        t = pts_initial[i]  # Original target position
        hull_verts_calc = get_convex_hull_vertices(poly, closed=False)
        if len(hull_verts_calc) > 0:
            centroid = np.mean(hull_verts_calc, axis=0)
        else:
            centroid = p
        ax2.plot(
            t[0], t[1], "g*", markersize=1, label="Original Targets" if i == 0 else ""
        )
        ax2.plot(
            [centroid[0], t[0]], [centroid[1], t[1]], "g--", alpha=0.5, linewidth=0.25
        )

    ax2.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(plot_path(f"{plot_prefix}after.png"), dpi=600, bbox_inches="tight")
    plt.close(fig2)
    print(f"Saved {plot_prefix}after.png")


def plot_regions(regions, movables, visibility, placement_bounds, plot_prefix=""):
    """Show pipe midlines, input label groups and the cuts used for placement."""
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_aspect("equal")
    ax.set_xlim(*placement_bounds[0])
    ax.set_ylim(*placement_bounds[1])
    ax.set_facecolor("#f7f9fc")
    ids = regions.indices([m["target"] for m in movables])
    row, col = np.divmod(ids, len(regions.x) + 1)
    palette = np.array(
        ["#185f95", "#228477", "#985a92", "#5269b1", "#977227", "#35734f"]
    )
    colors = palette[(row * 3 + col) % len(palette)]
    outlines = [
        translate_polygon(m["verts"], m["target"], m["RotationAngle"]) for m in movables
    ]
    ax.add_collection(
        PolyCollection(outlines, facecolors=colors, alpha=0.72, linewidths=0)
    )
    pipes = [
        np.asarray(g.exterior.coords if g.geom_type == "Polygon" else g.coords)
        for g in visibility.tree.geometries
    ]
    ax.add_collection(LineCollection(pipes, colors="#dc6a20", linewidths=0.9))
    ax.add_collection(
        LineCollection(
            list(regions.boundaries(placement_bounds)),
            colors="#263849",
            linewidths=0.55,
            linestyles="--",
        )
    )
    ax.set_title(
        f"Pipe regions   |   {len(np.unique(ids)):,} occupied regions   ·   {len(ids):,} labels",
        loc="left",
        pad=16,
    )
    ax.legend(
        handles=[
            Line2D([], [], color="#dc6a20", label="Pipe"),
            Line2D([], [], color="#263849", linestyle="--", label="Region boundary"),
            Patch(color=palette[0], label="Labels colored by region"),
        ],
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.065),
        frameon=False,
    )
    fig.savefig(plot_path(f"{plot_prefix}regions.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {plot_prefix}regions.png")
