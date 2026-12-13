from .plot_paths import plot_path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Patch
from .polygon_utils import translate_polygon, get_convex_hull_vertices


def plot_regions(regions_info, movables_per_region, fixed_per_region, placement_bounds,
                 filename="regions_plot.png"):
    """
    Plot regions with two panels:
    - Left: Region overview with colors and labels
    - Right: Movables colored by region
    """
    # Define distinct colors for regions
    region_colors = [
        '#FF6B6B',  # Red
        '#4ECDC4',  # Teal
        '#FFE66D',  # Yellow
        '#95E1D3',  # Mint
        '#DDA0DD',  # Plum
        '#87CEEB',  # Sky blue
        '#98D8C8',  # Sea green
        '#F7DC6F',  # Gold
        '#BB8FCE',  # Purple
        '#85C1E9',  # Light blue
    ]

    (xmin, xmax), (ymin, ymax) = placement_bounds

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

    # ===== LEFT PANEL: Region Overview =====
    ax1.set_aspect('equal')
    ax1.set_xlim(xmin - 5, xmax + 5)
    ax1.set_ylim(ymin - 5, ymax + 5)
    ax1.set_title(f"Region Splitting - Overview ({len(regions_info)} regions)", fontsize=14, fontweight='bold')
    ax1.set_xlabel("X")
    ax1.set_ylabel("Y")
    ax1.grid(True, alpha=0.3)

    # Fill background with light pink (areas outside regions)
    background = plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin,
                                 facecolor='#FFB6C1', alpha=0.3, zorder=0)
    ax1.add_patch(background)

    # Draw each region
    for i, region in enumerate(regions_info):
        color = region_colors[i % len(region_colors)]

        # Get region boundary
        if "shapely_polygon" in region:
            poly = region["shapely_polygon"]
            coords = list(poly.exterior.coords)
        else:
            coords = region["boundary"]

        # Draw region polygon
        polygon = MplPolygon(coords, alpha=0.4, facecolor=color,
                            edgecolor='orange', linewidth=2, zorder=1)
        ax1.add_patch(polygon)

        # Count pipes in this region
        n_pipes = sum(1 for obs in fixed_per_region[i] if obs.get("ElementType") == "Pipe")

        # Add label at centroid
        if "shapely_polygon" in region:
            centroid = region["shapely_polygon"].centroid
            cx, cy = centroid.x, centroid.y
        else:
            coords_arr = np.array(coords[:-1]) if len(coords) > 0 and coords[0] == coords[-1] else np.array(coords)
            if len(coords_arr) > 0:
                cx, cy = np.mean(coords_arr, axis=0)
            else:
                cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2

        n_mov = len(movables_per_region[i])
        n_fix = len(fixed_per_region[i])

        # Draw label box
        label_text = f"R{i}\n{n_mov} mov\n{n_fix} fix\n({n_pipes} pipes)"
        ax1.annotate(label_text, (cx, cy), fontsize=9, fontweight='bold',
                    ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor=color,
                             edgecolor='black', alpha=0.9))

    # Collect all unique pipes and fixed obstacles
    all_pipes_drawn = set()
    all_fixed_drawn = set()

    for fixed_list in fixed_per_region:
        for obs in fixed_list:
            if obs.get("center") is None:
                continue
            if obs.get("ElementType") == "Pipe":
                if obs["ElementId"] not in all_pipes_drawn:
                    all_pipes_drawn.add(obs["ElementId"])
                    verts = translate_polygon(obs["verts"], obs["center"], obs.get("RotationAngle", 0.0))
                    hull = get_convex_hull_vertices(verts, closed=True)
                    ax1.fill(hull[:, 0], hull[:, 1], color='orange', alpha=0.8, zorder=2)
                    ax1.plot(hull[:, 0], hull[:, 1], color='darkorange', linewidth=1, zorder=3)
            else:
                if obs["ElementId"] not in all_fixed_drawn:
                    all_fixed_drawn.add(obs["ElementId"])
                    verts = translate_polygon(obs["verts"], obs["center"], obs.get("RotationAngle", 0.0))
                    hull = get_convex_hull_vertices(verts, closed=True)
                    ax1.fill(hull[:, 0], hull[:, 1], color='gray', alpha=0.5, zorder=2)

    # ===== RIGHT PANEL: Movables Colored by Region =====
    ax2.set_aspect('equal')
    ax2.set_xlim(xmin - 5, xmax + 5)
    ax2.set_ylim(ymin - 5, ymax + 5)
    ax2.set_title("Movables Colored by Region", fontsize=14, fontweight='bold')
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.grid(True, alpha=0.3)

    # Draw pipes again on right panel
    for fixed_list in fixed_per_region:
        for obs in fixed_list:
            if obs.get("center") is None:
                continue
            if obs.get("ElementType") == "Pipe":
                verts = translate_polygon(obs["verts"], obs["center"], obs.get("RotationAngle", 0.0))
                hull = get_convex_hull_vertices(verts, closed=True)
                ax2.fill(hull[:, 0], hull[:, 1], color='orange', alpha=0.8, zorder=1)
                ax2.plot(hull[:, 0], hull[:, 1], color='darkorange', linewidth=1, zorder=2)
            else:
                verts = translate_polygon(obs["verts"], obs["center"], obs.get("RotationAngle", 0.0))
                hull = get_convex_hull_vertices(verts, closed=True)
                ax2.fill(hull[:, 0], hull[:, 1], color='gray', alpha=0.5, zorder=1)

    # Draw movables colored by region
    legend_handles = []
    for i, movables in enumerate(movables_per_region):
        color = region_colors[i % len(region_colors)]
        n_mov = len(movables)

        for mov in movables:
            target = mov["target"]
            verts = translate_polygon(mov["verts"], target, mov.get("RotationAngle", 0.0))
            hull = get_convex_hull_vertices(verts, closed=True)
            ax2.fill(hull[:, 0], hull[:, 1], color=color, alpha=0.7,
                    edgecolor='black', linewidth=0.5, zorder=3)

        # Add to legend
        legend_handles.append(Patch(facecolor=color, edgecolor='black',
                                   label=f'Region {i}: {n_mov} movables'))

    ax2.legend(handles=legend_handles, loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(plot_path(filename), dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {filename}")


def plot_regions_with_positions(regions_info, movables_per_region, fixed_per_region,
                                 positions, placement_bounds, filename="regions_plot.png"):
    """
    Plot regions with specific positions (not current movable targets).

    Args:
        positions: List of lists - positions[region_idx][mov_idx] = (x, y)
    """
    # Temporarily set positions
    saved = []
    for movables, region_positions in zip(movables_per_region, positions):
        region_saved = []
        for mov, pos in zip(movables, region_positions):
            region_saved.append(np.array(mov["target"]).copy())
            mov["target"] = np.array(pos).copy()
        saved.append(region_saved)

    # Plot
    plot_regions(regions_info, movables_per_region, fixed_per_region,
                placement_bounds, filename=filename)

    # Restore
    for movables, region_saved in zip(movables_per_region, saved):
        for mov, pos in zip(movables, region_saved):
            mov["target"] = pos
