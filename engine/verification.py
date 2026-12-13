from shapely.geometry import Polygon as ShapelyPolygon
from .polygon_utils import translate_polygon, get_convex_hull_vertices


def verify_overlaps_shapely(result, movables, fixed_obstacles):
    """
    Verify overlaps using Shapely (ground truth verification).
    Uses STRtree spatial indexing for O(n log n) instead of O(n²).
    """
    from shapely.strtree import STRtree
    pts = result.reshape(-1, 2)
    overlaps = []

    # Build movable polygons
    mov_polys = []
    for i, mov in enumerate(movables):
        verts = translate_polygon(mov["verts"], pts[i], mov.get("RotationAngle", 0.0))
        hull = get_convex_hull_vertices(verts, closed=False)
        try:
            poly = ShapelyPolygon(hull)
            if not poly.is_valid:
                poly = poly.buffer(0)
            mov_polys.append(poly)
        except:
            mov_polys.append(None)

    # Build fixed obstacle polygons
    fixed_polys = []      # (obs_dict, poly)
    fixed_polys_only = [] # just the polys for STRtree
    for obs in fixed_obstacles:
        if obs.get("center") is None:
            continue
        verts = translate_polygon(obs["verts"], obs["center"], obs.get("RotationAngle", 0.0))
        hull = get_convex_hull_vertices(verts, closed=False)
        try:
            poly = ShapelyPolygon(hull)
            if not poly.is_valid:
                poly = poly.buffer(0)
            fixed_polys.append((obs, poly))
            fixed_polys_only.append(poly)
        except:
            continue

    # --- mov-mov overlaps via STRtree ---
    valid_mov = [(i, p) for i, p in enumerate(mov_polys) if p is not None]
    if valid_mov:
        valid_indices, valid_polys = zip(*valid_mov)
        valid_indices = list(valid_indices)
        valid_polys = list(valid_polys)
        mov_tree = STRtree(valid_polys)
        # query returns (input_idx, tree_idx) pairs where bboxes overlap
        pairs_l, pairs_r = mov_tree.query(valid_polys, predicate="intersects")
        for k in range(len(pairs_l)):
            li, ri = int(pairs_l[k]), int(pairs_r[k])
            oi, oj = valid_indices[li], valid_indices[ri]
            if oi >= oj:
                continue  # deduplicate: only keep i < j
            ix = mov_polys[oi].intersection(mov_polys[oj])
            if hasattr(ix, 'area') and ix.area > 1e-6:
                overlaps.append(("mov-mov", oi, oj, ix.area))

    # --- mov-fix overlaps via STRtree ---
    if fixed_polys_only and valid_mov:
        fix_tree = STRtree(fixed_polys_only)
        pairs_l, pairs_r = fix_tree.query(valid_polys, predicate="intersects")
        for k in range(len(pairs_l)):
            mi = valid_indices[int(pairs_l[k])]
            fi = int(pairs_r[k])
            obs, obs_poly = fixed_polys[fi]
            ix = mov_polys[mi].intersection(obs_poly)
            if hasattr(ix, 'area') and ix.area > 1e-6:
                overlaps.append(("mov-fix", mi, obs.get("ElementId", "?"), ix.area))

    return overlaps
