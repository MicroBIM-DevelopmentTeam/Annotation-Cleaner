"""
Polygon transformations and convex hulls for placement and plotting.
"""

import numpy as np
from scipy.spatial import ConvexHull


def translate_polygon(verts, center, rotation_angle):
    """
    Translate polygon vertices from local to world coordinates.

    Args:
        verts: Local vertices (N, 2) array
        center: Center position [x, y]
        rotation_angle: Rotation angle in radians

    Returns:
        World vertices as numpy array (N, 2)
    """
    verts = np.array(verts, dtype=float)
    center = np.array(center, dtype=float)

    if rotation_angle != 0:
        cos_r = np.cos(rotation_angle)
        sin_r = np.sin(rotation_angle)
        rot_matrix = np.array([[cos_r, -sin_r], [sin_r, cos_r]])
        verts = verts @ rot_matrix.T

    return verts + center


def get_convex_hull_vertices(verts, closed=False):
    """
    Get convex hull vertices in order.

    Args:
        verts: Vertices (N, 2) array
        closed: If True, append first vertex at end

    Returns:
        Hull vertices as numpy array
    """
    verts = np.array(verts, dtype=float)

    if len(verts) < 3:
        if closed:
            return np.vstack([verts, verts[0:1]])
        return verts

    try:
        hull = ConvexHull(verts)
        hull_verts = verts[hull.vertices]
    except:
        hull_verts = verts

    if closed:
        hull_verts = np.vstack([hull_verts, hull_verts[0:1]])

    return hull_verts


def unpack_xy(x):
    """
    Unpack flattened position array to (N, 2) array.

    Args:
        x: Flattened array [x0, y0, x1, y1, ...]

    Returns:
        (N, 2) array of positions
    """
    x = np.array(x, dtype=float)
    return x.reshape(-1, 2)
