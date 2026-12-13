"""Straight-line host visibility in the drawing's XY plane."""

from collections import defaultdict

import numpy as np
import shapely as sh

from .polygon_utils import translate_polygon


class PipeVisibility:
    """Index pipe outlines once and keep one fixed anchor per input label."""

    def __init__(self, movables, fixed):
        hosts = defaultdict(list)
        pipes = []
        pipe_indices = defaultdict(list)
        self.outlines = []
        for item in fixed:
            if item.get("center") is None or not len(item["verts"]):
                continue
            vertices = translate_polygon(
                item["verts"], item["center"], item.get("RotationAngle", 0.0)
            )
            outline = sh.MultiPoint(vertices).convex_hull
            self.outlines.append(outline)
            key = item.get("ElementId")
            if key is not None:
                hosts[key].append(outline)
            if item.get("ElementType") == "Pipe":
                pipe_indices[key].append(len(pipes))
                pipes.append(outline)
        self.tree = sh.STRtree(pipes)
        self._anchors = {}
        self.host_count = 0
        for mov in movables:
            target = sh.Point(mov["target"])
            key = mov.get("HostElementId")
            if key in hosts:
                # No explicit leader attachment is exported. Anchor at the
                # point on the host closest to the original annotation origin.
                host = min(hosts[key], key=lambda g: (g.distance(target), g.bounds))
                anchor = sh.shortest_line(host, target).coords[0]
                ignore = pipe_indices.get(key, ())
                self.host_count += 1
            else:
                anchor = target.coords[0]
                # With no host, allow the origin to exit a pipe it starts inside.
                ignore = self.tree.query(target, predicate="within")
            self._anchors[id(mov)] = (anchor, ignore)

    def visible(self, mov, positions):
        """Test candidate origins, exempting the host only from the line test."""
        positions = np.asarray(positions, dtype=float).reshape(-1, 2)
        clear = np.ones(len(positions), dtype=bool)
        if not len(self.tree) or not len(positions):
            return clear
        anchor, ignore = self._anchors[id(mov)]
        moving = np.flatnonzero(np.any(positions != anchor, axis=1))
        if not len(moving):
            return clear
        ends = positions[moving]
        lines = sh.linestrings(
            np.stack([np.broadcast_to(anchor, ends.shape), ends], axis=1)
        )
        label, pipe = self.tree.query(lines, predicate="crosses")
        if len(ignore):
            label = label[~np.isin(pipe, ignore)]
        clear[moving[label]] = False
        return clear
