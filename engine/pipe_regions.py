"""Partition annotation origins between parallel pipe runs."""

from dataclasses import dataclass, field

import numpy as np
import shapely as sh


@dataclass
class PipeRegions:
    x: np.ndarray
    y: np.ndarray
    merged: dict = field(default_factory=dict)

    def indices(self, positions):
        x, y = np.asarray(positions).reshape(-1, 2).T
        ids = np.searchsorted(self.x, x, side="right") + (
            len(self.x) + 1
        ) * np.searchsorted(self.y, y, side="right")

        if self.merged:
            return np.array([self.merged.get(i, i) for i in ids], dtype=int)
        return ids

    def merge_tight(self, bounds, targets, sizes, obstacles):
        """Combine overloaded cells with edge neighbors, preserving local cuts."""
        x = np.r_[bounds[0][0], self.x, bounds[0][1]]
        y = np.r_[bounds[1][0], self.y, bounds[1][1]]
        cols, rows = len(x) - 1, len(y) - 1
        ids = self.indices(targets)
        demand = np.bincount(ids, weights=np.prod(sizes, axis=1))
        tree = sh.STRtree(obstacles)
        members = {}
        spare = {}

        def capacity(key):
            if key not in spare:
                row, col = divmod(key, cols)
                box = sh.box(x[col], y[row], x[col + 1], y[row + 1])
                nearby = tree.geometries[tree.query(box)]
                solids = nearby[sh.area(nearby) > 0]
                blocked = sh.union_all(sh.intersection(solids, box)).area
                needed = demand[key] if key < len(demand) else 0
                spare[key] = box.area - blocked - needed
            return spare[key]

        def neighbors(group):
            for k in members.get(group, {group}):
                r, c = divmod(k, cols)
                for i, j in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= i < rows and 0 <= j < cols:
                        key = i * cols + j
                        yield self.merged.get(key, key)

        for key in np.unique(ids):
            group = self.merged.get(key, key)
            while capacity(group) < -1e-8:
                options = set(neighbors(group)) - {group}
                if not options:
                    break
                other = max(options, key=lambda i: (capacity(i), -i))
                spare[group] += capacity(other)
                joined = members.pop(other, {other})
                members.setdefault(group, {group}).update(joined)
                self.merged.update(dict.fromkeys(joined, group))
        if self.merged:
            print(
                f"  Merged {len(self.merged)} neighboring cells into larger pipe regions"
            )

    def boundaries(self, bounds):
        """Draw only shared edges separating distinct regions."""
        x = np.r_[bounds[0][0], self.x, bounds[0][1]]
        y = np.r_[bounds[1][0], self.y, bounds[1][1]]
        cols = len(x) - 1
        for row in range(len(y) - 1):
            for col in range(cols):
                k = row * cols + col
                group = self.merged.get(k, k)
                if col and self.merged.get(k - 1, k - 1) != group:
                    yield [(x[col], y[row]), (x[col], y[row + 1])]
                if row and self.merged.get(k - cols, k - cols) != group:
                    yield [(x[col], y[row]), (x[col + 1], y[row])]


def pipe_regions(pipes, tolerance):
    """Group adjacent parallel centerlines, cutting midway across larger gaps."""
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Pipe tolerance must be finite and nonnegative.")
    bounds = sh.bounds(pipes).reshape(-1, 4)
    sizes = bounds[:, 2:] - bounds[:, :2]
    centers = bounds[:, :2] + sizes / 2

    def cuts(axis):
        width, length = sizes[:, axis], sizes[:, 1 - axis]
        aligned = (length > 1e-8) & (width <= 0.1 * length)
        lines = np.sort(centers[aligned, axis])
        return ((lines[1:] + lines[:-1]) / 2)[np.diff(lines) > tolerance + 1e-8]

    return PipeRegions(cuts(0), cuts(1))
