"""Centered rectangular grid placement with joint assignment of competing labels."""

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import shapely as sh
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .greedy_optimizer import get_movable_polygon
from .pipe_visibility import PipeVisibility
from .polygon_utils import translate_polygon


def _unit_size(sizes):
    """Choose the unpadded unit before applying any relative clearance."""

    def side(lengths):
        # Don't let a single very small outlier determine grid resolution.
        options = np.unique(
            np.quantile(lengths, [0.25, 0.5, 0.75, 0.9], method="nearest")
        )

        def waste(unit):
            spans = np.ceil(lengths / unit - 1e-9)
            return np.mean(spans) * unit

        return min(options, key=waste)

    return np.array([side(lengths) for lengths in sizes.T])


def grid_geometry(movables, separation_fraction):
    """Return rotated hulls, the unpadded unit and a uniform gap in drawing units."""
    if not np.isfinite(separation_fraction) or separation_fraction < 0:
        raise ValueError("Separation fraction must be finite and nonnegative.")

    hulls = {}
    for i, mov in enumerate(movables):
        hull = get_movable_polygon(mov, (0, 0))
        if hull is not None and not hull.is_empty and hull.area > 1e-10:
            hulls[i] = hull
    if not hulls:
        return hulls, np.zeros(2), 0.0

    sizes = np.array([np.subtract(p.bounds[2:], p.bounds[:2]) for p in hulls.values()])
    unit = _unit_size(sizes)
    gap = float(unit.min() * separation_fraction)
    print(
        f"  Grid unit {unit[0]:.4f} x {unit[1]:.4f}, "
        f"gap {gap:.6g} ({100 * separation_fraction:g}% of the shorter side)"
    )
    return hulls, unit, gap


@dataclass
class Grid:
    corner: np.ndarray
    pitch: np.ndarray
    shape: np.ndarray

    @classmethod
    def centered(cls, bounds, unit, gap):
        lo, hi = np.asarray(bounds).reshape(2, 2)
        pitch = np.asarray(unit) + gap
        shape = np.floor((hi - lo + gap) / pitch + 1e-9).astype(int)
        # Cell borders bisect the clearance between adjacent units.
        return cls((lo + hi - shape * pitch) / 2, pitch, shape)

    def candidates(self, hull, target, gap, radius):
        """Return origin positions and occupied cell indices for this oriented hull."""
        lo, hi = np.asarray(hull.bounds).reshape(2, 2)
        span = np.maximum(1, np.ceil((hi - lo + gap) / self.pitch - 1e-9).astype(int))
        offset = (lo + hi) / 2
        # Only enumerate anchors in a local window, even in a very large drawing.
        start = self.corner + self.pitch * span / 2 - offset
        lower = np.maximum(
            0, np.ceil((target - radius - start) / self.pitch).astype(int)
        )
        upper = np.minimum(
            self.shape - span,
            np.floor((target + radius - start) / self.pitch).astype(int),
        )
        if np.any(lower > upper):
            return np.empty((0, 2)), np.empty((0, 0), int)
        anchors = np.indices(upper - lower + 1).reshape(2, -1).T + lower
        positions = start + anchors * self.pitch
        keep = np.linalg.norm(positions - target, axis=1) <= radius + 1e-9

        # A multi-cell rotated polygon can leave entire corners unused. Reserve
        # every cell touched by its interior plus half the requested clearance.
        offsets = np.indices(span).reshape(2, -1).T
        if len(offsets) > 1:
            x, y = (offset + (offsets - span / 2) * self.pitch).T
            tiles = sh.box(x, y, x + self.pitch[0], y + self.pitch[1])
            offsets = offsets[sh.dwithin(hull, tiles, gap / 2)]
        stride = np.array([1, self.shape[0]])
        cells = (anchors[keep] @ stride)[:, None] + (offsets @ stride)
        return positions[keep], cells


def _conflicts(polygons, tree, gap):
    """Return pairs violating clearance. Allow contact at the exact limit."""
    if gap > 0:
        return tree.query(polygons, predicate="dwithin", distance=gap * (1 - 1e-8))
    left, right = tree.query(polygons, predicate="intersects")
    overlap = sh.relate_pattern(polygons[left], tree.geometries[right], "T********")
    return left[overlap], right[overlap]


def _clear(polygons, region, obstacles, gap):
    """Test actual rotated outlines, including the gaps spanned by large labels."""
    keep = sh.covers(region, polygons)
    blocked, _ = _conflicts(polygons, obstacles, gap)
    keep[blocked] = False
    return keep


@dataclass
class Choice:
    owner: int
    position: np.ndarray
    cells: tuple
    cost: float
    polygon: sh.Polygon
    crosses: bool


def _assign(choices, originals, valid, gap, *, allow_missing, target_crossings=None):
    """Assign jointly, accounting for labels left behind at their original positions.

    Each label either moves to one candidate or stays. A stationary label earns
    credit only if it clears fixed geometry and all conflicting neighbors move.
    Unresolved labels may overlap each other but never a successful assignment.
    """
    n = len(originals)
    by_label = [[] for _ in range(n)]
    by_cell = defaultdict(list)
    for j, c in enumerate(choices):
        by_label[c.owner].append(j)
        for cell in c.cells:
            by_cell[cell].append(j)

    stay = np.arange(n) + len(choices)
    kept = stay + n if allow_missing else stay
    if not allow_missing and any(
        not moves and not valid[i] for i, moves in enumerate(by_label)
    ):
        return None
    # The first n rows are equalities. All remaining rows are at most one.
    rows = [moves + [stay[i]] for i, moves in enumerate(by_label)]
    rows.extend(by_cell.values())
    tree = sh.STRtree(originals)
    conflicts = defaultdict(list)
    candidates = np.array([c.polygon for c in choices], dtype=object)
    for j, i in zip(*_conflicts(candidates, tree, gap)):
        c = choices[j]
        if c.owner != i and (allow_missing or valid[i]):
            # Candidates sharing their first cell are mutually exclusive.
            conflicts[i, c.cells[0]].append(j)
    for (i, cell), group in sorted(conflicts.items()):
        rows.append([stay[i], *group])

    # A clear label may keep its exact, off-grid position at zero cost.
    # Link its credit to staying using the same move choices as above.
    if allow_missing:
        for i in np.flatnonzero(valid):
            rows.append([kept[i], *by_label[i]])
    for i, other in sorted(zip(*_conflicts(originals, tree, gap))):
        if i != other and valid[i] and (allow_missing or valid[other]):
            rows.append([kept[i], stay[other]])

    # Each label contributes at most one unit of normalized displacement.
    # One avoided crossing beats every possible movement saving, and one
    # additional placement beats all crossing and movement savings combined.
    costs = np.array([c.cost for c in choices], dtype=float)
    costs /= max(1.0, costs.max(initial=0.0))
    crossing_cost = n + 1
    costs += crossing_cost * np.array([c.crosses for c in choices], dtype=float)
    stationary_costs = (
        np.zeros(n) if target_crossings is None else crossing_cost * target_crossings
    )
    if allow_missing:
        reward = (n + 1) ** 2
        objective = np.r_[costs, np.full(n, reward), stationary_costs - reward * valid]
    else:
        objective = np.r_[costs, stationary_costs]
    upper = np.ones(len(objective))
    upper[kept] = valid
    columns = np.concatenate(rows)
    indices = np.repeat(np.arange(len(rows)), [len(row) for row in rows])
    matrix = coo_matrix(
        (np.ones(len(columns)), (indices, columns)), shape=(len(rows), len(objective))
    ).tocsc()
    lower = np.zeros(len(rows))
    lower[:n] = 1
    solution = milp(
        objective,
        integrality=1,
        bounds=Bounds(0, upper),
        constraints=LinearConstraint(matrix, lower, 1),
        options={"mip_rel_gap": 0, "node_limit": 100},
    )
    if not allow_missing and solution.x is None and solution.status in (1, 2):
        return None
    if solution.x is None:
        if solution.status == 1:
            print("  Solver limit reached. Keeping unresolved targets in place.")
            return [], []
        raise RuntimeError(solution.message)
    if not solution.success:
        print(f"  Using best available assignment. {solution.message}")
    selected = [choices[j] for j in np.flatnonzero(solution.x[: len(choices)] > 0.5)]
    return selected, np.flatnonzero(solution.x[kept] > 0.5)


@dataclass
class CandidatePool:
    """Ranked arrays keep unused alternatives out of the solver and GEOS."""

    positions: np.ndarray
    cells: np.ndarray
    costs: np.ndarray
    crosses: np.ndarray
    vertices: np.ndarray

    def choices(self, owner, start, stop):
        span = slice(start, stop)
        positions = self.positions[span]
        polygons = sh.polygons(self.vertices + positions[:, None, :])
        return [
            Choice(owner, pos, tuple(mask), cost, poly, cross)
            for pos, mask, cost, poly, cross in zip(
                positions,
                self.cells[span],
                self.costs[span],
                polygons,
                self.crosses[span],
            )
        ]


def _adaptive_assign(pools, originals, valid, gap, target_crossings):
    active = [[] for _ in pools]
    focus = set(range(len(pools)))
    for cap in (30, 60, 120, None):
        if cap is None:
            focus = range(len(pools))
        changed = False
        for i in focus:
            start = len(active[i])
            if start < len(pools[i].costs):
                active[i].extend(pools[i].choices(i, start, cap))
                changed = True
        if not changed and cap in (60, 120):
            continue
        choices = [c for group in active for c in group]
        full = all(len(group) == len(p.costs) for group, p in zip(active, pools))

        assignment = _assign(
            choices,
            originals,
            valid,
            gap,
            allow_missing=False,
            target_crossings=target_crossings,
        )
        if assignment is not None:
            return assignment
        if full and target_crossings is None:
            return None
        selected, kept = _assign(
            choices,
            originals,
            valid,
            gap,
            allow_missing=True,
            target_crossings=target_crossings,
        )
        missing = set(range(len(pools))).difference(kept, (c.owner for c in selected))
        if full or not missing:
            return selected, kept

        # Expand labels blocking a missing label's moves or its original footprint.
        occupied = {cell: c.owner for c in selected for cell in c.cells}
        focus = missing.copy()
        probes = [originals[i] for i in missing]
        for i in missing:
            for c in active[i]:
                probes.append(c.polygon)
                focus.update(occupied[cell] for cell in c.cells if cell in occupied)
        _, neighbors = _conflicts(np.asarray(probes), sh.STRtree(originals), gap)
        focus.update(neighbors)


def _solve_batch(task):
    indices, pools, originals, valid, gap, crossings = task
    result = _adaptive_assign(pools, originals, valid, gap, crossings)
    if result is None:
        return None
    return _remap(result, indices)


def _remap(result, indices):
    selected, kept = result
    for c in selected:
        c.owner = indices[c.owner]
    return selected, [indices[i] for i in kept]


def _include_return_blockers(repair, originals, tree, gap):
    pending = sorted(repair)
    while pending:
        _, hits = _conflicts(originals[pending], tree, gap)
        pending = sorted(set(hits) - repair)
        repair.update(pending)


def _available_pools(pools, placed, indices, gap):
    frozen = sh.STRtree(np.delete(placed, indices))
    candidates = []
    for i in indices:
        p = pools[i]
        polygons = sh.polygons(p.vertices + p.positions[:, None, :])
        blocked, _ = _conflicts(polygons, frozen, gap)
        keep = np.ones(len(polygons), dtype=bool)
        keep[blocked] = False
        candidates.append(
            CandidatePool(
                p.positions[keep],
                p.cells[keep],
                p.costs[keep],
                p.crosses[keep],
                p.vertices,
            )
        )
    return candidates


def _retry_blocked(assignment, pools, originals, valid, gap, crossings):
    """Reopen placements across region boundaries if frozen moves stranded a label."""
    selected, kept = assignment
    missing = set(range(len(pools))).difference(kept, (c.owner for c in selected))
    if not missing:
        return assignment
    placed = originals.copy()
    for c in selected:
        placed[c.owner] = c.polygon
    tree = sh.STRtree(placed)
    repair = missing.copy()
    for i in missing:
        pool = pools[i]
        probes = sh.polygons(pool.vertices + pool.positions[:30, None, :])
        _, neighbors = _conflicts(probes, tree, gap)
        repair.update(neighbors)
    _include_return_blockers(repair, originals, tree, gap)
    if repair == missing or len(repair) == len(pools):
        return assignment
    indices = sorted(repair)
    print(
        f"  Retrying {len(missing)} blocked labels jointly with {len(repair) - len(missing)} neighbors"
    )
    candidates = _available_pools(pools, placed, indices, gap)
    moves, stays = _solve_batch(
        (
            indices,
            candidates,
            originals[indices],
            valid[indices],
            gap,
            crossings[indices],
        )
    )
    if len(moves) + len(stays) <= len(indices) - len(missing):
        return assignment
    return (
        [c for c in selected if c.owner not in repair] + moves,
        [i for i in kept if i not in repair] + stays,
    )


def _regional_assign(pools, originals, valid, gap, crossings, region_ids, workers):
    """Solve independently, then jointly repair competing boundary placements."""
    groups = defaultdict(list)
    for i, key in enumerate(region_ids):
        groups[key].append(i)
    if len(groups) <= 1:
        return _adaptive_assign(pools, originals, valid, gap, crossings)

    def task(indices, candidates):
        return (
            indices,
            candidates,
            originals[indices],
            valid[indices],
            gap,
            None if crossings is None else crossings[indices],
        )

    batches = sorted(groups.values(), key=len, reverse=True)
    workers = min(workers, len(batches))
    print(
        f"  {len(batches)} occupied pipe regions, largest {len(batches[0])} labels, {workers} workers"
    )
    tasks = (task(indices, [pools[i] for i in indices]) for indices in batches)
    selected, kept = [], []
    if workers == 1:
        results = map(_solve_batch, tasks)
    else:
        # Spawn avoids inheriting native solver threads on Unix and works on Windows.
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=get_context("spawn")
        ) as executor:
            results = list(executor.map(_solve_batch, tasks))
    for result in results:
        if result is None:
            return None
        selected.extend(result[0])
        kept.extend(result[1])

    placed = originals.copy()
    for c in selected:
        placed[c.owner] = c.polygon
    tree = sh.STRtree(placed)
    left, right = _conflicts(placed, tree, gap)
    repair = set(left[region_ids[left] != region_ids[right]])
    if not repair:
        return selected, kept

    # A failed move returns to its input footprint. Include every placement
    # that could block such a return before freezing the rest of the drawing.
    _include_return_blockers(repair, originals, tree, gap)
    # When the majority compete across boundaries, freezing the remainder
    # can strand labels in a dense drawing. Keep all options in that case.
    if 2 * len(repair) >= len(pools):
        print("  Most labels compete across boundaries. Solving jointly.")
        return _adaptive_assign(pools, originals, valid, gap, crossings)
    indices = sorted(repair)
    print(f"  Joint boundary repair for {len(indices)} labels")
    candidates = _available_pools(pools, placed, indices, gap)
    batch = task(indices, candidates)
    if len(indices) > 128:
        # Keep actual competitors together on the next pass. Each recursive
        # repair contains less than half the labels of its parent.
        subset = placed[indices]
        subset_tree = sh.STRtree(subset)
        edges = np.hstack(
            (
                _conflicts(subset, subset_tree, gap),
                _conflicts(originals[indices], subset_tree, gap),
            )
        )
        graph = coo_matrix((np.ones(edges.shape[1]), edges), shape=(len(indices),) * 2)
        _, components = connected_components(graph, directed=False)
        local = _regional_assign(*batch[1:], components, workers)
        if local is None:
            return None
        result = _remap(local, indices)
    else:
        result = _solve_batch(batch)
    if result is None:
        return None
    return (
        [c for c in selected if c.owner not in repair] + result[0],
        [i for i in kept if i not in repair] + result[1],
    )


def grid_optimize_region(
    movables,
    fixed,
    region,
    separation_fraction,
    radius=None,
    *,
    visibility=None,
    regions=None,
    workers=4,
):
    """Return flattened origins, original targets and indices without a valid placement."""
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("Grid radius must be finite and nonnegative.")
    targets = np.array([m["target"] for m in movables], dtype=float).reshape(-1, 2)
    result = targets.copy()
    order = sorted(
        range(len(movables)),
        key=lambda i: (movables[i]["ElementId"], movables[i]["SegmentIndex"]),
    )
    hulls, unit, gap = grid_geometry(movables, separation_fraction)
    if not hulls:
        return result.ravel(), targets.ravel(), set(range(len(movables)))

    grid = Grid.centered(region.bounds, unit, gap)
    print(f"  Grid {grid.shape[0]} x {grid.shape[1]}")
    if visibility is None:
        visibility = PipeVisibility(movables, fixed)
    obstacles = visibility.outlines.copy()
    # An empty polygon may still represent a line or point. Keep that
    # geometry fixed so another label cannot be placed across it.
    for i in order:
        if i not in hulls:
            m = movables[i]
            vertices = translate_polygon(m["verts"], targets[i], m["RotationAngle"])
            obstacles.append(sh.MultiPoint(vertices).convex_hull)
    obstacles = sh.STRtree(obstacles)
    sh.prepare(region)
    original_indices = [i for i in order if i in hulls]
    originals = np.array(
        [get_movable_polygon(movables[i], targets[i]) for i in original_indices]
    )
    valid_targets = _clear(originals, region, obstacles, gap)
    target_crossings = np.zeros(len(originals), dtype=bool)
    for owner in np.flatnonzero(valid_targets):
        i = original_indices[owner]
        target_crossings[owner] = not visibility.visible(movables[i], targets[i])[0]
    clear_targets = valid_targets & ~target_crossings
    if clear_targets.all():
        left, right = _conflicts(originals, sh.STRtree(originals), gap)
        if not np.any(left != right):
            return (
                result.ravel(),
                targets.ravel(),
                set(range(len(movables))) - set(hulls),
            )

    # Try the smaller neighborhood first. Expand only for automatic radii.
    if radius is None:
        lengths = [np.ptp(movables[i]["verts"], axis=0).max() for i in hulls]
        initial = float(np.clip(4 * np.median(lengths), 2, 25))
        radii = [initial, min(25, 1.75 * initial)] if initial < 25 else [initial]
    else:
        radii = [radius]
    for limit in radii:
        final = limit == radii[-1]
        valid = valid_targets if final else clear_targets
        pools = []
        for owner, i in enumerate(original_indices):
            hull = hulls[i]
            positions, cells = grid.candidates(hull, targets[i], gap, limit)
            vertices = np.asarray(hull.exterior.coords)
            polygons = sh.polygons(vertices + positions[:, None, :])
            costs = np.sum((positions - targets[i]) ** 2, axis=1)
            indices = np.flatnonzero(
                _clear(polygons, region, obstacles, gap) & (costs > 1e-18)
            )
            crosses = ~visibility.visible(movables[i], positions[indices])
            if not final and not valid[owner] and crosses.all():
                # No assignment at this radius can place this label.
                break
            order_by_cost = np.lexsort((costs[indices], crosses))
            if not final:
                order_by_cost = order_by_cost[~crosses[order_by_cost]]
            idx = indices[order_by_cost]
            pools.append(
                CandidatePool(
                    positions[idx],
                    cells[idx],
                    costs[idx] + valid_targets[owner] * unit.min() ** 2,
                    crosses[order_by_cost],
                    vertices,
                )
            )
        else:
            print(
                f"  Radius {limit:.3f}: {sum(len(p.costs) for p in pools)} candidates"
            )
            crossings = target_crossings if final else None
            if regions is None:
                assignment = _adaptive_assign(pools, originals, valid, gap, crossings)
            else:
                assignment = _regional_assign(
                    pools,
                    originals,
                    valid,
                    gap,
                    crossings,
                    regions.indices(targets[original_indices]),
                    workers,
                )
                if final:
                    assignment = _retry_blocked(
                        assignment, pools, originals, valid, gap, crossings
                    )
            if assignment is not None:
                break
            continue
        print(f"  Radius {limit:.3f}: a label has no crossing-free placement")
    selected, kept = assignment
    missing = set(range(len(movables))) - {original_indices[t] for t in kept}
    for choice in selected:
        i = original_indices[choice.owner]
        result[i] = choice.position
        missing.remove(i)
    print(f"  {len(selected)} moved, {len(kept)} kept, {len(missing)} unassigned")
    return result.ravel(), targets.ravel(), missing
