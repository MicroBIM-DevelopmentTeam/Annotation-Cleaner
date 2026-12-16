# Annotation Placement Optimizer

The cleaner places movable annotation polygons around fixed geometry. It preserves each text's rotation and reports unresolved placements in the output JSON.

## Sample results

Select either image to view it at full resolution.

| Before cleaning | After cleaning |
|:---:|:---:|
| [![Original annotation positions](docs/AnnotationCleaner_CurveLoops_before.png)](docs/AnnotationCleaner_CurveLoops_before.png) | [![Optimized annotation positions](docs/AnnotationCleaner_CurveLoops_after.png)](docs/AnnotationCleaner_CurveLoops_after.png) |

## Windows executable

The executable built from `main.py` accepts the same [command-line options](#parameters). Run the sample in PowerShell from the repository root.

```powershell
.\Annotation_cleaner\AnnotationCleaner.exe --input ".\tests\data\AnnotationCleaner_CurveLoops4.json" --output ".\sample4-grid.json"
.\Annotation_cleaner\AnnotationCleaner.exe --help
```

Both file flags are optional. With no arguments, the cleaner reads `AnnotationCleaner_CurveLoops.json` and writes `output.json` in the current working directory. Relative paths also start from that directory. An existing output file will be overwritten.

### Publish a Windows release

Build the application manually on Windows and put the complete bundle in `Annotation_cleaner/`. Include `AnnotationCleaner.exe`, `mimalloc.dll`, `mimalloc-redirect.dll`, and the entire `_internal/` directory, including its `.pyd` files. CI publishes the files committed to this directory, so rebuild it whenever the source changes.

Push to `main` or `Windows` with `[release]` anywhere in the **last commit message**. Put the version immediately after the marker and use the commit body for release notes. On `main`, stage any source changes along with the bundle.

```bash
git add -A -- Annotation_cleaner/
git commit -m "[release] v2.0.0" -m "Improved grid placement, reduced pipe crossings, and faster execution."
git push origin main
```

The [release workflow](.github/workflows/ci.yml) skips unmarked pushes. When merging a pull request, include the marker in the final merge or squash commit. Pull requests, tags and manual runs do not trigger releases.

GitHub Actions runs pytest on Linux and Windows and checks the committed executable against sample 4. After the checks pass, this example tags the pushed commit as `v2.0.0` and publishes **AnnotationCleaner v2.0.0** with `AnnotationCleaner-v2.0.0-windows-x64.zip`. Extract the whole ZIP and run `Annotation_cleaner\AnnotationCleaner.exe`.

- Use a new `vMAJOR.MINOR.PATCH` tag for each explicit release. An existing tag stops publication.
- Omit the version for automatic numbering. A message like `Update bundle [release]` increments the highest stable version tag's patch number, so `v2.0.0` becomes `v2.0.1`. With no stable tags, the first version is `v1.0.1`.
- GitHub generates release notes when the commit body is empty.

## Grid placement (default)

Run the sample from the repository root.

```bash
python3 main.py --input tests/data/AnnotationCleaner_CurveLoops4.json --output sample4-grid.json
```

- The grid uses the rotated bounding widths and heights of valid labels. On each axis it tries common dimensions (25th, 50th, 75th and 90th percentiles) and picks the one minimizing average occupied span before clearance is added. Complete rows and columns are centered with equal leftover margins.
- Both optimizers calculate the minimum gap as `--min-separation × min(unit width, unit height)`. For a 4 × 2 unit, `--min-separation 0.05` gives 0.1 drawing units of clearance between labels and from fixed geometry. The grid pitch is then 4.1 × 2.1. Set `0` to allow contact or `0.10` for 10% clearance. Existing command lines that specified a distance now supply a fraction.
- A label may occupy several cells. Its mask covers the rotated footprint with half the clearance on each side. Whole polygons are checked against fixed geometry and drawing bounds. The optimizer accounts for offsets between the origin and the center of the rotated bounding box.
- SciPy's mixed-integer solver assigns labels jointly within each batch. It first maximizes the number placed, then minimizes the number of labels whose connections cross pipes, then minimizes total squared displacement. Moving a label whose input footprint clears fixed geometry and drawing bounds adds a penalty equal to the square of the shorter cell dimension. Labels are sorted by `(ElementId, SegmentIndex)` for reproducible input ordering.
- Each label starts with up to 30 moves, ranked by crossing-free connection first and then distance. If a complete assignment fails, the optimizer tries up to 60 and then 120 moves for unresolved labels and their competitors, with all moves available as a final fallback. Staying at the target is a separate option. A complete restricted assignment can have more crossings or displacement than an unrestricted solve.
- Automatic search starts at four times the median longest side, clamped to 2–25 drawing units. If the initial radius is below 25 and a complete crossing-free layout fails, the grid expands that radius once by 75%, capped at 25. An explicit `--max-search-radius` disables expansion. All distances are measured from the input origin.
- Unassigned labels stay at their targets and other placements must clear them. Zero-area texts stay unresolved and their line or point geometry remains an obstacle. The solver has a 100-node search limit per attempt. It reports when it uses a feasible solution without proving optimality.
- Check both the final overlap count and the individual `state` values. Zero overlaps can still leave malformed or unplaceable labels marked `not_solved`. The output only contains movables. To repeat cleaning, merge them with the original fixed geometry.

## Pipe regions

Grid placement enables pipe splitting only when the combined count of movable labels and fixed objects exceeds 3,000. At 3,000 or fewer, the optimizer solves the whole drawing jointly and skips the regions plot.

Grid placement groups labels by input origin. Vertical pipes define columns and horizontal pipes define rows. For each direction, the optimizer sorts pipe centerlines and cuts halfway across each gap larger than `--pipe-tolerance`. A gap equal to the tolerance stays in the same group. For example, horizontal pipes at Y = 0, 2 and 10 with tolerance 4 produce one cut at Y = 6. Cuts extend across the drawing. A pipe outline must be at least ten times as long as it is wide along the drawing axes to define a cut. All pipes still participate in collision and crossing checks.

Before solving, the optimizer estimates usable area by subtracting the union of fixed obstacle footprints from each occupied region. When the combined area of the labels’ local bounding rectangles exceeds that estimate, it merges the region with the edge neighbor with the most spare area. This repeats until the combined area suffices or no neighbor remains. The estimate does not account for fragmentation or clearance. The regions plot shows these merged boundaries.

Regions share the same grid and clearance. Workers solve occupied regions independently. Labels can move across boundaries. The optimizer checks the combined footprints for conflicts and jointly reassigns the affected labels, including placements blocking a return to an original position. For more than 128 affected labels, another parallel pass groups the labels by actual conflicts. If at least half of a batch needs repair, it solves that batch together. At the final radius, blocked labels get a joint retry with neighbors occupying their top 30 choices. A retry must increase the number placed to replace the previous result. Regional placement can change displacement, crossings and the number of solved labels. Use `--no-pipe-regions` to compare against a single joint solve.

## Pipe crossings

A connection may cross a pipe when clear slots are insufficient. A crossing never permits the annotation footprint to overlap a pipe, another obstacle or another label. For a single label needing a crossing, the grid chooses the nearest valid candidate. When several labels compete for slots, it evaluates their assignments together.

- If `HostElementId` matches a fixed element, the cleaner estimates the attachment at the point on the host closest to the input origin. It tests a straight line from that point to the proposed origin, ignoring the host's own pipe segments.
- Without a matching host, the cleaner tests the movement from the input origin to the proposed origin. This approximates crossing risk. It allows the label to leave a pipe containing its starting point.
- The summary counts labels whose final straight line crosses at least one other pipe. Touching a pipe boundary alone does not count. A valid placement with a crossing remains `solved`. The output retains `HostElementId` when supplied.

## Greedy placement

Pass `--optimizer greedy` to place labels one at a time. The optimizer first keeps valid, clear targets when possible. It searches outward for other labels using a snapped spiral and nearby grid slots. If no clear connection fits, it uses the nearest physically valid crossing candidate found. Earlier assignments can limit the options for later labels.

## Geometry Handling

### Movable Structure

```python
movable = {
    "ElementId": "12345",           # Unique identifier
    "target": np.array([x, y]),     # Position (local origin placement)
    "verts": [[-2,-2], [2,-2], ...], # Vertices in local coordinates
    "RotationAngle": 0.0,           # Rotation in radians
}
```

### Coordinate System

- `target` is where the **local origin (0,0)** is placed in world coordinates
- `verts` are in **local coordinates** relative to origin
- The **geometric center** may differ from `target` if vertices aren't centered at origin

```python
# Get actual geometric center in world coordinates
local_center = np.array(mov["verts"]).mean(axis=0)
world_center = target + rotate(local_center, rotation_angle)
```

### Polygon Creation

```python
def get_movable_polygon(mov, position):
    """Create Shapely polygon for movable at given position."""
    # Transform vertices to world coordinates
    verts = translate_polygon(mov["verts"], position, mov["RotationAngle"])
    hull = get_convex_hull_vertices(verts)
    return ShapelyPolygon(hull)
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--input` | `AnnotationCleaner_CurveLoops.json` | Path to the input JSON file |
| `--output` | `output.json` | Path to the cleaned annotations JSON file |
| `--optimizer` | grid | Greedy search or joint grid assignment |
| `--min-separation` | 0.01 | Minimum gap as a fraction of the shorter grid unit side (1% by default) |
| `--search-step` | auto | Step size for greedy placement only |
| `--max-search-radius` | auto | Maximum search distance from target |
| `--pipe-tolerance` | 4 | Maximum adjacent centerline distance to group, in drawing units |
| `--workers` | 4 | Maximum region worker processes. Use 1 for serial regional placement |
| `--no-pipe-regions` | off | Disable grid partitioning and the region plot |
| `--debug` | off | Save before, regions (regional grid only) and after PNGs in `plots/` with the input stem as prefix |
| `--allow-overlaps` | off | Warn and exit successfully if overlaps remain after saving |

## Usage

Run from the repository root and specify the input file.

```bash
python3 main.py --input tests/data/AnnotationCleaner_CurveLoops.json --output output.json --debug
python3 main.py --help
```

Install project dependencies with `python3 -m pip install -r requirements.txt` and run `python3 -m pytest`.

For the full debug regression, select **Run All Annotation Regressions (Debug Plots)** in VS Code or run `python3 -m pytest -v -s tests/regression.py`. This separate, slower suite runs every JSON file in `tests/data/` through the CLI with `--debug`. It checks for overlaps, verifies the output labels, and saves the before and after plots plus the regions plot when splitting is enabled in `plots/`. Each case uses a temporary output directory so the project's `output.json` stays untouched.

## Files

| Path | Purpose |
|------|---------|
| `main.py` | Command-line entry point |
| `engine/pipeline.py` | Annotation optimization workflow |
| `engine/pipe_visibility.py` | Host lookup and straight-line pipe crossing checks |
| `engine/greedy_optimizer.py` | Sequential placement |
| `engine/grid_optimizer.py` | Centered grid, rotated masks and joint assignment |
| `engine/verification.py` | Final overlap checks |
| `utiles/plotting.py` | Before, regions and after debug plots |
| `utiles/plot_paths.py` | Generated plot paths |
| `tests/data/` | Sample inputs |
| `tests/` | Local regression tests |

## Limitations

The cleaner approximates non-convex outlines by their convex hulls. A crossing can be necessary for the available grid slots and search radius even if a different grid or a longer search would find a clear placement. The input does not specify the exact leader route.
