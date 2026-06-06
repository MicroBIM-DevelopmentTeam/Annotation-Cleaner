# Annotation Cleaner — Windows executable


Annotation_cleaner/Annotation_cleaner.exe

positional arguments:
  input                 Input JSON file (default: AnnotationCleaner_CurveLoops.json)
  output                Output JSON file (default: output.json)

options:
  -h, --help            show this help message and exit
  --debug               Save before/after visualization PNGs (regions_before.png, regions_after.png, before.png, after.png). (default: False)

Region splitting:
  --no-regions          Disable region splitting; treat the whole area as one region. Avoids cross-region overlaps caused by per-region optimization. (default: False)
  --force-regions       Force region splitting even when the auto-heuristic would skip it. (default: False)
  --pipe-buffer PIPE_BUFFER
                        Buffer around pipes when splitting into regions. (default: 0.5)
  --min-region-area MIN_REGION_AREA
                        Drop split regions smaller than this area. (default: 10.0)
  --region-split-separation REGION_SPLIT_SEPARATION
                        Object-to-pipe clearance applied during region splitting. (default: 0.001)

Pull movables inside region:
  --pull-min-margin PULL_MIN_MARGIN
                        Margin from region boundary when pulling objects inside. (default: 0.1)

Greedy placement:
  --min-separation MIN_SEPARATION
                        Minimum gap between objects (and between object and fixed obstacles). (default: 0.01)
  --search-step SEARCH_STEP
                        Spiral/grid step size. Default: auto-tuned from object sizes. (default: None)
  --max-search-radius MAX_SEARCH_RADIUS
                        Max distance an object may travel from its target. Default: auto-tuned (median object size × 4, capped at 25). (default: None)

python -m PyInstaller --onefile --clean --name Annotation_cleaner main_prod.py