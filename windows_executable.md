# Annotation Cleaner — Windows executable

Build the current source on Windows with the project dependencies and PyInstaller installed:

```powershell
python -m PyInstaller --clean --noconfirm Annotation_cleaner.spec
.\Annotation_cleaner\Annotation_cleaner.exe --input AnnotationCleaner_CurveLoops.json --output output.json --debug
.\Annotation_cleaner\Annotation_cleaner.exe --help
```

Distribute the entire `dist\Annotation_cleaner\` directory. The EXE loads NumPy, SciPy, Shapely, and the other bundled libraries from its `_internal` directory. This one-folder layout avoids the extraction delay of a one-file build; it does not change the optimization algorithm's processing speed.

The executable uses the same [placement options as main.py](README.md#parameters). The default grid optimizer considers the whole drawing and allows a connection to cross a pipe when needed to place a label. The summary counts these crossings separately from footprint overlaps.

Use `--debug` to save before and after PNGs in `plots/` using the input filename as a prefix. Rebuild older binaries to pick up changes to the command line and placement logic.
