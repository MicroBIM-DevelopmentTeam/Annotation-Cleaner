# Annotation Cleaner — Windows executable

Build the current source on Windows with the project dependencies and PyInstaller installed.

```powershell
python -m PyInstaller --onefile --clean --name Annotation_cleaner main.py
.\dist\Annotation_cleaner.exe --input tests/data/AnnotationCleaner_CurveLoops4.json --output output.json --debug
.\dist\Annotation_cleaner.exe --help
```

The executable uses the same [placement options as main.py](README.md#parameters). The default grid optimizer considers the whole drawing and allows a connection to cross a pipe when needed to place a label. The summary counts these crossings separately from footprint overlaps.

Use `--debug` to save before and after PNGs in `plots/` using the input filename as a prefix. Rebuild older binaries to pick up changes to the command line and placement logic.
