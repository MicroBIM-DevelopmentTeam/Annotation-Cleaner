"""Run the full debug regression with python -m pytest -vs tests/regression.py."""

import json
import shutil
import sys
from pathlib import Path

import pytest

import main
from engine.pipeline import PIPE_REGION_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = sorted((ROOT / "tests" / "data").glob("*.json"))


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda path: path.name)
def test_debug_placement(sample, tmp_path, monkeypatch):
    # Isolate each run so a stale plot cannot make the test pass.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--input", str(sample), "--debug"])
    success = main.main()

    plots = ROOT / "plots"
    plots.mkdir(exist_ok=True)
    inputs = json.loads(sample.read_text(encoding="utf-8"))
    stages = ["before", "after"]
    if len(inputs) > PIPE_REGION_THRESHOLD:
        stages.append("regions")
    for stage in stages:
        image = tmp_path / "plots" / f"{sample.stem}_{stage}.png"
        assert image.stat().st_size > 0
        shutil.copyfile(image, plots / image.name)

    expected = [row for row in inputs if row["IsMovable"]]
    output = json.loads((tmp_path / "output.json").read_text(encoding="utf-8"))
    assert len(output) == len(expected)
    for original, placed in zip(expected, output):
        for field in ("ElementId", "SegmentIndex", "RotationAngle"):
            assert placed[field] == original[field]
        assert placed["state"] in {"solved", "not_solved"}
    assert success, f"Overlaps remain in {sample.name}"
