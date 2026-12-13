import json
from unittest.mock import patch

import main
from engine import pipeline


def test_region_modes(tmp_path, monkeypatch):
    sample = [{
        "ElementId": 1, "SegmentIndex": 0, "ElementType": "Tag",
        "IsMovable": True, "RotationAngle": 0,
        "Origin": {"X": 0, "Y": 0, "Z": 0},
        "Vertices": [{"X": x, "Y": y} for x, y in
                     [(-1, -1), (1, -1), (1, 1), (-1, 1)]],
    }]
    source = tmp_path / "input.json"
    output = tmp_path / "output.json"
    source.write_text(json.dumps(sample))

    with patch.object(pipeline, "split_into_regions", wraps=pipeline.split_into_regions) as split, \
         patch.object(pipeline, "pull_movables_into_region", wraps=pipeline.pull_movables_into_region) as pull:
        monkeypatch.setattr("sys.argv", ["main.py", str(source), str(output), "--no-regions"])
        assert main.main()
        assert json.loads(output.read_text())[0]["state"] == "solved"
        split.assert_not_called()
        pull.assert_not_called()

        monkeypatch.setattr("sys.argv", ["main.py", str(source), str(output)])
        assert main.main()
        split.assert_not_called()
        pull.assert_called_once()

        pull.reset_mock()
        monkeypatch.setattr("sys.argv", ["main.py", str(source), str(output), "--force-regions"])
        assert main.main()
        split.assert_called_once()
        pull.assert_called_once()
