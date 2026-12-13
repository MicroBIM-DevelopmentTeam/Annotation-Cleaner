import main


def test_optimizer_selection(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py"])
    assert main.parse_args().optimizer == "grid"

    monkeypatch.setattr("sys.argv", ["main.py", "--optimizer", "greedy"])
    assert main.parse_args().optimizer == "greedy"
