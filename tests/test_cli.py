import pytest

import main


def test_optimizer_selection(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py"])
    assert main.parse_args().optimizer == "grid"

    monkeypatch.setattr("sys.argv", ["main.py", "--optimizer", "greedy"])
    assert main.parse_args().optimizer == "greedy"


def test_min_separation_fraction(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py"])
    assert main.parse_args().min_separation == 0.05
    monkeypatch.setattr("sys.argv", ["main.py", "--min-separation", "0.125"])
    assert main.parse_args().min_separation == 0.125


@pytest.mark.parametrize("value", ["-0.01", "nan", "inf"])
def test_invalid_min_separation(monkeypatch, value):
    monkeypatch.setattr("sys.argv", ["main.py", "--min-separation", value])
    with pytest.raises(SystemExit):
        main.parse_args()
