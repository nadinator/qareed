"""The command line, run in-process with the mock model."""
import sys

import pytest

from qareed import cli


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["qareed", *args])
    with pytest.raises(SystemExit) as e:
        cli.main()
    return e.value.code


def test_write_one_poem(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("QAREED_RESULTS", str(tmp_path))
    assert run(monkeypatch, "-p", "mock", "-n", "2", "اكتب بيتين عن الوطن على البحر الطويل") == 0
    assert list(tmp_path.glob("*.html")) and list(tmp_path.glob("*.json"))


def test_scan_command(monkeypatch):
    assert run(monkeypatch, "scan", "قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ | بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ") in (0, None)


def test_meters_and_doctor(monkeypatch):
    assert run(monkeypatch, "meters") in (0, None)
    assert run(monkeypatch, "doctor") in (0, None)
