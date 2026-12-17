"""Tests for Cloud9 Scouting & Draft Baseline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cloud9_scout import build_team_report


def test_cloud9_val_report() -> None:
    report = build_team_report("val", "Cloud9")
    assert report.series_count == 28
    assert report.valid_games > 0
    assert 0.0 <= report.win_rate <= 1.0
    assert len(report.map_stats) > 0
    assert len(report.player_pools) >= 5


def test_cloud9_lol_report() -> None:
    report = build_team_report("lol", "Cloud9 Kia")
    assert report.series_count == 53
    assert report.valid_games > 0
    assert 0.0 <= report.win_rate <= 1.0
    assert "Summoner's Rift" in report.map_stats
    assert len(report.player_pools) >= 5
