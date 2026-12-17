"""Backwards-compatible scouting shim bridged to cloud9_intel.

Preserves the original `TeamReport`, `get_data_dir`, `build_team_report`, and CLI
contract while delegating data loading & validation to `cloud9_intel.data`.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cloud9_intel.data import get_data_dir, load_dataset


@dataclass(frozen=True)
class TeamReport:
    title: str
    team_name: str
    team_ids: list[str]
    series_count: int
    valid_games: int
    wins: int
    win_rate: float
    map_stats: dict[str, dict[str, Any]]
    player_pools: dict[str, list[dict[str, Any]]]


def build_team_report(
    title: str,
    team_name: str,
    data_dir: str | Path | None = None,
    top_k_picks: int = 5,
) -> TeamReport:
    """Compute valid-session map and player-pool scouting stats for a team."""
    ds = load_dataset(data_dir)
    title = title.lower()
    matched_teams = [
        t
        for t in ds.teams_by_title.get(title, [])
        if t.name.lower() == team_name.lower() or any(a.lower() == team_name.lower() for a in t.other_names)
    ]
    if not matched_teams:
        raise ValueError(f"Team {team_name!r} not found for title={title!r}")

    team_ids = {t.team_id for t in matched_teams}
    team_series = {
        s.series_id
        for (t, _), s in ds.series.items()
        if t == title and team_name.lower() in s.teams_label.lower()
    }

    valid_games = [
        g
        for g in ds.games_by_title.get(title, [])
        if g.team1_id in team_ids or g.team2_id in team_ids
    ]
    wins = sum(1 for g in valid_games if g.winner_team_id in team_ids)
    total_games = len(valid_games)
    win_rate = round(wins / total_games, 4) if total_games else 0.0

    map_agg: dict[str, dict[str, int]] = defaultdict(lambda: {"games": 0, "wins": 0})
    for g in valid_games:
        map_agg[g.map_name]["games"] += 1
        if g.winner_team_id in team_ids:
            map_agg[g.map_name]["wins"] += 1

    map_stats = {
        m: {
            "games": v["games"],
            "wins": v["wins"],
            "win_rate": round(v["wins"] / v["games"], 4) if v["games"] else 0.0,
        }
        for m, v in sorted(map_agg.items(), key=lambda kv: (-kv[1]["games"], kv[0]))
    }

    player_char_counts: dict[str, Counter[str]] = defaultdict(Counter)
    player_char_wins: dict[str, Counter[str]] = defaultdict(Counter)
    for g in valid_games:
        won = g.winner_team_id in team_ids
        for tid in team_ids:
            for r in ds.rosters_by_game_team.get((*g.game_key, tid), []):
                player_char_counts[r.player_name][r.character_name] += 1
                if won:
                    player_char_wins[r.player_name][r.character_name] += 1

    player_pools: dict[str, list[dict[str, Any]]] = {}
    for pname, counts in sorted(player_char_counts.items()):
        pool = []
        for cname, cnt in counts.most_common(top_k_picks):
            w = player_char_wins[pname][cname]
            pool.append(
                {
                    "character": cname,
                    "games": cnt,
                    "wins": w,
                    "win_rate": round(w / cnt, 4) if cnt else 0.0,
                }
            )
        player_pools[pname] = pool

    return TeamReport(
        title=title,
        team_name=matched_teams[0].name,
        team_ids=sorted(team_ids),
        series_count=len(team_series),
        valid_games=total_games,
        wins=wins,
        win_rate=win_rate,
        map_stats=map_stats,
        player_pools=player_pools,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Cloud9 Scouting & Draft Baseline")
    parser.add_argument("--title", choices=["val", "lol"], default="val")
    parser.add_argument("--team", default="Cloud9")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    report = build_team_report(args.title, args.team, data_dir=args.data_dir)
    if args.json:
        print(json.dumps(report.__dict__, indent=2, ensure_ascii=False))
    else:
        print(
            f"[{report.title.upper()}] {report.team_name} | "
            f"series={report.series_count} valid_games={report.valid_games} "
            f"wins={report.wins} ({report.win_rate:.1%})"
        )
        for m, st in report.map_stats.items():
            print(f"  map {m}: {st['wins']}/{st['games']} ({st['win_rate']:.1%})")
        for p, pool in report.player_pools.items():
            top_str = ", ".join(f"{x['character']}({x['wins']}/{x['games']})" for x in pool)
            print(f"  player {p}: {top_str}")


if __name__ == "__main__":
    main()
