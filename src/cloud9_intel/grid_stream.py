"""Streaming .zst GRID event feed parser and VALORANT ability supplement joiner.

Follows AGENTS.md rules:
- Streams line-by-line (never decompresses full .jsonl files to disk).
- Handles multi-session feeds (grid-started-feed), rolled-back games (series-!started-game),
  and incremental seriesState reconstruction (includesFullState + partial merge by ID).
- Gracefully reports when .zst feeds are not present in a sparse local checkout.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .data import Dataset, get_data_dir, load_dataset


@contextmanager
def open_zst_text(path: Path) -> Iterator[Iterator[str]]:
    """Open a .zst file as a UTF-8 text line stream using stdlib, zstandard, or zstd CLI."""
    try:
        from compression import zstd  # Python 3.14+

        with zstd.open(path, "rt", encoding="utf-8") as f:
            yield f
        return
    except ImportError:
        pass

    try:
        import zstandard as zstd_pkg  # type: ignore[import-not-found]

        with zstd_pkg.open(path, "rt", encoding="utf-8") as f:
            yield f
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if zstd_bin:
        proc = subprocess.Popen(
            [zstd_bin, "-dc", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert proc.stdout is not None
        try:
            yield proc.stdout
        finally:
            proc.stdout.close()
            proc.wait()
        return

    raise RuntimeError("No zstd decoder available (need Python 3.14 compression.zstd, zstandard, or zstd CLI)")


def stream_jsonl_zst(path: Path) -> Iterator[dict[str, Any]]:
    """Yield parsed JSON objects line-by-line from a .jsonl.zst file."""
    with open_zst_text(path) as lines:
        for line in lines:
            text = line.strip()
            if text:
                yield json.loads(text)


def merge_grid_state(base: Any, patch: Any) -> Any:
    """Recursively merge a partial GRID seriesState into the latest full state by ID."""
    if patch is None:
        return base
    if isinstance(patch, dict):
        if not isinstance(base, dict):
            base = {}
        out = dict(base)
        for key, val in patch.items():
            if key in out:
                out[key] = merge_grid_state(out[key], val)
            else:
                out[key] = val
        return out
    if isinstance(patch, list):
        # GRID entity lists (games, teams, players, segments) carry string `id` keys
        if patch and all(isinstance(item, dict) and "id" in item for item in patch) and isinstance(base, list):
            by_id: dict[str, dict[str, Any]] = {}
            order: list[str] = []
            for item in base:
                if isinstance(item, dict) and "id" in item:
                    iid = str(item["id"])
                    by_id[iid] = item
                    order.append(iid)
            for item in patch:
                iid = str(item["id"])
                if iid in by_id:
                    by_id[iid] = merge_grid_state(by_id[iid], item)
                else:
                    by_id[iid] = item
                    order.append(iid)
            return [by_id[iid] for iid in order]
        return patch
    return patch


def inspect_feed_availability(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Check how many GRID .zst feeds & ability supplements exist locally."""
    root = get_data_dir(data_dir)
    ds = load_dataset(root)

    val_indexed = [s for (t, _), s in ds.series.items() if t == "val"]
    lol_indexed = [s for (t, _), s in ds.series.items() if t == "lol"]
    val_present = sum(1 for s in val_indexed if s.file and (root / s.file).exists())
    lol_present = sum(1 for s in lol_indexed if s.file and (root / s.file).exists())
    supp_present = sum(
        1 for s in val_indexed if s.ability_supplement and (root / s.ability_supplement).exists()
    )

    return {
        "data_dir": str(root),
        "val_series_indexed": len(val_indexed),
        "val_zst_present": val_present,
        "lol_series_indexed": len(lol_indexed),
        "lol_zst_present": lol_present,
        "val_supplements_present": supp_present,
        "streaming_ready": (val_present + lol_present) > 0,
    }


def _extract_event_game_id(event: dict[str, Any], state: dict[str, Any] | None) -> str:
    target = event.get("target") or {}
    if target.get("type") == "game" and target.get("id"):
        return str(target["id"])
    partial = event.get("seriesState") or {}
    games = partial.get("games") or []
    if len(games) == 1 and isinstance(games[0], dict) and games[0].get("id"):
        return str(games[0]["id"])
    if state and state.get("games"):
        # Most recent active game
        return str(state["games"][-1].get("id", ""))
    return ""


def summarize_series_stream(
    title: str,
    series_id: str,
    *,
    data_dir: str | Path | None = None,
    feed_path: str | Path | None = None,
    supplement_path: str | Path | None = None,
) -> dict[str, Any]:
    """Stream a single GRID series .jsonl.zst (and optional VAL ability supplement) for deep telemetry."""
    title = title.lower()
    root = get_data_dir(data_dir)
    ds = load_dataset(root)
    s_info = ds.get_series(title, str(series_id))

    if feed_path is not None:
        fpath = Path(feed_path)
    elif s_info and s_info.file:
        fpath = root / s_info.file
    else:
        fpath = root / title / f"events_{series_id}_grid.jsonl.zst"

    if supplement_path is not None:
        spath: Path | None = Path(supplement_path)
    elif s_info and s_info.ability_supplement:
        spath = root / s_info.ability_supplement
    elif title == "val":
        spath = root / "val-ability-supplements" / f"{series_id}.jsonl.zst"
    else:
        spath = None

    if not fpath.exists():
        return {
            "status": "missing_local_zst",
            "title": title,
            "series_id": str(series_id),
            "expected_path": str(fpath),
            "message": (
                f"Feed {fpath.name} is not checked out locally (sparse metadata mode). "
                "Metadata, ratings, draft, and veto analytics remain fully operational."
            ),
        }

    # Optional VALORANT ability supplement lookup indexed by grid_event_id
    supplement_by_event: dict[str, dict[str, Any]] = {}
    if spath is not None and spath.exists():
        for row in stream_jsonl_zst(spath):
            if row.get("in_grid") and row.get("grid_event_id"):
                supplement_by_event[str(row["grid_event_id"])] = row

    session_count = 0
    envelopes_count = 0
    events_count = 0
    event_type_counts: Counter[str] = Counter()
    rolled_back_games: set[str] = set()
    state: dict[str, Any] = {}
    last_full_state: dict[str, Any] = {}

    # Tactical metrics keyed by game_id so rolled-back games (series-!started-game) are cleanly purged
    kills_by_game: dict[str, Counter[str]] = defaultdict(Counter)
    first_blood_by_game_round: dict[tuple[str, int], str] = {}
    round_winners: dict[tuple[str, int], str] = {}
    plants_by_game: dict[str, Counter[str]] = defaultdict(Counter)
    defuses_by_game: dict[str, Counter[str]] = defaultdict(Counter)
    objectives_by_game: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    multikills_by_game: dict[str, Counter[str]] = defaultdict(Counter)
    ability_casts_by_game: dict[str, Counter[str]] = defaultdict(Counter)
    supplement_joined_by_game: Counter[str] = Counter()
    stationary_by_game: Counter[str] = Counter()
    cast_positions_by_game: dict[str, list[dict[str, Any]]] = defaultdict(list)
    draft_actions_by_game: dict[str, list[dict[str, str]]] = defaultdict(list)
    current_round_by_game: dict[str, int] = defaultdict(int)

    player_to_team: dict[str, str] = {}

    def _purge_game(bad_gid: str) -> None:
        kills_by_game.pop(bad_gid, None)
        plants_by_game.pop(bad_gid, None)
        defuses_by_game.pop(bad_gid, None)
        objectives_by_game.pop(bad_gid, None)
        multikills_by_game.pop(bad_gid, None)
        ability_casts_by_game.pop(bad_gid, None)
        supplement_joined_by_game.pop(bad_gid, None)
        stationary_by_game.pop(bad_gid, None)
        cast_positions_by_game.pop(bad_gid, None)
        draft_actions_by_game.pop(bad_gid, None)
        for rk in [k for k in first_blood_by_game_round if k[0] == bad_gid]:
            first_blood_by_game_round.pop(rk, None)
        for rk in [k for k in round_winners if k[0] == bad_gid]:
            round_winners.pop(rk, None)

    def _refresh_player_teams(st: dict[str, Any]) -> None:
        for game in st.get("games") or []:
            for team in game.get("teams") or []:
                tname = str(team.get("name") or team.get("id") or "")
                for pl in team.get("players") or []:
                    if pl.get("id"):
                        player_to_team[str(pl["id"])] = tname

    for env in stream_jsonl_zst(fpath):
        envelopes_count += 1
        for ev in env.get("events") or []:
            events_count += 1
            etype = str(ev.get("type") or "")
            event_type_counts[etype] += 1

            if etype == "grid-started-feed":
                session_count += 1
                state = {}

            if ev.get("includesFullState") and ev.get("seriesState"):
                state = ev["seriesState"]
                last_full_state = state
                _refresh_player_teams(state)
            elif ev.get("seriesState"):
                state = merge_grid_state(state, ev["seriesState"])
                _refresh_player_teams(state)

            if etype == "series-!started-game":
                gid = str((ev.get("target") or {}).get("id") or "")
                if gid:
                    rolled_back_games.add(gid)
                    _purge_game(gid)
                continue

            gid = _extract_event_game_id(ev, state)
            if gid and gid in rolled_back_games:
                continue

            actor = ev.get("actor") or {}
            target = ev.get("target") or {}
            actor_id = str(actor.get("id") or "")
            actor_state = actor.get("state") or {}
            team_name = player_to_team.get(actor_id) or str(actor_state.get("teamId") or actor_state.get("name") or "")

            if etype == "game-started-round":
                current_round_by_game[gid] += 1

            round_num = current_round_by_game[gid]

            if etype == "player-killed-player":
                if team_name:
                    kills_by_game[gid][team_name] += 1
                    rk = (gid, round_num)
                    if rk not in first_blood_by_game_round:
                        first_blood_by_game_round[rk] = team_name

            elif etype == "team-won-round":
                wname = str(actor_state.get("name") or actor_id)
                if wname:
                    round_winners[(gid, round_num)] = wname

            elif etype == "player-completed-plantBomb" and team_name:
                plants_by_game[gid][team_name] += 1

            elif etype == "player-completed-defuseBomb" and team_name:
                defuses_by_game[gid][team_name] += 1

            elif etype == "player-multikilled-player" and team_name:
                multikills_by_game[gid][team_name] += 1

            elif etype.startswith("player-completed-slay") or etype == "player-destroyed-tower":
                if team_name:
                    obj_name = etype.replace("player-completed-", "").replace("player-destroyed-", "destroy_")
                    objectives_by_game[gid][team_name][obj_name] += 1

            elif etype in ("team-banned-character", "team-picked-character"):
                t_actor = str(actor_state.get("name") or actor_id)
                c_name = str((target.get("state") or {}).get("name") or target.get("id") or "")
                draft_actions_by_game[gid].append(
                    {"action": "ban" if "banned" in etype else "pick", "team": t_actor, "character": c_name}
                )

            elif etype == "player-used-ability":
                ab_id = str((target.get("state") or {}).get("name") or target.get("id") or "ability")
                ability_casts_by_game[gid][ab_id] += 1
                ev_id = str(ev.get("id") or "")
                if ev_id in supplement_by_event:
                    supplement_joined_by_game[gid] += 1
                    supp = supplement_by_event[ev_id]
                    interp = supp.get("interpolated") or {}
                    vel = interp.get("velocity") or {}
                    speed = (
                        float(vel.get("x", 0.0)) ** 2
                        + float(vel.get("y", 0.0)) ** 2
                        + float(vel.get("z", 0.0)) ** 2
                    ) ** 0.5
                    if speed < 15.0:
                        stationary_by_game[gid] += 1
                    if len(cast_positions_by_game[gid]) < 50:
                        cast_positions_by_game[gid].append(
                            {
                                "ability": supp.get("ability", ab_id),
                                "slot": supp.get("slot", ""),
                                "position": interp.get("position", {}),
                                "speed": round(speed, 2),
                            }
                        )

    kills_by_team: Counter[str] = Counter()
    for c in kills_by_game.values():
        kills_by_team.update(c)
    plants_by_team: Counter[str] = Counter()
    for c in plants_by_game.values():
        plants_by_team.update(c)
    defuses_by_team: Counter[str] = Counter()
    for c in defuses_by_game.values():
        defuses_by_team.update(c)
    multikills_by_team: Counter[str] = Counter()
    for c in multikills_by_game.values():
        multikills_by_team.update(c)
    objectives_by_team: dict[str, Counter[str]] = defaultdict(Counter)
    for g_objs in objectives_by_game.values():
        for tname, c in g_objs.items():
            objectives_by_team[tname].update(c)
    ability_casts: Counter[str] = Counter()
    for c in ability_casts_by_game.values():
        ability_casts.update(c)
    draft_actions: list[dict[str, str]] = []
    for acts in draft_actions_by_game.values():
        draft_actions.extend(acts)
    supplement_joined_casts = sum(supplement_joined_by_game.values())
    stationary_casts = sum(stationary_by_game.values())
    cast_positions: list[dict[str, Any]] = []
    for plist in cast_positions_by_game.values():
        cast_positions.extend(plist)

    first_blood_teams: Counter[str] = Counter()
    first_blood_conversions: Counter[str] = Counter()
    for rk, fb_team in first_blood_by_game_round.items():
        first_blood_teams[fb_team] += 1
        if round_winners.get(rk) == fb_team:
            first_blood_conversions[fb_team] += 1

    final_games: list[dict[str, Any]] = []
    for g in (last_full_state.get("games") or []):
        gid = str(g.get("id") or "")
        if gid in rolled_back_games:
            continue
        final_games.append(
            {
                "game_id": gid,
                "map": (g.get("map") or {}).get("name", ""),
                "scores": {t.get("name", t.get("id")): t.get("score", 0) for t in (g.get("teams") or [])},
            }
        )

    fb_summary = {
        t: {
            "first_bloods": cnt,
            "conversions": first_blood_conversions[t],
            "conversion_rate": round(first_blood_conversions[t] / cnt, 4) if cnt else 0.0,
        }
        for t, cnt in first_blood_teams.items()
    }

    return {
        "status": "available",
        "title": title,
        "series_id": str(series_id),
        "sessions": max(1, session_count),
        "envelopes": envelopes_count,
        "events": events_count,
        "rolled_back_games": sorted(rolled_back_games),
        "final_games": final_games,
        "top_event_types": event_type_counts.most_common(12),
        "kills_by_team": dict(kills_by_team),
        "first_blood_stats": fb_summary,
        "plants_by_team": dict(plants_by_team),
        "defuses_by_team": dict(defuses_by_team),
        "multikills_by_team": dict(multikills_by_team),
        "objectives_by_team": {t: dict(c) for t, c in objectives_by_team.items()},
        "draft_actions": draft_actions,
        "ability_telemetry": {
            "total_casts": sum(ability_casts.values()),
            "top_abilities": ability_casts.most_common(10),
            "supplement_joined_casts": supplement_joined_casts,
            "stationary_cast_rate": round(stationary_casts / supplement_joined_casts, 4)
            if supplement_joined_casts
            else 0.0,
            "sample_casts": cast_positions[:10],
        },
    }
