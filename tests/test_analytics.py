"""Comprehensive tests for Cloud9 Tactical Intelligence & Draft Studio."""

from __future__ import annotations

import json
import threading
import urllib.request
from compression import zstd
from pathlib import Path

from cloud9_intel.cli import main as cli_main
from cloud9_intel.data import LOL_ROLES, VAL_ROLES, load_dataset
from cloud9_intel.dossier import generate_dossier
from cloud9_intel.draft_engine import DraftEngine
from cloud9_intel.grid_stream import (
    inspect_feed_availability,
    merge_grid_state,
    summarize_series_stream,
)
from cloud9_intel.matchup import analyze_matchup, exact_series_win_prob, simulate_series, solve_minimax_veto
from cloud9_intel.ratings import RatingEngine, wilson_ci
from cloud9_intel.server import create_server
from cloud9_intel.web_ui import export_standalone_html


def test_dataset_filtering_and_alias_resolution() -> None:
    ds = load_dataset()
    # Confirm invalid sessions and unfinished games were filtered out
    assert ds.invalid_session_count["val"] > 0
    assert ds.invalid_session_count["lol"] > 0
    assert all(g.session_valid and g.finished for g in ds.valid_games)

    # Alias resolution: Team Liquid -> Team Liquid Alienware (team_id 47363)
    tl = ds.resolve_team("lol", "Team Liquid")
    assert tl.team_id == "47363"
    assert tl.name == "Team Liquid Alienware"

    # Disambiguation for duplicate team names
    srg = ds.find_teams("val", "Shopify Rebellion Gold")
    assert len(srg) == 2

    # Empirical LoL role inference covers all 5 positions and new champions
    assert ds.get_character_role("lol", "Azir") == "Mid"
    assert ds.get_character_role("lol", "Yunara") == "Bot"
    assert ds.get_character_role("val", "tejo") == "Initiator"
    assert ds.get_character_role("val", "waylay") == "Duelist"
    assert ds.get_character_role("val", "veto") in VAL_ROLES
    assert ds.get_character_role("val", "miks") in VAL_ROLES


def test_ratings_bradley_terry_elo_symmetry_and_wilson() -> None:
    ds = load_dataset()
    re_val = RatingEngine(ds, "val")
    re_lol = RatingEngine(ds, "lol")

    c9_val = re_val.get_team("Cloud9")
    sen_val = re_val.get_team("Sentinels")
    assert c9_val.games == 45
    assert c9_val.wins == 23
    assert 1200 < c9_val.bt_elo < 1900

    # Pairwise symmetry without side bias
    p_ab = re_val.pairwise_win_prob(c9_val.team_id, sen_val.team_id)
    p_ba = re_val.pairwise_win_prob(sen_val.team_id, c9_val.team_id)
    assert abs((p_ab + p_ba) - 1.0) < 1e-6

    c9_lol = re_lol.get_team("Cloud9 Kia")
    assert c9_lol.games == 142
    assert c9_lol.wins == 90
    assert "blue" in c9_lol.side_splits and "red" in c9_lol.side_splits

    lo, hi = wilson_ci(10, 20)
    assert 0.0 < lo < 0.5 < hi < 1.0


def test_draft_engine_synergy_counters_and_recommendations() -> None:
    ds = load_dataset()

    # VALORANT draft recommendation with map awareness
    de_val = DraftEngine(ds, "val")
    rec_val = de_val.recommend(
        "Cloud9",
        "Sentinels",
        map_name="haven",
        our_picks=["Omen", "Sova"],
        opp_picks=["Jett", "Cypher"],
        phase="pick",
        top_k=5,
    )
    assert len(rec_val["recommendations"]) == 5
    rec_names = {r["character"].lower() for r in rec_val["recommendations"]}
    assert "omen" not in rec_names
    assert "sova" not in rec_names
    assert all(0.05 <= r["win_prob_after"] <= 0.95 for r in rec_val["recommendations"])
    assert all(r["rationale"] for r in rec_val["recommendations"])

    # LoL draft recommendation in auto 20-step mode + ban mode
    de_lol = DraftEngine(ds, "lol")
    rec_lol_pick = de_lol.recommend(
        "Cloud9 Kia",
        "FlyQuest",
        our_side="blue",
        bans=["Rumble", "Yone", "Azir", "Vi", "Kalista", "Skarner"],
        our_picks=["Gwen", "Xin Zhao"],
        opp_picks=["K'Sante", "Wukong", "Ahri"],
        phase="pick",
        top_k=5,
    )
    assert len(rec_lol_pick["recommendations"]) == 5
    # Should prioritize uncovered roles (Mid, Bot, Support)
    top_role = rec_lol_pick["recommendations"][0]["role"]
    assert top_role in set(LOL_ROLES) - {"Top", "Jungle"}

    rec_lol_ban = de_lol.recommend(
        "Cloud9 Kia",
        "Team Liquid Alienware",
        our_side="blue",
        phase="ban",
        top_k=5,
    )
    assert len(rec_lol_ban["recommendations"]) == 5
    assert rec_lol_ban["recommendations"][0]["action"] == "ban"
    assert rec_lol_ban["recommendations"][0]["win_prob_delta"] > 0

    # Synergy & counter sanity
    syn = de_lol.top_synergies("Azir", min_games=5, limit=5)
    assert len(syn) > 0
    ctr = de_lol.top_counters("Azir", min_games=5, limit=5)
    assert len(ctr["good_against"]) > 0 and len(ctr["weak_against"]) > 0


def test_matchup_exact_dp_veto_and_monte_carlo() -> None:
    # Analytical Bo3 check: p1*p2 + p1*(1-p2)*p3 + (1-p1)*p2*p3
    p1, p2, p3 = 0.60, 0.55, 0.50
    expected = p1 * p2 + p1 * (1 - p2) * p3 + (1 - p1) * p2 * p3
    assert abs(exact_series_win_prob([p1, p2, p3], best_of=3) - expected) < 1e-9

    sim = simulate_series([p1, p2, p3], best_of=3, n_sims=6000, seed=42)
    assert abs(sim["exact_win_prob"] - sim["mc_win_prob"]) < 0.025
    assert abs(sum(sim["score_distribution"].values()) - 1.0) < 1e-3

    # Minimax veto solver
    probs = {
        "haven": 0.72,
        "lotus": 0.65,
        "split": 0.58,
        "ascent": 0.50,
        "pearl": 0.42,
        "sunset": 0.35,
        "bind": 0.30,
    }
    veto = solve_minimax_veto(probs, best_of=3, team_a_name="Cloud9", team_b_name="Opponent")
    assert len(veto["played_maps"]) == 3
    assert len(veto["steps"]) == 7
    assert veto["steps"][0]["action"] == "ban"
    # Opponent will ban Cloud9's best map ('haven' or 'lotus'), Cloud9 bans worst ('bind' or 'sunset')
    assert veto["steps"][0]["map"] in ("bind", "sunset")

    # Real matchup check
    m_val = analyze_matchup("val", "Cloud9", "Sentinels", best_of=3)
    assert m_val["veto_plan"] is not None
    assert len(m_val["exploits"]) > 0

    m_lol = analyze_matchup("lol", "Cloud9 Kia", "FlyQuest", best_of=5)
    assert m_lol["simulation"]["best_of"] == 5


def test_grid_stream_synthetic_zst_and_ability_supplement(tmp_path: Path) -> None:
    # Verify graceful sparse-checkout detection on real data dir
    avail = inspect_feed_availability()
    assert avail["val_series_indexed"] == 857
    assert avail["lol_series_indexed"] == 745

    # Verify merge_grid_state preserves untouched fields and merges lists by ID
    base = {
        "games": [
            {
                "id": "g1",
                "map": {"name": "haven"},
                "teams": [{"id": "t1", "name": "Cloud9", "score": 5}],
            }
        ]
    }
    partial = {
        "games": [
            {
                "id": "g1",
                "teams": [{"id": "t1", "score": 6}],
            }
        ]
    }
    merged = merge_grid_state(base, partial)
    assert merged["games"][0]["map"]["name"] == "haven"
    assert merged["games"][0]["teams"][0]["name"] == "Cloud9"
    assert merged["games"][0]["teams"][0]["score"] == 6

    # Build a synthetic .jsonl.zst feed + ability supplement with a rolled-back game & valid game
    feed_path = tmp_path / "events_9999999_grid.jsonl.zst"
    supp_path = tmp_path / "9999999.jsonl.zst"

    envelopes = [
        {
            "id": "env1",
            "occurredAt": "2026-01-10T01:00:00Z",
            "seriesId": "9999999",
            "sequenceNumber": 1,
            "events": [
                {
                    "id": "e1",
                    "type": "grid-started-feed",
                    "actor": {"type": "grid", "id": "0"},
                    "action": "started",
                    "target": {"type": "feed", "id": "0"},
                    "includesFullState": True,
                    "seriesState": {
                        "games": [
                            {
                                "id": "g_bad",
                                "map": {"name": "split"},
                                "teams": [
                                    {"id": "79", "name": "Cloud9", "score": 0, "players": [{"id": "p1", "name": "OXY"}]},
                                    {"id": "1079", "name": "Sentinels", "score": 0, "players": [{"id": "p2", "name": "zekken"}]},
                                ],
                            }
                        ]
                    },
                },
                {
                    "id": "e2",
                    "type": "player-killed-player",
                    "actor": {"type": "player", "id": "p2", "state": {"name": "zekken"}},
                    "target": {"type": "player", "id": "p1", "state": {"name": "OXY"}},
                    "includesFullState": False,
                    "seriesState": {"games": [{"id": "g_bad"}]},
                },
                {
                    "id": "e3",
                    "type": "series-!started-game",
                    "actor": {"type": "series", "id": "9999999"},
                    "action": "!started",
                    "target": {"type": "game", "id": "g_bad"},
                    "includesFullState": False,
                },
            ],
        },
        {
            "id": "env2",
            "occurredAt": "2026-01-10T01:10:00Z",
            "seriesId": "9999999",
            "sequenceNumber": 2,
            "events": [
                {
                    "id": "e4",
                    "type": "series-started-game",
                    "actor": {"type": "series", "id": "9999999"},
                    "target": {"type": "game", "id": "g_good"},
                    "includesFullState": True,
                    "seriesState": {
                        "games": [
                            {
                                "id": "g_good",
                                "map": {"name": "haven"},
                                "teams": [
                                    {"id": "79", "name": "Cloud9", "score": 13, "players": [{"id": "p1", "name": "OXY"}]},
                                    {"id": "1079", "name": "Sentinels", "score": 9, "players": [{"id": "p2", "name": "zekken"}]},
                                ],
                            }
                        ]
                    },
                },
                {
                    "id": "e5",
                    "type": "game-started-round",
                    "target": {"type": "game", "id": "g_good"},
                    "includesFullState": False,
                },
                {
                    "id": "e6",
                    "type": "player-used-ability",
                    "actor": {"type": "player", "id": "p1"},
                    "target": {"type": "ability", "id": "tailwind", "state": {"name": "tailwind"}},
                    "includesFullState": False,
                },
                {
                    "id": "e7",
                    "type": "player-killed-player",
                    "actor": {"type": "player", "id": "p1"},
                    "target": {"type": "player", "id": "p2"},
                    "includesFullState": False,
                },
                {
                    "id": "e8",
                    "type": "player-completed-plantBomb",
                    "actor": {"type": "player", "id": "p1"},
                    "target": {"type": "bomb", "id": "spike"},
                    "includesFullState": False,
                },
                {
                    "id": "e9",
                    "type": "team-won-round",
                    "actor": {"type": "team", "id": "79", "state": {"name": "Cloud9"}},
                    "target": {"type": "round", "id": "1"},
                    "includesFullState": False,
                },
            ],
        },
    ]

    with zstd.open(feed_path, "wt", encoding="utf-8") as f:
        for env in envelopes:
            f.write(json.dumps(env) + "\n")

    supp_rows = [
        {
            "series_id": "9999999",
            "game_id": "g_good",
            "grid_event_id": "e6",
            "in_grid": True,
            "ability": "tailwind",
            "slot": "ABILITY_1",
            "interpolated": {"position": {"x": 100.0, "y": 200.0, "z": 50.0}, "velocity": {"x": 0.0, "y": 0.0, "z": 0.0}},
        }
    ]
    with zstd.open(supp_path, "wt", encoding="utf-8") as f:
        for row in supp_rows:
            f.write(json.dumps(row) + "\n")

    summary = summarize_series_stream(
        "val",
        "9999999",
        feed_path=feed_path,
        supplement_path=supp_path,
    )
    assert summary["status"] == "available"
    assert summary["rolled_back_games"] == ["g_bad"]
    # zekken's kill in g_bad was excluded
    assert summary["kills_by_team"] == {"Cloud9": 1}
    assert summary["first_blood_stats"]["Cloud9"]["conversion_rate"] == 1.0
    assert summary["plants_by_team"] == {"Cloud9": 1}
    assert summary["ability_telemetry"]["supplement_joined_casts"] == 1
    assert summary["ability_telemetry"]["stationary_cast_rate"] == 1.0


def test_http_server_endpoints() -> None:
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert "Cloud9 Tactical Intelligence" in html

        with urllib.request.urlopen(f"{base}/api/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["val_valid_games"] > 1900

        with urllib.request.urlopen(f"{base}/api/teams?title=lol") as r:
            teams = json.loads(r.read().decode("utf-8"))
            assert len(teams["teams"]) > 30

        with urllib.request.urlopen(f"{base}/api/matchup?title=val&team_a=Cloud9&team_b=Sentinels&format=3") as r:
            matchup = json.loads(r.read().decode("utf-8"))
            assert matchup["veto_plan"] is not None

        req = urllib.request.Request(
            f"{base}/api/draft/recommend",
            data=json.dumps(
                {
                    "title": "lol",
                    "our_team": "Cloud9 Kia",
                    "opp_team": "FlyQuest",
                    "our_side": "blue",
                    "our_picks": ["Azir"],
                    "opp_picks": ["Vi"],
                    "phase": "pick",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            draft_res = json.loads(r.read().decode("utf-8"))
            assert len(draft_res["recommendations"]) > 0
    finally:
        server.shutdown()
        server.server_close()


def test_dossier_cli_export_and_gitignore_safety(tmp_path: Path) -> None:
    dossier = generate_dossier("val", "Cloud9", "Sentinels", best_of=3)
    assert "Cloud9 Tactical Scouting Dossier" in dossier["markdown"]
    assert "Optimal Minimax Map-Veto Blueprint" in dossier["markdown"]

    html_out = tmp_path / "war_room.html"
    export_standalone_html(str(html_out))
    html_text = html_out.read_text(encoding="utf-8")
    assert "Cloud9 Tactical Intelligence" in html_text
    assert "Cloud9 Kia" in html_text
    # Ensure no raw GRID feed envelope markers are embedded
    assert "sequenceNumber" not in html_text
    assert "grid_event_id" not in html_text

    # CLI smoke test
    rc = cli_main(["rankings", "--title", "lol", "--limit", "5"])
    assert rc == 0

    # Verify .gitignore covers all prohibited data patterns from AGENTS.md
    gi = (Path(__file__).resolve().parents[1] / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("*.zst", "*.jsonl", "*.csv", "*.parquet", "*.sqlite", "*.duckdb", "derived/"):
        assert pattern in gi
