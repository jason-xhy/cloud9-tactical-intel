"""CLI entrypoint for Cloud9 Tactical Intelligence & Draft Studio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .data import load_dataset
from .dossier import generate_dossier
from .draft_engine import DraftEngine
from .grid_stream import inspect_feed_availability, summarize_series_stream
from .matchup import analyze_matchup
from .ratings import RatingEngine
from .server import run_server
from .web_ui import export_standalone_html


def _csv_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [x.strip() for x in raw.split(",") if x.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cloud9-intel",
        description="Cloud9 x JetBrains Sky's The Limit 2026 — Tactical Intelligence & Draft Studio",
    )
    parser.add_argument("--data-dir", default=None, help="Path to STL_DATA_DIR (default: ../cloud9-grid-starter)")
    sub = parser.add_subparsers(dest="command", required=True)

    # scout
    p_scout = sub.add_parser("scout", help="Scout a team's ratings, map pool, side splits, and player pools")
    p_scout.add_argument("--title", choices=["val", "lol"], default="val")
    p_scout.add_argument("--team", default="Cloud9")
    p_scout.add_argument("--json", action="store_true")

    # rankings
    p_rank = sub.add_parser("rankings", help="Show Bradley-Terry + Elo power rankings")
    p_rank.add_argument("--title", choices=["val", "lol"], default="val")
    p_rank.add_argument("--circuit", default=None)
    p_rank.add_argument("--min-games", type=int, default=4)
    p_rank.add_argument("--limit", type=int, default=15)
    p_rank.add_argument("--json", action="store_true")

    # matchup
    p_match = sub.add_parser("matchup", help="Run series simulation, Minimax map-veto, and exploit detection")
    p_match.add_argument("--title", choices=["val", "lol"], default="val")
    p_match.add_argument("--team-a", required=True)
    p_match.add_argument("--team-b", required=True)
    p_match.add_argument("--format", type=int, choices=[3, 5], default=3)
    p_match.add_argument("--sims", type=int, default=5000)
    p_match.add_argument("--json", action="store_true")

    # draft
    p_draft = sub.add_parser("draft", help="Interactive Pick/Ban recommender with synergy, counters, and comfort")
    p_draft.add_argument("--title", choices=["val", "lol"], default="val")
    p_draft.add_argument("--team", required=True)
    p_draft.add_argument("--opp", required=True)
    p_draft.add_argument("--side", default=None)
    p_draft.add_argument("--map", default=None)
    p_draft.add_argument("--bans", default="")
    p_draft.add_argument("--our-picks", default="")
    p_draft.add_argument("--opp-picks", default="")
    p_draft.add_argument("--phase", choices=["auto", "pick", "ban"], default="auto")
    p_draft.add_argument("--top-k", type=int, default=8)
    p_draft.add_argument("--json", action="store_true")

    # dossier
    p_dos = sub.add_parser("dossier", help="Generate full Opponent Scouting Dossier (Markdown / JSON)")
    p_dos.add_argument("--title", choices=["val", "lol"], default="val")
    p_dos.add_argument("--team-a", required=True)
    p_dos.add_argument("--team-b", required=True)
    p_dos.add_argument("--format", type=int, choices=[3, 5], default=3)
    p_dos.add_argument("--out", default=None, help="Optional output file path (.md or .json)")
    p_dos.add_argument("--json", action="store_true")

    # stream
    p_stream = sub.add_parser("stream", help="Stream a .jsonl.zst GRID event feed (+ ability supplement)")
    p_stream.add_argument("--title", choices=["val", "lol"], default="val")
    p_stream.add_argument("--series-id", default=None)
    p_stream.add_argument("--json", action="store_true")

    # serve
    p_serve = sub.add_parser("serve", help="Launch the interactive Web War-Room server")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)

    # export-report
    p_exp = sub.add_parser("export-report", help="Export offline aggregate standalone HTML War-Room")
    p_exp.add_argument("--out", default="derived/cloud9_war_room.html")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        run_server(host=args.host, port=args.port, data_dir=args.data_dir)
        return 0

    if args.command == "export-report":
        out = export_standalone_html(args.out, data_dir=args.data_dir)
        print(f"Exported standalone Cloud9 War-Room report -> {out}")
        return 0

    if args.command == "stream":
        if not args.series_id:
            status = inspect_feed_availability(args.data_dir)
            print(json.dumps(status, indent=2))
        else:
            res = summarize_series_stream(args.title, args.series_id, data_dir=args.data_dir)
            print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    ds = load_dataset(args.data_dir)

    if args.command == "scout":
        re = RatingEngine(ds, args.title)
        de = DraftEngine(ds, args.title, ratings=re)
        tr = re.get_team(args.team)
        pools = de.team_player_pools(tr.team_id)
        payload = {"rating": tr.to_dict(include_maps=True), "pools": pools}
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{tr.title.upper()}] {tr.team_name} ({tr.circuit}) | "
                f"BT-Elo {tr.bt_elo:.0f} | Elo {tr.elo:.0f} | "
                f"{tr.wins}/{tr.games} ({tr.win_rate:.1%}) | L10 {tr.recent_form_wr:.0%}"
            )
            for m, mr in tr.map_ratings.items():
                print(
                    f"  Map {m:10s}: {mr.wins:2d}/{mr.games:2d} "
                    f"(raw {mr.raw_win_rate:.1%}, shrunk {mr.shrunk_win_rate:.1%}, diff {mr.avg_round_diff:+.1f})"
                )
            for pl in pools["players"]:
                picks = ", ".join(
                    f"{p['character']}({p['wins']}/{p['games']}, C:{p['comfort_score']:.0f})"
                    for p in pl["signature_picks"][:4]
                )
                print(f"  {pl['player_name']:14s} [{pl['role']:9s}]: {picks}")
        return 0

    if args.command == "rankings":
        re = RatingEngine(ds, args.title)
        rows = re.leaderboard(min_games=args.min_games, circuit=args.circuit)[: args.limit]
        if args.json:
            print(json.dumps([r.to_dict(include_maps=False) for r in rows], indent=2))
        else:
            print(f"=== {args.title.upper()} Power Rankings ===")
            for idx, r in enumerate(rows, 1):
                print(
                    f"{idx:2d}. {r.team_name:24s} [{r.circuit:16s}] "
                    f"BT:{r.bt_elo:6.1f}  Elo:{r.elo:6.1f}  {r.wins:2d}-{r.games - r.wins:2d} ({r.win_rate:.1%})"
                )
        return 0

    if args.command == "matchup":
        res = analyze_matchup(
            args.title,
            args.team_a,
            args.team_b,
            best_of=args.format,
            n_sims=args.sims,
            dataset=ds,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            ta, tb = res["team_a"], res["team_b"]
            sim = res["simulation"]
            print(
                f"[{args.title.upper()} Bo{args.format}] {ta['team_name']} vs {tb['team_name']} -> "
                f"{ta['team_name']} Series Win%: {sim['exact_win_prob']:.1%} (MC: {sim['mc_win_prob']:.1%})"
            )
            print("  Score Distribution:", sim["score_distribution"])
            if res.get("veto_plan"):
                print("  Optimal Veto Sequence:")
                for st in res["veto_plan"]["steps"]:
                    print(
                        f"    {st['step']}. {st['team']:18s} {st['action'].upper():7s} "
                        f"{st['map']:10s} ({st['team_a_map_win_prob']:.1%})"
                    )
            for ex in res["exploits"]:
                print(f"  * {ex}")
        return 0

    if args.command == "draft":
        de = DraftEngine(ds, args.title)
        res = de.recommend(
            args.team,
            args.opp,
            our_side=args.side,
            map_name=args.map,
            bans=_csv_list(args.bans),
            our_picks=_csv_list(args.our_picks),
            opp_picks=_csv_list(args.opp_picks),
            phase=args.phase,
            top_k=args.top_k,
        )
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(
                f"[{args.title.upper()} Draft] {res['our_team']} vs {res['opp_team']} | "
                f"{res['step_label']} | Current Win%: {res['current_win_prob']:.1%}"
            )
            for idx, r in enumerate(res["recommendations"], 1):
                print(
                    f"  {idx}. {r['action'].upper()} {r['character']:14s} [{r['role']:10s}] "
                    f"-> {r['win_prob_after']:.1%} ({r['win_prob_delta']:+.1%}) | {r['rationale']}"
                )
        return 0

    if args.command == "dossier":
        res = generate_dossier(
            args.title,
            args.team_a,
            args.team_b,
            best_of=args.format,
            dataset=ds,
        )
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if args.json or out_path.suffix.lower() == ".json":
                out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
            else:
                out_path.write_text(res["markdown"], encoding="utf-8")
            print(f"Wrote scouting dossier -> {out_path}")
        elif args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(res["markdown"])
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
