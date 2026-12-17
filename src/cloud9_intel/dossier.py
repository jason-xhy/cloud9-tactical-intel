"""Comprehensive Opponent Scouting Dossier generator (Markdown + JSON)."""

from __future__ import annotations

from typing import Any

from .data import Dataset, load_dataset
from .draft_engine import DraftEngine
from .grid_stream import inspect_feed_availability, summarize_series_stream
from .matchup import analyze_matchup
from .ratings import RatingEngine


def generate_dossier(
    title: str,
    our_team: str,
    opp_team: str,
    *,
    best_of: int = 3,
    data_dir: str | None = None,
    dataset: Dataset | None = None,
) -> dict[str, Any]:
    """Generate a full tactical scouting dossier (structured data + formatted Markdown)."""
    ds = dataset or load_dataset(data_dir)
    title = title.lower()
    re = RatingEngine(ds, title)
    de = DraftEngine(ds, title, ratings=re)

    matchup = analyze_matchup(
        title,
        our_team,
        opp_team,
        best_of=best_of,
        dataset=ds,
        ratings=re,
        draft_engine=de,
    )
    our_pools = de.team_player_pools(matchup["team_a"]["team_id"])
    opp_pools = de.team_player_pools(matchup["team_b"]["team_id"])

    # Draft recommendations: top bans against opponent + top opening picks on best map/blue side
    best_map = matchup["veto_plan"]["played_maps"][0] if matchup.get("veto_plan") else None
    ban_recs = de.recommend(
        matchup["team_a"]["team_id"],
        matchup["team_b"]["team_id"],
        map_name=best_map,
        phase="ban",
        top_k=5,
    )
    pick_recs = de.recommend(
        matchup["team_a"]["team_id"],
        matchup["team_b"]["team_id"],
        map_name=best_map,
        phase="pick",
        top_k=6,
    )

    # Check if any opponent recent series .zst is present locally for live event telemetry
    feed_status = inspect_feed_availability(ds.data_dir)
    opp_recent_series = []
    seen_sid: set[str] = set()
    for g in reversed(ds.get_team_games(title, matchup["team_b"]["team_id"])):
        if g.series_id not in seen_sid:
            seen_sid.add(g.series_id)
            opp_recent_series.append(g.series_id)
            if len(opp_recent_series) >= 3:
                break

    stream_insights: list[dict[str, Any]] = []
    if feed_status["streaming_ready"]:
        for sid in opp_recent_series:
            res = summarize_series_stream(title, sid, data_dir=ds.data_dir)
            if res["status"] == "available":
                stream_insights.append(res)

    payload = {
        "title": title,
        "best_of": best_of,
        "matchup": matchup,
        "our_pools": our_pools,
        "opp_pools": opp_pools,
        "ban_priorities": ban_recs["recommendations"],
        "opening_picks": pick_recs["recommendations"],
        "feed_status": feed_status,
        "stream_insights": stream_insights,
    }
    payload["markdown"] = render_dossier_markdown(payload)
    return payload


def render_dossier_markdown(dossier: dict[str, Any]) -> str:
    """Render a structured scouting dossier into clean Markdown for coaches & judges."""
    m = dossier["matchup"]
    ta = m["team_a"]
    tb = m["team_b"]
    sim = m["simulation"]
    h2h = m["head_to_head"]
    title_label = "VALORANT" if dossier["title"] == "val" else "League of Legends"

    lines: list[str] = [
        f"# Cloud9 Tactical Scouting Dossier — {ta['team_name']} vs {tb['team_name']} ({title_label} Bo{dossier['best_of']})",
        "",
        "## 1. Executive Matchup Brief",
        f"- **Projected Series Win Probability ({ta['team_name']}):** **{sim['exact_win_prob']:.1%}** "
        f"(Monte Carlo {sim['n_sims']:,} sims: {sim['mc_win_prob']:.1%})",
        f"- **Single-Game Baseline Win Probability:** {m['base_game_win_prob']:.1%}",
        f"- **Ratings Comparison:** {ta['team_name']} (`BT-Elo {ta['bt_elo']:.0f}`, `Elo {ta['elo']:.0f}`, "
        f"{ta['wins']}/{ta['games']} = {ta['win_rate']:.1%}) vs {tb['team_name']} "
        f"(`BT-Elo {tb['bt_elo']:.0f}`, `Elo {tb['elo']:.0f}`, {tb['wins']}/{tb['games']} = {tb['win_rate']:.1%})",
        f"- **Recent Form (Last 10):** {ta['team_name']} `{ta['recent_form_wr']:.0%}` (streak {ta['streak']:+d}) "
        f"vs {tb['team_name']} `{tb['recent_form_wr']:.0%}` (streak {tb['streak']:+d})",
        f"- **Head-to-Head History:** {ta['team_name']} {h2h['team_a_wins']} - {h2h['team_b_wins']} {tb['team_name']} "
        f"across {h2h['games']} valid games",
        "",
        "### Scoreline Probability Distribution",
        "| Scoreline | Probability |",
        "|---|---:|",
    ]
    for score, prob in sim["score_distribution"].items():
        lines.append(f"| {ta['team_name']} {score} | {prob:.1%} |")

    lines.append("")
    lines.append("## 2. Tactical Exploits & Key Win Conditions")
    if m["exploits"]:
        for ex in m["exploits"]:
            lines.append(f"- {ex}")
    else:
        lines.append("- Even statistical profile across recent samples; prioritize comfort + side selection.")

    if m.get("veto_plan"):
        vp = m["veto_plan"]
        lines.extend(
            [
                "",
                "## 3. Optimal Minimax Map-Veto Blueprint",
                f"- **Optimal Expected Series Win Probability:** **{vp['optimal_series_win_prob']:.1%}**",
                f"- **Projected Played Maps:** {' -> '.join(x.title() for x in vp['played_maps'])}",
                "",
                "| Step | Team | Action | Map | Projected Map Win% |",
                "|---:|---|---|---|---:|",
            ]
        )
        for st in vp["steps"]:
            lines.append(
                f"| {st['step']} | {st['team']} | {st['action'].upper()} | "
                f"{st['map'].title()} | {st['team_a_map_win_prob']:.1%} |"
            )

        lines.extend(
            [
                "",
                "### Full Map Pool Breakdown",
                f"| Map | {ta['team_name']} (Shrunk WR) | {tb['team_name']} (Shrunk WR) | Matchup Prob | Edge |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for mb in m["map_breakdown"]:
            lines.append(
                f"| {mb['map'].title()} | {mb['team_a_wins']}/{mb['team_a_games']} ({mb['team_a_shrunk_wr']:.1%}) | "
                f"{mb['team_b_wins']}/{mb['team_b_games']} ({mb['team_b_shrunk_wr']:.1%}) | "
                f"{mb['team_a_matchup_prob']:.1%} | {mb['edge']:+.1%} |"
            )
    else:
        lines.extend(
            [
                "",
                "## 3. Side Selection Blueprint (Summoner's Rift)",
                "| Side | Matchup Win Prob |",
                "|---|---:|",
            ]
        )
        for mb in m["map_breakdown"]:
            lines.append(f"| {mb['map']} | {mb['team_a_matchup_prob']:.1%} |")

    lines.extend(
        [
            "",
            f"## 4. Opponent Roster & Signature Pools ({tb['team_name']})",
            "| Player | Role | Games | Top Signature Picks (W/G, WR, Comfort) |",
            "|---|---|---:|---|",
        ]
    )
    for pl in dossier["opp_pools"]["players"]:
        picks_str = ", ".join(
            f"{p['character']} ({p['wins']}/{p['games']}, {p['win_rate']:.0%}, {p['comfort_score']:.0f})"
            for p in pl["signature_picks"][:4]
        )
        lines.append(f"| {pl['player_name']} | {pl['role']} | {pl['games']} | {picks_str} |")

    lines.extend(
        [
            "",
            "## 5. Draft Blueprint: Priority Bans & Opening Picks",
            "### Top Target Bans",
        ]
    )
    for b in dossier["ban_priorities"]:
        lines.append(f"- **BAN {b['character']}** ({b['role']}, Threat `{b['score']:.1f}`): {b['rationale']}")

    lines.append("")
    lines.append("### Top Opening / Priority Picks")
    for p in dossier["opening_picks"]:
        lines.append(
            f"- **PICK {p['character']}** ({p['role']}, `{p['win_prob_after']:.1%}` win prob, "
            f"`{p['win_prob_delta']:+.1%}` delta): {p['rationale']}"
        )

    fs = dossier["feed_status"]
    lines.extend(
        [
            "",
            "## 6. GRID Event Stream Telemetry Status",
            f"- Local `.zst` feeds indexed: VAL `{fs['val_zst_present']}/{fs['val_series_indexed']}`, "
            f"LoL `{fs['lol_zst_present']}/{fs['lol_series_indexed']}`, "
            f"Ability Supplements `{fs['val_supplements_present']}`.",
        ]
    )
    if dossier["stream_insights"]:
        for si in dossier["stream_insights"]:
            lines.append(
                f"- Series `{si['series_id']}`: `{si['events']:,}` events streamed, "
                f"FB stats={si['first_blood_stats']}, ability casts={si['ability_telemetry']['total_casts']}"
            )
    else:
        lines.append(
            "- *Sparse metadata mode active locally; stream any `.jsonl.zst` feed on demand via `cloud9-intel stream`.*"
        )

    return "\n".join(lines) + "\n"
