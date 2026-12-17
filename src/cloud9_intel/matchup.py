"""Series Matchup Analyzer, Exact Minimax Map-Veto Optimizer & Monte Carlo Simulator."""

from __future__ import annotations

import random
from collections import Counter
from functools import lru_cache
from typing import Any

from .data import Dataset, load_dataset
from .draft_engine import DraftEngine
from .ratings import RatingEngine


def exact_series_win_prob(map_probs: list[float], best_of: int = 3) -> float:
    """Exact DP probability of winning a best-of-N series given per-game win probabilities."""
    needed = (best_of // 2) + 1
    # dp[(wa, wb)] = probability of reaching score (wa, wb)
    dp: dict[tuple[int, int], float] = {(0, 0): 1.0}
    win_prob = 0.0
    for p in map_probs:
        next_dp: dict[tuple[int, int], float] = {}
        for (wa, wb), prob in dp.items():
            # Team A wins game
            if wa + 1 >= needed:
                win_prob += prob * p
            else:
                next_dp[(wa + 1, wb)] = next_dp.get((wa + 1, wb), 0.0) + prob * p
            # Team B wins game
            if wb + 1 < needed:
                next_dp[(wa, wb + 1)] = next_dp.get((wa, wb + 1), 0.0) + prob * (1.0 - p)
        dp = next_dp
    return win_prob


def solve_minimax_veto(
    map_probs: dict[str, float],
    *,
    best_of: int = 3,
    team_a_name: str = "Team A",
    team_b_name: str = "Team B",
) -> dict[str, Any]:
    """Solve exact game-theoretic optimal Bo3/Bo5 map veto over a 7-map pool.

    Bo3 standard sequence: A Ban, B Ban, A Pick, B Pick, A Ban, B Ban, Decider.
    Bo5 standard sequence: A Ban, B Ban, A Pick, B Pick, A Pick, B Pick, Decider.
    """
    maps = sorted(map_probs.keys())
    if len(maps) > 7:
        # Keep top 7 maps sorted by relevance/name if more than 7 passed
        maps = maps[:7]
    n = len(maps)
    if n < best_of:
        chosen = maps[:best_of] if maps else ["default"]
        probs = [map_probs.get(m, 0.5) for m in chosen]
        return {
            "pool": maps,
            "steps": [],
            "played_maps": chosen,
            "optimal_series_win_prob": round(exact_series_win_prob(probs, best_of), 4),
        }

    if best_of == 3:
        actions = [("A", "ban"), ("B", "ban"), ("A", "pick"), ("B", "pick"), ("A", "ban"), ("B", "ban")]
    elif best_of == 5:
        actions = [("A", "ban"), ("B", "ban"), ("A", "pick"), ("B", "pick"), ("A", "pick"), ("B", "pick")]
    else:
        raise ValueError(f"Unsupported best_of={best_of}; expected 3 or 5")

    if n < 7:
        # Trim middle bans if smaller custom pool
        actions = actions[: max(0, n - 1)]

    probs_arr = [map_probs[m] for m in maps]
    full_mask = (1 << n) - 1

    @lru_cache(maxsize=None)
    def _solve(step: int, rem_mask: int, picked_mask: int) -> tuple[float, tuple[int, ...]]:
        if step == len(actions):
            # Remaining bits in rem_mask are decider(s)
            deciders = [i for i in range(n) if (rem_mask >> i) & 1]
            picked = [i for i in range(n) if (picked_mask >> i) & 1]
            order_indices = picked + deciders[: max(1, best_of - len(picked))]
            val = exact_series_win_prob([probs_arr[i] for i in order_indices], best_of)
            return val, ()

        actor, kind = actions[step]
        maximizing = actor == "A"
        best_val = -1.0 if maximizing else 2.0
        best_seq: tuple[int, ...] = ()

        for i in range(n):
            if not ((rem_mask >> i) & 1):
                continue
            next_rem = rem_mask & ~(1 << i)
            next_picked = picked_mask | (1 << i) if kind == "pick" else picked_mask
            val, tail = _solve(step + 1, next_rem, next_picked)
            if (maximizing and val > best_val) or (not maximizing and val < best_val):
                best_val = val
                best_seq = (i, *tail)
        return best_val, best_seq

    opt_val, opt_seq = _solve(0, full_mask, 0)

    rem_mask = full_mask
    steps_out: list[dict[str, Any]] = []
    played_maps: list[str] = []
    for step_idx, idx in enumerate(opt_seq):
        actor, kind = actions[step_idx]
        m = maps[idx]
        rem_mask &= ~(1 << idx)
        if kind == "pick":
            played_maps.append(m)
        steps_out.append(
            {
                "step": step_idx + 1,
                "team": team_a_name if actor == "A" else team_b_name,
                "action": kind,
                "map": m,
                "team_a_map_win_prob": round(map_probs[m], 4),
            }
        )

    for i in range(n):
        if (rem_mask >> i) & 1:
            decider = maps[i]
            played_maps.append(decider)
            steps_out.append(
                {
                    "step": len(steps_out) + 1,
                    "team": "Decider",
                    "action": "decider",
                    "map": decider,
                    "team_a_map_win_prob": round(map_probs[decider], 4),
                }
            )
            break

    return {
        "pool": maps,
        "steps": steps_out,
        "played_maps": played_maps[:best_of],
        "optimal_series_win_prob": round(opt_val, 4),
    }


def simulate_series(
    map_probs: list[float],
    *,
    best_of: int = 3,
    n_sims: int = 5000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Monte Carlo + exact series simulation returning scoreline distribution."""
    rng = random.Random(seed)
    needed = (best_of // 2) + 1
    scores: Counter[str] = Counter()
    a_wins = 0

    for _ in range(n_sims):
        wa = 0
        wb = 0
        idx = 0
        while wa < needed and wb < needed:
            p = map_probs[idx] if idx < len(map_probs) else map_probs[-1]
            if rng.random() < p:
                wa += 1
            else:
                wb += 1
            idx += 1
        scores[f"{wa}-{wb}"] += 1
        if wa >= needed:
            a_wins += 1

    exact_prob = exact_series_win_prob(map_probs, best_of)
    mc_prob = a_wins / n_sims if n_sims else exact_prob
    score_dist = {
        k: round(v / n_sims, 4)
        for k, v in sorted(scores.items(), key=lambda kv: (-int(kv[0][0]), int(kv[0][2])))
    }
    return {
        "best_of": best_of,
        "n_sims": n_sims,
        "exact_win_prob": round(exact_prob, 4),
        "mc_win_prob": round(mc_prob, 4),
        "score_distribution": score_dist,
    }


def _active_val_map_pool(dataset: Dataset, team_a_id: str, team_b_id: str) -> list[str]:
    """Select the 7 most active recent VALORANT maps across the dataset & both teams."""
    recent_games = dataset.games_by_title.get("val", [])[-500:]
    counts: Counter[str] = Counter(g.map_name.lower() for g in recent_games if g.map_name)
    for tid in (team_a_id, team_b_id):
        for g in dataset.get_team_games("val", tid)[-30:]:
            if g.map_name:
                counts[g.map_name.lower()] += 2
    # Exclude non-competitive edge maps with tiny sample unless played by these teams
    top7 = [m for m, _ in counts.most_common(7)]
    return sorted(top7)


def analyze_matchup(
    title: str,
    team_a: str,
    team_b: str,
    *,
    best_of: int = 3,
    map_pool: list[str] | None = None,
    n_sims: int = 5000,
    data_dir: str | None = None,
    dataset: Dataset | None = None,
    ratings: RatingEngine | None = None,
    draft_engine: DraftEngine | None = None,
) -> dict[str, Any]:
    """Full matchup intelligence: ratings, H2H, map veto / side blueprint, simulation, and exploits."""
    ds = dataset or load_dataset(data_dir)
    title = title.lower()
    re = ratings or RatingEngine(ds, title)
    de = draft_engine or DraftEngine(ds, title, ratings=re)

    ra = re.get_team(team_a)
    rb = re.get_team(team_b)

    # Head-to-head history
    h2h_games = [
        g
        for g in ds.get_team_games(title, ra.team_id)
        if g.opponent_id(ra.team_id) == rb.team_id
    ]
    h2h_a_wins = sum(1 for g in h2h_games if g.winner_team_id == ra.team_id)
    h2h_series: dict[str, dict[str, Any]] = {}
    for g in h2h_games:
        s_info = ds.get_series(title, g.series_id)
        b = h2h_series.setdefault(
            g.series_id,
            {
                "series_id": g.series_id,
                "event": s_info.event if s_info else "",
                "date": g.started_at[:10] if g.started_at else "",
                "team_a_games": 0,
                "team_b_games": 0,
                "maps": [],
            },
        )
        if g.winner_team_id == ra.team_id:
            b["team_a_games"] += 1
        else:
            b["team_b_games"] += 1
        b["maps"].append(
            {
                "game_number": g.game_number,
                "map": g.map_name,
                "winner": ra.team_name if g.winner_team_id == ra.team_id else rb.team_name,
                "score": f"{g.team_score(ra.team_id)}-{g.team_score(rb.team_id)}",
            }
        )

    base_game_prob = re.pairwise_win_prob(ra.team_id, rb.team_id)

    exploits: list[str] = []
    map_breakdown: list[dict[str, Any]] = []
    veto_result: dict[str, Any] | None = None

    if title == "val":
        pool = [m.lower() for m in map_pool] if map_pool else _active_val_map_pool(ds, ra.team_id, rb.team_id)
        map_probs: dict[str, float] = {}
        for m in pool:
            p = re.pairwise_win_prob(ra.team_id, rb.team_id, map_name=m)
            map_probs[m] = p
            ma = ra.map_ratings.get(m)
            mb = rb.map_ratings.get(m)
            a_wr = ma.shrunk_win_rate if ma else ra.win_rate
            b_wr = mb.shrunk_win_rate if mb else rb.win_rate
            map_breakdown.append(
                {
                    "map": m,
                    "team_a_games": ma.games if ma else 0,
                    "team_a_wins": ma.wins if ma else 0,
                    "team_a_shrunk_wr": round(a_wr, 4),
                    "team_b_games": mb.games if mb else 0,
                    "team_b_wins": mb.wins if mb else 0,
                    "team_b_shrunk_wr": round(b_wr, 4),
                    "team_a_matchup_prob": round(p, 4),
                    "edge": round(a_wr - b_wr, 4),
                }
            )
        map_breakdown.sort(key=lambda x: -x["team_a_matchup_prob"])

        veto_result = solve_minimax_veto(
            map_probs,
            best_of=best_of,
            team_a_name=ra.team_name,
            team_b_name=rb.team_name,
        )
        series_map_probs = [map_probs[m] for m in veto_result["played_maps"]]
        sim = simulate_series(series_map_probs, best_of=best_of, n_sims=n_sims)

        # Map exploits
        best_map = map_breakdown[0]
        worst_map = map_breakdown[-1]
        if best_map["edge"] >= 0.08:
            exploits.append(
                f"Map Priority: {ra.team_name} holds a +{best_map['edge']:.1%} shrunk WR edge on "
                f"{best_map['map'].title()} ({best_map['team_a_wins']}/{best_map['team_a_games']} vs "
                f"{best_map['team_b_wins']}/{best_map['team_b_games']})."
            )
        if worst_map["edge"] <= -0.08:
            exploits.append(
                f"Permaban Alert: {rb.team_name} holds a +{abs(worst_map['edge']):.1%} edge on "
                f"{worst_map['map'].title()} — prioritize banning it early."
            )
    else:
        # LoL: Blue/Red side alternation model (Game 1 Blue to Team A, then loser picks Blue)
        p_blue = re.pairwise_win_prob(ra.team_id, rb.team_id, team_a_side="blue")
        p_red = re.pairwise_win_prob(ra.team_id, rb.team_id, team_a_side="red")
        lol_probs = [p_blue if idx % 2 == 0 else p_red for idx in range(best_of)]
        sim = simulate_series(lol_probs, best_of=best_of, n_sims=n_sims)
        map_breakdown = [
            {
                "map": "Summoner's Rift (Blue Side)",
                "team_a_matchup_prob": round(p_blue, 4),
                "team_a_side_wr": ra.side_splits.get("blue", {}).get("win_rate", 0.5),
                "team_b_side_wr": rb.side_splits.get("red", {}).get("win_rate", 0.5),
            },
            {
                "map": "Summoner's Rift (Red Side)",
                "team_a_matchup_prob": round(p_red, 4),
                "team_a_side_wr": ra.side_splits.get("red", {}).get("win_rate", 0.5),
                "team_b_side_wr": rb.side_splits.get("blue", {}).get("win_rate", 0.5),
            },
        ]

    # Side split vulnerability check
    for side, st_b in rb.side_splits.items():
        if st_b["games"] >= 6 and st_b["win_rate"] < 0.44:
            exploits.append(
                f"Side Vulnerability: {rb.team_name} struggles starting {side.title()} "
                f"({st_b['wins']}/{st_b['games']}, {st_b['win_rate']:.1%} WR)."
            )

    # Recent form delta
    if ra.recent_form_wr - rb.recent_form_wr >= 0.15:
        exploits.append(
            f"Momentum Edge: {ra.team_name} is {ra.recent_form_wr:.0%} over last {ra.recent_games} games "
            f"vs {rb.team_name}'s {rb.recent_form_wr:.0%}."
        )
    elif rb.recent_form_wr - ra.recent_form_wr >= 0.15:
        exploits.append(
            f"Form Warning: {rb.team_name} enters hot at {rb.recent_form_wr:.0%} over last {rb.recent_games} games."
        )

    # Opponent signature pick threat
    opp_pools = de.team_player_pools(rb.team_id)
    for pick in opp_pools["top_comfort_picks"][:3]:
        if pick["games"] >= 3 and pick["win_rate"] >= 0.60:
            exploits.append(
                f"Target Ban Threat: {pick['player_name']}'s {pick['character']} "
                f"({pick['wins']}/{pick['games']}, {pick['win_rate']:.0%} WR, comfort {pick['comfort_score']:.0f})."
            )

    return {
        "title": title,
        "best_of": best_of,
        "team_a": ra.to_dict(include_maps=True),
        "team_b": rb.to_dict(include_maps=True),
        "base_game_win_prob": round(base_game_prob, 4),
        "head_to_head": {
            "games": len(h2h_games),
            "team_a_wins": h2h_a_wins,
            "team_b_wins": len(h2h_games) - h2h_a_wins,
            "series": sorted(h2h_series.values(), key=lambda x: x["date"], reverse=True),
        },
        "map_breakdown": map_breakdown,
        "veto_plan": veto_result,
        "simulation": sim,
        "exploits": exploits,
    }
