"""Time-decayed Elo, Bradley-Terry MLE, and Bayesian Shrinkage team & map ratings."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .data import Dataset, GameRecord, TeamInfo, load_dataset


def wilson_ci(wins: float, total: float, z: float = 1.645) -> tuple[float, float]:
    """Wilson score confidence interval (lower, upper) in [0, 1]."""
    if total <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, wins / total))
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def wilson_lower(wins: float, total: float, z: float = 1.2816) -> float:
    """Lower bound of Wilson score interval (default ~90% one-sided / 80% two-sided)."""
    return wilson_ci(wins, total, z=z)[0]


def recency_weight(dt: datetime | None, ref_dt: datetime, half_life_days: float = 120.0) -> float:
    """Exponential time decay weight in (0, 1]."""
    if dt is None or half_life_days <= 0:
        return 1.0
    age_days = max(0.0, (ref_dt - dt).total_seconds() / 86400.0)
    return math.exp(-math.log(2.0) * age_days / half_life_days)


def extract_circuit(events: tuple[str, ...]) -> str:
    """Infer primary competitive circuit label from a team's event list."""
    joined = " | ".join(events)
    if "VCT Americas" in joined:
        return "VCT Americas"
    if "VALORANT Masters" in joined:
        return "VCT Masters"
    if "Game Changers" in joined:
        for ev in events:
            if "Game Changers" in ev:
                return ev.split(" - ")[0].strip()
        return "Game Changers"
    for prefix in ("LCK", "LEC", "LCS", "LTA North", "LTA South", "LTA Cross-Conference"):
        if prefix in joined:
            return prefix
    if events:
        return events[-1].split(" - ")[0].strip()
    return "Other"


@dataclass(frozen=True)
class MapRating:
    map_name: str
    games: int
    wins: int
    raw_win_rate: float
    shrunk_win_rate: float
    weighted_games: float
    weighted_win_rate: float
    avg_round_diff: float
    avg_opp_elo: float
    wilson_low: float
    wilson_high: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "map_name": self.map_name,
            "games": self.games,
            "wins": self.wins,
            "raw_win_rate": round(self.raw_win_rate, 4),
            "shrunk_win_rate": round(self.shrunk_win_rate, 4),
            "weighted_games": round(self.weighted_games, 2),
            "weighted_win_rate": round(self.weighted_win_rate, 4),
            "avg_round_diff": round(self.avg_round_diff, 2),
            "avg_opp_elo": round(self.avg_opp_elo, 1),
            "wilson_low": round(self.wilson_low, 4),
            "wilson_high": round(self.wilson_high, 4),
        }


@dataclass(frozen=True)
class TeamRating:
    title: str
    team_id: str
    team_name: str
    circuit: str
    series_count: int
    games: int
    wins: int
    win_rate: float
    elo: float
    bt_strength: float
    bt_elo: float
    recent_form_wr: float
    recent_games: int
    streak: int
    elo_trend_10: float
    side_splits: dict[str, dict[str, Any]]
    map_ratings: dict[str, MapRating]

    def to_dict(self, include_maps: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "title": self.title,
            "team_id": self.team_id,
            "team_name": self.team_name,
            "circuit": self.circuit,
            "series_count": self.series_count,
            "games": self.games,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "elo": round(self.elo, 1),
            "bt_strength": round(self.bt_strength, 4),
            "bt_elo": round(self.bt_elo, 1),
            "recent_form_wr": round(self.recent_form_wr, 4),
            "recent_games": self.recent_games,
            "streak": self.streak,
            "elo_trend_10": round(self.elo_trend_10, 1),
            "side_splits": self.side_splits,
        }
        if include_maps:
            data["map_ratings"] = {m: mr.to_dict() for m, mr in self.map_ratings.items()}
        return data


class RatingEngine:
    """Computes Elo, Bradley-Terry, side splits, and Bayesian-shrunk map ratings."""

    def __init__(
        self,
        dataset: Dataset,
        title: str,
        *,
        half_life_days: float = 120.0,
        bt_prior_games: float = 2.5,
        map_prior_games: float = 4.0,
    ) -> None:
        self.dataset = dataset
        self.title = title.lower()
        self.half_life_days = half_life_days
        self.bt_prior_games = bt_prior_games
        self.map_prior_games = map_prior_games
        self.team_ratings: dict[str, TeamRating] = {}
        self.global_side_wr: dict[str, float] = {}
        self._fit()

    def _fit(self) -> None:
        games = self.dataset.games_by_title.get(self.title, [])
        ref_dt = self.dataset.reference_dt[self.title]

        # 1. Chronological Elo with margin-of-victory adjustment
        elo: dict[str, float] = defaultdict(lambda: 1500.0)
        elo_history: dict[str, list[float]] = defaultdict(list)
        team_game_list: dict[str, list[GameRecord]] = defaultdict(list)
        side_totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])  # wins, games

        # Weighted pairwise matrix for Bradley-Terry
        w_wins: dict[str, float] = defaultdict(float)
        pair_w: dict[tuple[str, str], float] = defaultdict(float)
        opponents_of: dict[str, set[str]] = defaultdict(set)
        active_teams: set[str] = set()

        for g in games:
            t1, t2 = g.team1_id, g.team2_id
            w_id = g.winner_team_id
            if not w_id or w_id not in (t1, t2):
                continue

            active_teams.add(t1)
            active_teams.add(t2)
            team_game_list[t1].append(g)
            team_game_list[t2].append(g)

            # Track global side win rates
            if g.team1_side:
                side_totals[g.team1_side][1] += 1.0
                if w_id == t1:
                    side_totals[g.team1_side][0] += 1.0
            if g.team2_side:
                side_totals[g.team2_side][1] += 1.0
                if w_id == t2:
                    side_totals[g.team2_side][0] += 1.0

            # Elo update
            r1, r2 = elo[t1], elo[t2]
            exp1 = 1.0 / (1.0 + 10.0 ** ((r2 - r1) / 400.0))
            actual1 = 1.0 if w_id == t1 else 0.0
            diff = abs(g.team1_score - g.team2_score)
            if self.title == "val":
                mov = min(1.45, 0.85 + 0.12 * math.sqrt(diff))
            else:
                mov = min(1.30, 0.90 + 0.06 * math.sqrt(diff))
            k = 28.0 * mov
            delta = k * (actual1 - exp1)
            elo[t1] = r1 + delta
            elo[t2] = r2 - delta
            elo_history[t1].append(elo[t1])
            elo_history[t2].append(elo[t2])

            # Bradley-Terry time-decayed counts
            wt = recency_weight(g.started_dt, ref_dt, self.half_life_days)
            l_id = t2 if w_id == t1 else t1
            w_wins[w_id] += wt
            pair_w[(t1, t2)] += wt
            pair_w[(t2, t1)] += wt
            opponents_of[t1].add(t2)
            opponents_of[t2].add(t1)

        self.global_side_wr = {
            side: (v[0] / v[1] if v[1] > 0 else 0.5) for side, v in side_totals.items()
        }

        # 2. Bradley-Terry MM algorithm with Bayesian anchor (prior_games vs strength=1.0)
        strength: dict[str, float] = {tid: 1.0 for tid in active_teams}
        prior = self.bt_prior_games
        for _ in range(45):
            new_strength: dict[str, float] = {}
            for tid in active_teams:
                num = w_wins[tid] + 0.5 * prior
                denom = prior / (strength[tid] + 1.0)
                for opp in opponents_of[tid]:
                    denom += pair_w[(tid, opp)] / (strength[tid] + strength[opp])
                new_strength[tid] = num / denom if denom > 0 else 1.0
            # Normalize geometric mean to 1.0
            if active_teams:
                log_mean = sum(math.log(max(1e-9, s)) for s in new_strength.values()) / len(active_teams)
                scale = math.exp(log_mean)
                strength = {tid: s / scale for tid, s in new_strength.items()}

        # 3. Build TeamRating objects
        for tid in active_teams:
            tinfo: TeamInfo | None = self.dataset.teams.get((self.title, tid))
            tname = tinfo.name if tinfo else tid
            circuit = extract_circuit(tinfo.events) if tinfo else "Other"
            tgames = team_game_list[tid]
            n_games = len(tgames)
            n_wins = sum(1 for g in tgames if g.winner_team_id == tid)
            overall_wr = n_wins / n_games if n_games else 0.5

            # Recent form (last 10 games) & current win/loss streak
            recent = tgames[-10:]
            recent_wins = sum(1 for g in recent if g.winner_team_id == tid)
            recent_wr = recent_wins / len(recent) if recent else 0.5

            streak = 0
            for g in reversed(tgames):
                won = g.winner_team_id == tid
                if streak == 0:
                    streak = 1 if won else -1
                elif (streak > 0 and won) or (streak < 0 and not won):
                    streak += 1 if won else -1
                else:
                    break

            hist = elo_history[tid]
            elo_trend_10 = hist[-1] - hist[max(0, len(hist) - 11)] if len(hist) >= 2 else 0.0

            # Side splits
            side_agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for g in tgames:
                s = g.team_side(tid)
                if not s:
                    continue
                side_agg[s][1] += 1
                if g.winner_team_id == tid:
                    side_agg[s][0] += 1
            side_splits = {}
            for s, (sw, sg) in sorted(side_agg.items()):
                lo, hi = wilson_ci(sw, sg)
                side_splits[s] = {
                    "games": sg,
                    "wins": sw,
                    "win_rate": round(sw / sg, 4) if sg else 0.5,
                    "wilson_low": round(lo, 4),
                    "wilson_high": round(hi, 4),
                }

            # Map ratings with Bayesian shrinkage toward team overall WR blended with 0.5
            prior_center = 0.65 * overall_wr + 0.35 * 0.5
            map_agg: dict[str, dict[str, float]] = defaultdict(
                lambda: {"games": 0.0, "wins": 0.0, "w_games": 0.0, "w_wins": 0.0, "rdiff": 0.0, "opp_elo": 0.0}
            )
            for g in tgames:
                m = g.map_name
                if not m:
                    continue
                wt = recency_weight(g.started_dt, ref_dt, self.half_life_days)
                won = 1.0 if g.winner_team_id == tid else 0.0
                opp_id = g.opponent_id(tid)
                opp_elo_val = elo.get(opp_id, 1500.0)
                rdiff = float(g.team_score(tid) - g.team_score(opp_id))
                bucket = map_agg[m]
                bucket["games"] += 1.0
                bucket["wins"] += won
                bucket["w_games"] += wt
                bucket["w_wins"] += wt * won
                bucket["rdiff"] += rdiff
                bucket["opp_elo"] += opp_elo_val

            map_ratings: dict[str, MapRating] = {}
            for m, st in sorted(map_agg.items(), key=lambda kv: (-kv[1]["games"], kv[0])):
                cnt = int(st["games"])
                mwins = int(st["wins"])
                raw_wr = mwins / cnt if cnt else prior_center
                w_wr = st["w_wins"] / st["w_games"] if st["w_games"] > 0 else raw_wr
                avg_opp = st["opp_elo"] / cnt if cnt else 1500.0
                # Opponent quality adjustment: +0.02 per +100 avg opponent Elo above 1500 (bounded)
                opp_adj = max(-0.08, min(0.08, ((avg_opp - 1500.0) / 400.0) * 0.12))
                shrunk_wr = (
                    (st["w_wins"] + self.map_prior_games * prior_center)
                    / (st["w_games"] + self.map_prior_games)
                ) + opp_adj * min(1.0, cnt / 4.0)
                shrunk_wr = max(0.05, min(0.95, shrunk_wr))
                lo, hi = wilson_ci(mwins, cnt)
                map_ratings[m] = MapRating(
                    map_name=m,
                    games=cnt,
                    wins=mwins,
                    raw_win_rate=raw_wr,
                    shrunk_win_rate=shrunk_wr,
                    weighted_games=st["w_games"],
                    weighted_win_rate=w_wr,
                    avg_round_diff=st["rdiff"] / cnt if cnt else 0.0,
                    avg_opp_elo=avg_opp,
                    wilson_low=lo,
                    wilson_high=hi,
                )

            bt_s = strength[tid]
            bt_elo_val = 1500.0 + 400.0 * math.log10(max(1e-6, bt_s))
            series_ids = {g.series_id for g in tgames}
            self.team_ratings[tid] = TeamRating(
                title=self.title,
                team_id=tid,
                team_name=tname,
                circuit=circuit,
                series_count=tinfo.series_count if tinfo else len(series_ids),
                games=n_games,
                wins=n_wins,
                win_rate=overall_wr,
                elo=elo[tid],
                bt_strength=bt_s,
                bt_elo=bt_elo_val,
                recent_form_wr=recent_wr,
                recent_games=len(recent),
                streak=streak,
                elo_trend_10=elo_trend_10,
                side_splits=side_splits,
                map_ratings=map_ratings,
            )

    def get_team(self, query_or_id: str) -> TeamRating:
        team = self.dataset.resolve_team(self.title, query_or_id)
        if team.team_id not in self.team_ratings:
            raise ValueError(f"No valid finished games found for {team.name!r} ({self.title})")
        return self.team_ratings[team.team_id]

    def leaderboard(self, *, min_games: int = 4, circuit: str | None = None, sort_by: str = "bt_elo") -> list[TeamRating]:
        rows = [r for r in self.team_ratings.values() if r.games >= min_games]
        if circuit:
            cf = circuit.lower()
            rows = [r for r in rows if cf in r.circuit.lower()]
        if sort_by == "elo":
            rows.sort(key=lambda r: (-r.elo, -r.win_rate))
        elif sort_by == "win_rate":
            rows.sort(key=lambda r: (-r.win_rate, -r.games))
        else:
            rows.sort(key=lambda r: (-r.bt_elo, -r.elo))
        return rows

    def pairwise_win_prob(
        self,
        team_a_id: str,
        team_b_id: str,
        *,
        map_name: str | None = None,
        team_a_side: str | None = None,
    ) -> float:
        """Calibrated win probability for Team A vs Team B using Bradley-Terry + Elo + Map + Side."""
        ra = self.team_ratings[team_a_id]
        rb = self.team_ratings[team_b_id]

        # Blend Bradley-Terry probability (65%) and Elo probability (35%)
        bt_prob = ra.bt_strength / (ra.bt_strength + rb.bt_strength)
        elo_prob = 1.0 / (1.0 + 10.0 ** ((rb.elo - ra.elo) / 400.0))
        base_prob = 0.65 * bt_prob + 0.35 * elo_prob

        # Recent form gentle nudge (max ~ +/- 3.5%)
        form_diff = ra.recent_form_wr - rb.recent_form_wr
        base_logit = math.log(max(1e-4, base_prob) / max(1e-4, 1.0 - base_prob))
        logit = base_logit + 0.35 * form_diff

        # Map-specific differential (for VALORANT)
        if map_name:
            ma = ra.map_ratings.get(map_name.lower())
            mb = rb.map_ratings.get(map_name.lower())
            wr_a = ma.shrunk_win_rate if ma else (0.65 * ra.win_rate + 0.35 * 0.5)
            wr_b = mb.shrunk_win_rate if mb else (0.65 * rb.win_rate + 0.35 * 0.5)
            # Logit offset relative to each team's baseline
            logit_a = math.log(wr_a / (1.0 - wr_a)) - math.log(max(0.05, min(0.95, ra.win_rate)) / (1.0 - max(0.05, min(0.95, ra.win_rate))))
            logit_b = math.log(wr_b / (1.0 - wr_b)) - math.log(max(0.05, min(0.95, rb.win_rate)) / (1.0 - max(0.05, min(0.95, rb.win_rate))))
            logit += 0.75 * (logit_a - logit_b)

        # Side bias adjustment (e.g., LoL blue side ~53% vs red ~47%)
        if team_a_side and team_a_side in self.global_side_wr:
            side_wr = self.global_side_wr[team_a_side]
            logit += 0.65 * (math.log(side_wr / (1.0 - side_wr)))

        prob = 1.0 / (1.0 + math.exp(-max(-4.0, min(4.0, logit))))
        return max(0.05, min(0.95, prob))


def compute_ratings(
    title: str,
    data_dir: str | None = None,
    *,
    half_life_days: float = 120.0,
) -> RatingEngine:
    """Convenience constructor for RatingEngine."""
    ds = load_dataset(data_dir)
    return RatingEngine(ds, title, half_life_days=half_life_days)
