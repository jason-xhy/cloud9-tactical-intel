"""Draft Intelligence Engine: Synergy, Counters, Player Comfort & Pick/Ban Recommender."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from .data import LOL_ROLES, VAL_ROLES, Dataset, GameRecord, RosterEntry, load_dataset
from .ratings import RatingEngine, recency_weight, wilson_lower


def _sigmoid(x: float) -> float:
    x = max(-8.0, min(8.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _logit(p: float) -> float:
    p = max(0.02, min(0.98, p))
    return math.log(p / (1.0 - p))


# Standard 20-step LoL pro draft sequence: (side, action)
LOL_DRAFT_ORDER: tuple[tuple[str, str], ...] = (
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "pick"),
    ("red", "pick"),
    ("red", "pick"),
    ("blue", "pick"),
    ("blue", "pick"),
    ("red", "pick"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "ban"),
    ("blue", "ban"),
    ("red", "pick"),
    ("blue", "pick"),
    ("blue", "pick"),
    ("red", "pick"),
)


@dataclass(frozen=True)
class CharacterMeta:
    name: str
    role: str
    games: int
    wins: int
    pick_rate: float
    raw_win_rate: float
    shrunk_win_rate: float
    wilson_low: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "games": self.games,
            "wins": self.wins,
            "pick_rate": round(self.pick_rate, 4),
            "raw_win_rate": round(self.raw_win_rate, 4),
            "shrunk_win_rate": round(self.shrunk_win_rate, 4),
            "wilson_low": round(self.wilson_low, 4),
        }


@dataclass(frozen=True)
class PlayerPickStat:
    player_id: str
    player_name: str
    player_role: str
    character: str
    character_role: str
    games: int
    wins: int
    win_rate: float
    wilson_low: float
    weighted_games: float
    recent_wr: float
    comfort_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "player_name": self.player_name,
            "player_role": self.player_role,
            "character": self.character,
            "character_role": self.character_role,
            "games": self.games,
            "wins": self.wins,
            "win_rate": round(self.win_rate, 4),
            "wilson_low": round(self.wilson_low, 4),
            "weighted_games": round(self.weighted_games, 2),
            "recent_wr": round(self.recent_wr, 4),
            "comfort_score": round(self.comfort_score, 1),
        }


class DraftEngine:
    """Computes character meta, synergy/counter matrices, player comfort, and draft recommendations."""

    def __init__(
        self,
        dataset: Dataset,
        title: str,
        ratings: RatingEngine | None = None,
        *,
        shrinkage_k: float = 12.0,
        half_life_days: float = 120.0,
    ) -> None:
        self.dataset = dataset
        self.title = title.lower()
        self.ratings = ratings or RatingEngine(dataset, self.title, half_life_days=half_life_days)
        self.shrinkage_k = shrinkage_k
        self.half_life_days = half_life_days

        self.total_team_games = 0
        self.char_display: dict[str, str] = {}
        self.char_meta: dict[str, CharacterMeta] = {}
        self.char_map_stats: dict[tuple[str, str], tuple[int, int, float]] = {}  # (char_l, map_l) -> (games, wins, shrunk_wr)
        self.map_total_team_games: dict[str, int] = defaultdict(int)

        # Pairwise matrices keyed by canonical lower-case names
        self.synergy_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [wins, games]
        self.counter_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # (char, enemy) -> [wins_of_char, games]
        self.lane_counter_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])

        self._fit()

    def _fit(self) -> None:
        games = self.dataset.games_by_title.get(self.title, [])
        char_counts: Counter[str] = Counter()
        char_wins: Counter[str] = Counter()
        char_map_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # [wins, games]

        for (t, cname_l), info in self.dataset.characters_by_name.items():
            if t == self.title:
                self.char_display[cname_l] = info.name

        for g in games:
            w_id = g.winner_team_id
            if not w_id:
                continue
            r1 = self.dataset.rosters_by_game_team.get((*g.game_key, g.team1_id), [])
            r2 = self.dataset.rosters_by_game_team.get((*g.game_key, g.team2_id), [])
            if not r1 or not r2:
                continue

            map_l = g.map_name.lower()
            for tid, entries in ((g.team1_id, r1), (g.team2_id, r2)):
                won = 1 if w_id == tid else 0
                self.total_team_games += 1
                self.map_total_team_games[map_l] += 1
                seen_chars: list[str] = []
                for e in entries:
                    cl = e.character_name.lower()
                    self.char_display.setdefault(cl, e.character_name)
                    char_counts[cl] += 1
                    char_wins[cl] += won
                    char_map_counts[(cl, map_l)][1] += 1
                    char_map_counts[(cl, map_l)][0] += won
                    if cl not in seen_chars:
                        seen_chars.append(cl)
                # Synergy pairs
                for i in range(len(seen_chars)):
                    for j in range(i + 1, len(seen_chars)):
                        a, b = seen_chars[i], seen_chars[j]
                        pair = (a, b) if a <= b else (b, a)
                        self.synergy_counts[pair][1] += 1
                        self.synergy_counts[pair][0] += won

            # Counter pairs (team1 vs team2)
            for e1 in r1:
                c1 = e1.character_name.lower()
                w1 = 1 if w_id == g.team1_id else 0
                for e2 in r2:
                    c2 = e2.character_name.lower()
                    if c1 == c2:
                        continue
                    self.counter_counts[(c1, c2)][1] += 1
                    self.counter_counts[(c1, c2)][0] += w1
                    self.counter_counts[(c2, c1)][1] += 1
                    self.counter_counts[(c2, c1)][0] += 1 - w1
                    if (
                        self.title == "lol"
                        and e1.inferred_role
                        and e1.inferred_role == e2.inferred_role
                    ):
                        self.lane_counter_counts[(c1, c2)][1] += 1
                        self.lane_counter_counts[(c1, c2)][0] += w1
                        self.lane_counter_counts[(c2, c1)][1] += 1
                        self.lane_counter_counts[(c2, c1)][0] += 1 - w1

        denom_games = max(1, self.total_team_games)
        k = self.shrinkage_k
        for cl, cnt in char_counts.items():
            wins = char_wins[cl]
            raw_wr = wins / cnt if cnt else 0.5
            shrunk_wr = (wins + k * 0.5) / (cnt + k)
            self.char_meta[cl] = CharacterMeta(
                name=self.char_display.get(cl, cl),
                role=self.dataset.get_character_role(self.title, cl),
                games=cnt,
                wins=wins,
                pick_rate=cnt / denom_games,
                raw_win_rate=raw_wr,
                shrunk_win_rate=shrunk_wr,
                wilson_low=wilson_lower(wins, cnt),
            )

        for (cl, map_l), (mwins, mcnt) in char_map_counts.items():
            base_wr = self.char_meta[cl].shrunk_win_rate if cl in self.char_meta else 0.5
            shrunk_map_wr = (mwins + 8.0 * base_wr) / (mcnt + 8.0)
            self.char_map_stats[(cl, map_l)] = (mcnt, mwins, shrunk_map_wr)

    def display_name(self, char_name: str) -> str:
        return self.char_display.get(char_name.lower(), char_name)

    def synergy_lift(self, char_a: str, char_b: str) -> tuple[float, int, int, float]:
        """Return (shrunk_lift, games, wins, raw_wr) for char_a + char_b on the same team."""
        a, b = char_a.lower(), char_b.lower()
        if a == b:
            return (0.0, 0, 0, 0.5)
        pair = (a, b) if a <= b else (b, a)
        wins, games = self.synergy_counts.get(pair, [0, 0])
        wr_a = self.char_meta[a].shrunk_win_rate if a in self.char_meta else 0.5
        wr_b = self.char_meta[b].shrunk_win_rate if b in self.char_meta else 0.5
        expected = _sigmoid(_logit(wr_a) + _logit(wr_b))
        shrunk_wr = (wins + self.shrinkage_k * expected) / (games + self.shrinkage_k)
        return (shrunk_wr - expected, games, wins, wins / games if games else expected)

    def counter_advantage(self, char_a: str, enemy_b: str) -> tuple[float, int, int, float]:
        """Return (shrunk_delta, games, wins, raw_wr) for char_a facing enemy_b."""
        a, b = char_a.lower(), enemy_b.lower()
        if a == b:
            return (0.0, 0, 0, 0.5)
        wins, games = self.counter_counts.get((a, b), [0, 0])
        base_a = self.char_meta[a].shrunk_win_rate if a in self.char_meta else 0.5
        comp_shrunk = (wins + self.shrinkage_k * base_a) / (games + self.shrinkage_k)
        delta = comp_shrunk - base_a

        if self.title == "lol":
            lwins, lgames = self.lane_counter_counts.get((a, b), [0, 0])
            if lgames >= 3:
                lane_shrunk = (lwins + 8.0 * base_a) / (lgames + 8.0)
                lane_delta = lane_shrunk - base_a
                delta = 0.6 * lane_delta + 0.4 * delta
        return (delta, games, wins, wins / games if games else base_a)

    def top_synergies(self, char_name: str, *, min_games: int = 5, limit: int = 8) -> list[dict[str, Any]]:
        cl = char_name.lower()
        out: list[dict[str, Any]] = []
        for other_l in self.char_meta:
            if other_l == cl:
                continue
            lift, games, wins, raw_wr = self.synergy_lift(cl, other_l)
            if games < min_games:
                continue
            out.append(
                {
                    "character": self.display_name(other_l),
                    "role": self.dataset.get_character_role(self.title, other_l),
                    "games": games,
                    "wins": wins,
                    "win_rate": round(raw_wr, 4),
                    "synergy_lift": round(lift, 4),
                }
            )
        out.sort(key=lambda x: (-x["synergy_lift"], -x["games"]))
        return out[:limit]

    def top_counters(self, char_name: str, *, min_games: int = 5, limit: int = 8) -> dict[str, list[dict[str, Any]]]:
        """Return {'good_against': [...], 'weak_against': [...]} for char_name."""
        cl = char_name.lower()
        rows: list[dict[str, Any]] = []
        for enemy_l in self.char_meta:
            if enemy_l == cl:
                continue
            delta, games, wins, raw_wr = self.counter_advantage(cl, enemy_l)
            if games < min_games:
                continue
            rows.append(
                {
                    "character": self.display_name(enemy_l),
                    "role": self.dataset.get_character_role(self.title, enemy_l),
                    "games": games,
                    "wins": wins,
                    "win_rate": round(raw_wr, 4),
                    "counter_delta": round(delta, 4),
                }
            )
        good = sorted(rows, key=lambda x: (-x["counter_delta"], -x["games"]))[:limit]
        weak = sorted(rows, key=lambda x: (x["counter_delta"], -x["games"]))[:limit]
        return {"good_against": good, "weak_against": weak}

    def team_player_pools(
        self,
        team_query: str,
        *,
        recent_series_window: int = 8,
    ) -> dict[str, Any]:
        """Compute active roster and full recency-weighted character pools for a team."""
        team = self.dataset.resolve_team(self.title, team_query)
        tgames = self.dataset.get_team_games(self.title, team.team_id)
        ref_dt = self.dataset.reference_dt[self.title]

        # Identify active players from most recent series window
        series_order: list[str] = []
        seen_s: set[str] = set()
        for g in reversed(tgames):
            if g.series_id not in seen_s:
                seen_s.add(g.series_id)
                series_order.append(g.series_id)
                if len(series_order) >= recent_series_window:
                    break
        recent_series_set = set(series_order)

        active_player_ids: set[str] = set()
        player_names: dict[str, str] = {}
        player_games: dict[str, int] = Counter()
        agg: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {"games": 0, "wins": 0, "w_games": 0.0, "w_wins": 0.0, "recent": []}
        )

        for g in tgames:
            entries = self.dataset.rosters_by_game_team.get((*g.game_key, team.team_id), [])
            won = 1 if g.winner_team_id == team.team_id else 0
            wt = recency_weight(g.started_dt, ref_dt, self.half_life_days)
            for e in entries:
                pid = e.player_id
                player_names[pid] = e.player_name
                player_games[pid] += 1
                if g.series_id in recent_series_set:
                    active_player_ids.add(pid)
                cl = e.character_name.lower()
                st = agg[(pid, cl)]
                st["games"] += 1
                st["wins"] += won
                st["w_games"] += wt
                st["w_wins"] += wt * won
                st["recent"].append(won)

        if not active_player_ids:
            active_player_ids = set(player_names.keys())

        players_out: list[dict[str, Any]] = []
        all_picks: list[PlayerPickStat] = []

        for pid in active_player_ids:
            prole = self.dataset.get_player_role(self.title, pid)
            pool: list[PlayerPickStat] = []
            for (p_id, cl), st in agg.items():
                if p_id != pid:
                    continue
                cnt = st["games"]
                wins = st["wins"]
                wr = wins / cnt if cnt else 0.0
                w_low = wilson_lower(wins, cnt)
                rec = st["recent"][-5:]
                rec_wr = sum(rec) / len(rec) if rec else wr
                # Comfort score 0..100 blends Wilson WR, log-volume, and recency weight
                vol_factor = min(1.0, math.log1p(cnt) / math.log1p(12.0))
                recency_factor = min(1.0, st["w_games"] / max(1.0, cnt) * 1.1)
                comfort = 100.0 * (0.52 * w_low + 0.30 * vol_factor + 0.18 * rec_wr) * (0.75 + 0.25 * recency_factor)
                stat = PlayerPickStat(
                    player_id=pid,
                    player_name=player_names[pid],
                    player_role=prole,
                    character=self.display_name(cl),
                    character_role=self.dataset.get_character_role(self.title, cl),
                    games=cnt,
                    wins=wins,
                    win_rate=wr,
                    wilson_low=w_low,
                    weighted_games=st["w_games"],
                    recent_wr=rec_wr,
                    comfort_score=comfort,
                )
                pool.append(stat)
                all_picks.append(stat)

            pool.sort(key=lambda s: (-s.comfort_score, -s.games))
            players_out.append(
                {
                    "player_id": pid,
                    "player_name": player_names[pid],
                    "role": prole,
                    "games": player_games[pid],
                    "signature_picks": [p.to_dict() for p in pool[:6]],
                }
            )

        role_rank = {r: i for i, r in enumerate(LOL_ROLES if self.title == "lol" else VAL_ROLES)}
        players_out.sort(key=lambda p: (role_rank.get(p["role"], 99), -p["games"], p["player_name"]))
        all_picks.sort(key=lambda s: (-s.comfort_score, -s.games))

        return {
            "team_id": team.team_id,
            "team_name": team.name,
            "players": players_out,
            "top_comfort_picks": [p.to_dict() for p in all_picks[:10]],
        }

    def _comp_role_coverage(self, picks: list[str]) -> tuple[set[str], float]:
        """Return (covered_roles, balance_bonus_logit) for a list of picks."""
        roles_played = [self.dataset.get_character_role(self.title, c) for c in picks]
        covered = set(roles_played)
        if self.title == "lol":
            # Ideally 1 per Top/Jungle/Mid/Bot/Support
            unique_core = len(covered & set(LOL_ROLES))
            dup_penalty = max(0, len(picks) - unique_core) * 0.14
            return covered, 0.04 * unique_core - dup_penalty
        # VALORANT: covering all 4 roles (Duelist, Initiator, Controller, Sentinel) is ideal in 5-agent comp
        unique_core = len(covered & set(VAL_ROLES))
        counts = Counter(roles_played)
        # Penalize 3+ of any role or 2+ Sentinels/Duelists slightly less than missing a core role
        excess_penalty = sum(max(0, c - 2) * 0.18 for c in counts.values())
        return covered, 0.05 * unique_core - excess_penalty

    def evaluate_board(
        self,
        our_team_id: str,
        opp_team_id: str,
        *,
        our_side: str | None = None,
        map_name: str | None = None,
        our_picks: list[str] | None = None,
        opp_picks: list[str] | None = None,
        our_comfort_map: dict[str, PlayerPickStat] | None = None,
        opp_comfort_map: dict[str, PlayerPickStat] | None = None,
    ) -> tuple[float, dict[str, float]]:
        """Evaluate current draft state -> (our_win_prob, factor_breakdown)."""
        our_picks = [p.lower() for p in (our_picks or []) if p]
        opp_picks = [p.lower() for p in (opp_picks or []) if p]

        base_prob = self.ratings.pairwise_win_prob(
            our_team_id,
            opp_team_id,
            map_name=map_name,
            team_a_side=our_side,
        )
        base_logit = _logit(base_prob)

        map_l = map_name.lower() if map_name else None

        def _team_meta_logit(picks: list[str]) -> float:
            total = 0.0
            for c in picks:
                if map_l and (c, map_l) in self.char_map_stats:
                    wr = self.char_map_stats[(c, map_l)][2]
                elif c in self.char_meta:
                    wr = self.char_meta[c].shrunk_win_rate
                else:
                    wr = 0.5
                total += (_logit(wr) * 0.38)
            return total

        def _team_synergy_logit(picks: list[str]) -> float:
            total = 0.0
            for i in range(len(picks)):
                for j in range(i + 1, len(picks)):
                    lift, *_ = self.synergy_lift(picks[i], picks[j])
                    total += lift * 1.35
            return total

        our_meta = _team_meta_logit(our_picks)
        opp_meta = _team_meta_logit(opp_picks)
        our_syn = _team_synergy_logit(our_picks)
        opp_syn = _team_synergy_logit(opp_picks)

        net_counter = 0.0
        for oc in our_picks:
            for ec in opp_picks:
                delta, *_ = self.counter_advantage(oc, ec)
                net_counter += delta * 0.95

        _, our_cov = self._comp_role_coverage(our_picks)
        _, opp_cov = self._comp_role_coverage(opp_picks)

        comfort_edge = 0.0
        if our_comfort_map:
            for oc in our_picks:
                if oc in our_comfort_map:
                    comfort_edge += (our_comfort_map[oc].comfort_score - 45.0) / 500.0
        if opp_comfort_map:
            for ec in opp_picks:
                if ec in opp_comfort_map:
                    comfort_edge -= (opp_comfort_map[ec].comfort_score - 45.0) / 500.0

        total_logit = (
            base_logit
            + (our_meta - opp_meta)
            + (our_syn - opp_syn)
            + net_counter
            + (our_cov - opp_cov)
            + comfort_edge
        )
        prob = max(0.05, min(0.95, _sigmoid(total_logit)))
        return prob, {
            "base_matchup_prob": round(base_prob, 4),
            "meta_edge_logit": round(our_meta - opp_meta, 4),
            "synergy_edge_logit": round(our_syn - opp_syn, 4),
            "counter_edge_logit": round(net_counter, 4),
            "comp_balance_logit": round(our_cov - opp_cov, 4),
            "comfort_edge_logit": round(comfort_edge, 4),
        }

    def recommend(
        self,
        our_team: str,
        opp_team: str,
        *,
        our_side: str | None = None,
        map_name: str | None = None,
        bans: list[str] | None = None,
        our_picks: list[str] | None = None,
        opp_picks: list[str] | None = None,
        phase: str = "auto",
        top_k: int = 8,
    ) -> dict[str, Any]:
        """Recommend optimal next picks or bans with win-prob deltas and natural-language rationales."""
        our_r = self.ratings.get_team(our_team)
        opp_r = self.ratings.get_team(opp_team)
        bans = [b.strip() for b in (bans or []) if b.strip()]
        our_picks = [p.strip() for p in (our_picks or []) if p.strip()]
        opp_picks = [p.strip() for p in (opp_picks or []) if p.strip()]

        if not our_side:
            our_side = "blue" if self.title == "lol" else "attacker"

        # Detect phase automatically if requested
        resolved_phase = phase.lower()
        next_actor = "our_team"
        step_label = "Pick"
        if resolved_phase == "auto":
            if self.title == "lol":
                step_idx = len(bans) + len(our_picks) + len(opp_picks)
                if step_idx < len(LOL_DRAFT_ORDER):
                    turn_side, turn_action = LOL_DRAFT_ORDER[step_idx]
                    resolved_phase = turn_action
                    next_actor = "our_team" if turn_side == our_side.lower() else "opp_team"
                    step_label = f"Step {step_idx + 1}/20 ({turn_side.title()} {turn_action.title()})"
                else:
                    resolved_phase = "pick"
                    step_label = "Draft Complete"
            else:
                resolved_phase = "pick"
                step_label = f"Agent Select ({len(our_picks)}/5)"

        our_pool_data = self.team_player_pools(our_r.team_id)
        opp_pool_data = self.team_player_pools(opp_r.team_id)

        def _best_comfort_by_char(pool_data: dict[str, Any]) -> dict[str, PlayerPickStat]:
            best: dict[str, PlayerPickStat] = {}
            for pl in pool_data["players"]:
                for p in pl["signature_picks"]:
                    cl = p["character"].lower()
                    stat = PlayerPickStat(
                        player_id=p["player_id"],
                        player_name=p["player_name"],
                        player_role=p["player_role"],
                        character=p["character"],
                        character_role=p["character_role"],
                        games=p["games"],
                        wins=p["wins"],
                        win_rate=p["win_rate"],
                        wilson_low=p["wilson_low"],
                        weighted_games=p["weighted_games"],
                        recent_wr=p["recent_wr"],
                        comfort_score=p["comfort_score"],
                    )
                    if cl not in best or stat.comfort_score > best[cl].comfort_score:
                        best[cl] = stat
            return best

        our_comfort = _best_comfort_by_char(our_pool_data)
        opp_comfort = _best_comfort_by_char(opp_pool_data)

        taken = {c.lower() for c in (*bans, *our_picks, *opp_picks)}
        # In VALORANT, opposing teams CAN mirror agents! Only exclude our own picks and bans.
        if self.title == "val":
            unavailable = {c.lower() for c in (*bans, *our_picks)}
        else:
            unavailable = taken

        current_prob, board_breakdown = self.evaluate_board(
            our_r.team_id,
            opp_r.team_id,
            our_side=our_side,
            map_name=map_name,
            our_picks=our_picks,
            opp_picks=opp_picks,
            our_comfort_map=our_comfort,
            opp_comfort_map=opp_comfort,
        )

        our_covered_roles, _ = self._comp_role_coverage(our_picks)
        core_roles = set(LOL_ROLES if self.title == "lol" else VAL_ROLES)
        missing_roles = core_roles - our_covered_roles

        recommendations: list[dict[str, Any]] = []
        map_l = map_name.lower() if map_name else None

        if resolved_phase == "ban":
            # Score candidates by how dangerous they are IN OPPONENT HANDS
            for cl, meta in self.char_meta.items():
                if cl in taken:
                    continue
                if meta.games < 5 and cl not in opp_comfort:
                    continue

                opp_stat = opp_comfort.get(cl)
                comfort_threat = (opp_stat.comfort_score / 100.0) if opp_stat else 0.15
                meta_threat = (meta.shrunk_win_rate - 0.5) * 1.4 + min(0.25, meta.pick_rate * 0.9)

                opp_syn_sum = 0.0
                best_syn_partner = None
                best_syn_val = -1.0
                for ep in opp_picks:
                    lift, *_ = self.synergy_lift(cl, ep)
                    opp_syn_sum += lift
                    if lift > best_syn_val:
                        best_syn_val = lift
                        best_syn_partner = self.display_name(ep)

                counter_threat = 0.0
                worst_victim = None
                worst_val = -1.0
                for op in our_picks:
                    delta, *_ = self.counter_advantage(cl, op)
                    counter_threat += max(0.0, delta)
                    if delta > worst_val:
                        worst_val = delta
                        worst_victim = self.display_name(op)

                threat_score = (
                    0.42 * comfort_threat
                    + 0.25 * (0.5 + meta_threat)
                    + 0.20 * max(0.0, opp_syn_sum * 3.0)
                    + 0.13 * min(0.35, counter_threat * 2.5)
                )
                prob_saved = max(0.002, min(0.08, threat_score * 0.065))

                reasons: list[str] = []
                if opp_stat and opp_stat.games >= 2:
                    reasons.append(
                        f"Denies {opp_stat.player_name}'s signature {meta.name} "
                        f"({opp_stat.wins}/{opp_stat.games}, {opp_stat.win_rate:.0%} WR)"
                    )
                if best_syn_partner and best_syn_val > 0.012:
                    reasons.append(f"breaks {best_syn_partner} synergy (+{best_syn_val:.1%})")
                if worst_victim and worst_val > 0.015:
                    reasons.append(f"prevents counter into {worst_victim} (+{worst_val:.1%})")
                if not reasons:
                    reasons.append(
                        f"High meta presence ({meta.pick_rate:.0%} pick, {meta.shrunk_win_rate:.1%} shrunk WR)"
                    )

                recommendations.append(
                    {
                        "character": meta.name,
                        "role": meta.role,
                        "action": "ban",
                        "score": round(threat_score * 100.0, 2),
                        "win_prob_after": round(min(0.95, current_prob + prob_saved), 4),
                        "win_prob_delta": round(prob_saved, 4),
                        "meta_win_rate": round(meta.shrunk_win_rate, 4),
                        "pick_rate": round(meta.pick_rate, 4),
                        "recommended_player": opp_stat.player_name if opp_stat else None,
                        "rationale": "; ".join(reasons),
                        "breakdown": {
                            "comfort_threat": round(comfort_threat, 3),
                            "meta_threat": round(meta_threat, 3),
                            "opp_synergy": round(opp_syn_sum, 4),
                            "counter_threat": round(counter_threat, 4),
                        },
                    }
                )
            recommendations.sort(key=lambda r: (-r["score"], -r["win_prob_delta"]))
        else:
            # Score every available pick
            for cl, meta in self.char_meta.items():
                if cl in unavailable:
                    continue
                if meta.games < 5 and cl not in our_comfort:
                    continue

                # Role fit: heavily reward covering an open core role when comp has open slots
                role = meta.role
                role_fit_bonus = 0.0
                if missing_roles:
                    if role in missing_roles:
                        role_fit_bonus = 0.22
                    elif self.title == "lol":
                        role_fit_bonus = -0.30
                    else:
                        # In VAL 5th pick can be a 2nd Controller/Initiator/Duelist if others covered
                        role_fit_bonus = -0.05 if len(missing_roles) <= 1 and len(our_picks) == 4 else -0.18

                # Map-adjusted meta win rate
                map_games = 0
                if map_l and (cl, map_l) in self.char_map_stats:
                    map_games, _, map_wr = self.char_map_stats[(cl, map_l)]
                    map_total = max(1, self.map_total_team_games.get(map_l, 1))
                    map_pick_rate = map_games / map_total
                else:
                    map_wr = meta.shrunk_win_rate
                    map_pick_rate = meta.pick_rate

                new_prob, _ = self.evaluate_board(
                    our_r.team_id,
                    opp_r.team_id,
                    our_side=our_side,
                    map_name=map_name,
                    our_picks=[*our_picks, meta.name],
                    opp_picks=opp_picks,
                    our_comfort_map=our_comfort,
                    opp_comfort_map=opp_comfort,
                )
                prob_delta = new_prob - current_prob

                # Synergy & counter details for explanation
                best_syn = None
                best_syn_val = -1.0
                for op in our_picks:
                    lift, games, _, _ = self.synergy_lift(cl, op)
                    if games >= 3 and lift > best_syn_val:
                        best_syn_val = lift
                        best_syn = self.display_name(op)

                best_ctr = None
                best_ctr_val = -1.0
                for ep in opp_picks:
                    delta, games, _, _ = self.counter_advantage(cl, ep)
                    if games >= 3 and delta > best_ctr_val:
                        best_ctr_val = delta
                        best_ctr = self.display_name(ep)

                our_stat = our_comfort.get(cl)
                comfort_bonus = ((our_stat.comfort_score - 45.0) / 100.0) * 0.14 if our_stat else 0.0
                map_meta_bonus = (map_wr - 0.5) * 0.35 + min(0.12, map_pick_rate * 0.45)

                composite_score = (prob_delta * 2.5) + role_fit_bonus + comfort_bonus + map_meta_bonus

                reasons = []
                if role in missing_roles:
                    if our_stat:
                        reasons.append(
                            f"Fills open {role} for {our_stat.player_name} "
                            f"({our_stat.wins}/{our_stat.games}, {our_stat.win_rate:.0%} WR)"
                        )
                    else:
                        reasons.append(f"Fills open {role} slot")
                elif our_stat:
                    reasons.append(
                        f"Comfort pick for {our_stat.player_name} "
                        f"({our_stat.wins}/{our_stat.games}, {our_stat.win_rate:.0%} WR)"
                    )

                if best_syn and best_syn_val > 0.008:
                    reasons.append(f"+{best_syn_val:.1%} synergy with {best_syn}")
                if best_ctr and best_ctr_val > 0.01:
                    reasons.append(f"counters {best_ctr} (+{best_ctr_val:.1%})")
                if map_l and map_games >= 4:
                    reasons.append(f"{map_name.title()} meta ({map_pick_rate:.0%} pick, {map_wr:.1%} WR)")
                elif not reasons:
                    reasons.append(f"Strong meta baseline ({meta.shrunk_win_rate:.1%} shrunk WR)")

                recommendations.append(
                    {
                        "character": meta.name,
                        "role": role,
                        "action": "pick",
                        "score": round(composite_score * 100.0, 2),
                        "win_prob_after": round(new_prob, 4),
                        "win_prob_delta": round(prob_delta, 4),
                        "meta_win_rate": round(map_wr, 4),
                        "pick_rate": round(map_pick_rate, 4),
                        "recommended_player": our_stat.player_name if our_stat else None,
                        "rationale": "; ".join(reasons),
                        "breakdown": {
                            "role_fit": round(role_fit_bonus, 3),
                            "comfort": round(comfort_bonus, 3),
                            "map_meta": round(map_meta_bonus, 3),
                            "best_synergy": round(max(0.0, best_syn_val), 4),
                            "best_counter": round(max(0.0, best_ctr_val), 4),
                        },
                    }
                )
            recommendations.sort(key=lambda r: (-r["score"], -r["win_prob_delta"]))

        return {
            "title": self.title,
            "our_team": our_r.team_name,
            "opp_team": opp_r.team_name,
            "our_side": our_side,
            "map_name": map_name,
            "phase": resolved_phase,
            "step_label": step_label,
            "next_actor": next_actor,
            "current_win_prob": round(current_prob, 4),
            "board_breakdown": board_breakdown,
            "missing_roles": sorted(missing_roles),
            "our_picks": our_picks,
            "opp_picks": opp_picks,
            "bans": bans,
            "recommendations": recommendations[:top_k],
        }


def recommend_draft(
    title: str,
    our_team: str,
    opp_team: str,
    *,
    our_side: str | None = None,
    map_name: str | None = None,
    bans: list[str] | None = None,
    our_picks: list[str] | None = None,
    opp_picks: list[str] | None = None,
    phase: str = "auto",
    top_k: int = 8,
    data_dir: str | None = None,
) -> dict[str, Any]:
    """Convenience wrapper to load dataset and compute draft recommendations."""
    ds = load_dataset(data_dir)
    engine = DraftEngine(ds, title)
    return engine.recommend(
        our_team,
        opp_team,
        our_side=our_side,
        map_name=map_name,
        bans=bans,
        our_picks=our_picks,
        opp_picks=opp_picks,
        phase=phase,
        top_k=top_k,
    )
