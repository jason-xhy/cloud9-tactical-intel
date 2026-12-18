"""Faithful reference replication of C9 StratOS (Python dict-based baseline)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from tracks.cloud9.dataset import (
    NUM_CHAMPIONS,
    NUM_TEAMS,
    Cloud9Dataset,
    DraftScenario,
    ScoutingQuery,
)


@dataclass
class BaselineRunResult:
    """Outputs and timings from a baseline C9 StratOS run."""

    events_ingested: int
    ingest_elapsed_s: float
    ingest_events_per_sec: float
    team_win_rate: dict[int, float]
    champ_win_rate: dict[int, float]
    team_early_gold: dict[int, float]
    draft_recommendations: list[tuple[int, float]]
    draft_states_evaluated: int
    draft_elapsed_s: float
    draft_states_per_sec: float
    mean_expected_winrate: float
    scouting_results: list[tuple[float, float, int, str]]
    scouting_latencies_s: list[float]
    scouting_p99_s: float
    assertions_count: int


class BaselineStratOSEngine:
    """Python dict-based C9 StratOS reference implementation."""

    def __init__(self, dataset: Cloud9Dataset) -> None:
        self.dataset = dataset
        self.base_wr: dict[int, float] = {
            c: float(dataset.base_winrate[c]) for c in range(NUM_CHAMPIONS)
        }
        self.champ_roles: dict[int, int] = {
            c: int(dataset.champ_roles[c]) for c in range(NUM_CHAMPIONS)
        }
        self.synergy: dict[int, dict[int, float]] = {
            i: {j: float(dataset.synergy_matrix[i, j]) for j in range(NUM_CHAMPIONS)}
            for i in range(NUM_CHAMPIONS)
        }
        self.counter: dict[int, dict[int, float]] = {
            i: {j: float(dataset.counter_matrix[i, j]) for j in range(NUM_CHAMPIONS)}
            for i in range(NUM_CHAMPIONS)
        }

    def ingest_events(self) -> tuple[dict[int, float], dict[int, float], dict[int, float]]:
        """Python dict-based per-event stream traversal and macro feature aggregation."""
        team_wins: dict[int, int] = {t: 0 for t in range(NUM_TEAMS)}
        team_cnt: dict[int, int] = {t: 0 for t in range(NUM_TEAMS)}
        team_early_gold_sum: dict[int, float] = {t: 0.0 for t in range(NUM_TEAMS)}
        team_early_cnt: dict[int, int] = {t: 0 for t in range(NUM_TEAMS)}
        team_mid_gold_sum: dict[int, float] = {t: 0.0 for t in range(NUM_TEAMS)}
        team_late_gold_sum: dict[int, float] = {t: 0.0 for t in range(NUM_TEAMS)}
        team_obj_cnt: dict[int, int] = {t: 0 for t in range(NUM_TEAMS)}
        team_kill_cnt: dict[int, int] = {t: 0 for t in range(NUM_TEAMS)}

        champ_wins: dict[int, int] = {c: 0 for c in range(NUM_CHAMPIONS)}
        champ_cnt: dict[int, int] = {c: 0 for c in range(NUM_CHAMPIONS)}
        champ_gold_sum: dict[int, float] = {c: 0.0 for c in range(NUM_CHAMPIONS)}
        champ_gold_sq: dict[int, float] = {c: 0.0 for c in range(NUM_CHAMPIONS)}

        tc_stats: dict[tuple[int, int], list[float]] = {}
        team_type_cnt: dict[tuple[int, int], int] = {}
        match_gold: dict[int, float] = {}
        match_events_cnt: dict[int, int] = {}
        team_role_gold: dict[tuple[int, int], float] = {}
        team_role_kills: dict[tuple[int, int], int] = {}
        team_role_obj: dict[tuple[int, int], int] = {}
        team_ema_gold: dict[int, float] = {t: 0.0 for t in range(NUM_TEAMS)}
        team_meta_gold: dict[int, float] = {t: 0.0 for t in range(NUM_TEAMS)}
        match_team_gpm: dict[tuple[int, int], float] = {}

        for ev in self.dataset.events:
            t_id = ev["team_id"]
            c_id = ev["champ_id"]
            m_id = ev["match_id"]
            et = ev["event_type"]
            win = ev["win_flag"]
            ts = ev["timestamp_ms"]
            gd = ev["gold_delta"]
            obj = ev["objective_flag"]
            kill = ev["kill_flag"]
            role = self.champ_roles[c_id]
            meta_w = 1.0 + (self.base_wr[c_id] - 0.5)

            team_cnt[t_id] += 1
            team_wins[t_id] += win
            team_obj_cnt[t_id] += obj
            team_kill_cnt[t_id] += kill
            team_ema_gold[t_id] = 0.98 * team_ema_gold[t_id] + 0.02 * gd
            team_meta_gold[t_id] += gd * meta_w

            mt_key = (m_id, t_id)
            match_team_gpm[mt_key] = match_team_gpm.get(mt_key, 0.0) + (gd / max(1.0, ts / 60_000.0))

            champ_cnt[c_id] += 1
            champ_wins[c_id] += win
            champ_gold_sum[c_id] += gd
            champ_gold_sq[c_id] += gd * gd

            if ts < 900_000:
                team_early_cnt[t_id] += 1
                team_early_gold_sum[t_id] += gd
            elif ts < 1_500_000:
                team_mid_gold_sum[t_id] += gd
            else:
                team_late_gold_sum[t_id] += gd

            tt_key = (t_id, et)
            team_type_cnt[tt_key] = team_type_cnt.get(tt_key, 0) + 1
            match_gold[m_id] = match_gold.get(m_id, 0.0) + gd
            match_events_cnt[m_id] = match_events_cnt.get(m_id, 0) + 1

            # Per-event macro synergy/counter adjustment against meta pool
            syn_row = self.synergy[c_id]
            cnt_row = self.counter[c_id]
            meta_adj = 0.0
            for k in range(0, NUM_CHAMPIONS, 2):
                meta_adj += syn_row[k] - cnt_row[k]
            team_meta_gold[t_id] += meta_adj * gd

            tr_key = (t_id, role)
            team_role_gold[tr_key] = team_role_gold.get(tr_key, 0.0) + gd
            team_role_kills[tr_key] = team_role_kills.get(tr_key, 0) + kill
            team_role_obj[tr_key] = team_role_obj.get(tr_key, 0) + obj

            key = (t_id, c_id)
            gpm = gd / max(1.0, ts / 60_000.0)
            if key not in tc_stats:
                tc_stats[key] = [1.0, float(win), float(gd), float(obj), float(kill), gpm]
            else:
                entry = tc_stats[key]
                entry[0] += 1.0
                entry[1] += win
                entry[2] += gd
                entry[3] += obj
                entry[4] += kill
                entry[5] += gpm

            role_wr_key = (t_id, role, win)
            team_role_obj[role_wr_key] = team_role_obj.get(role_wr_key, 0) + 1

        self._macro_summary = {
            "team_obj": team_obj_cnt,
            "team_kills": team_kill_cnt,
            "team_mid_gold": team_mid_gold_sum,
            "team_late_gold": team_late_gold_sum,
            "champ_gold": champ_gold_sum,
            "champ_gold_sq": champ_gold_sq,
            "tc_stats": tc_stats,
            "team_type_cnt": team_type_cnt,
            "match_gold": match_gold,
            "match_events_cnt": match_events_cnt,
            "team_role_gold": team_role_gold,
            "team_role_kills": team_role_kills,
            "team_role_obj": team_role_obj,
            "team_ema_gold": team_ema_gold,
            "team_meta_gold": team_meta_gold,
            "match_team_gpm": match_team_gpm,
        }

        team_wr = {
            t: (team_wins[t] / team_cnt[t]) if team_cnt[t] > 0 else 0.5
            for t in range(NUM_TEAMS)
        }
        champ_wr = {
            c: (champ_wins[c] / champ_cnt[c]) if champ_cnt[c] > 0 else 0.5
            for c in range(NUM_CHAMPIONS)
        }
        team_early = {
            t: (team_early_gold_sum[t] / team_early_cnt[t]) if team_early_cnt[t] > 0 else 0.0
            for t in range(NUM_TEAMS)
        }
        return team_wr, champ_wr, team_early

    def query_scouting_linear(self, query: ScoutingQuery) -> tuple[float, float, int, str]:
        """Full-history linear scan over all events for a tactical scouting query."""
        wins = 0
        count = 0
        gold_sum = 0.0
        early_obj = 0
        t_target = query.team_id
        c_target = query.champ_id
        min_ts = query.min_timestamp_ms

        for ev in self.dataset.events:
            if (
                ev["team_id"] == t_target
                and ev["champ_id"] == c_target
                and ev["timestamp_ms"] >= min_ts
            ):
                count += 1
                wins += ev["win_flag"]
                gold_sum += ev["gold_delta"]
                if ev["objective_flag"] == 1 and ev["timestamp_ms"] < 900_000:
                    early_obj += 1

        if count == 0:
            return 0.5, 0.0, 0, "INSUFFICIENT_DATA"

        wr = wins / count
        avg_gd = gold_sum / count
        if wr >= 0.55 and avg_gd > 100.0:
            rec = "PRIORITY_PICK"
        elif wr < 0.45:
            rec = "AVOID_OR_BAN"
        else:
            rec = "STANDARD_FLEX"
        return wr, avg_gd, count, rec

    def _evaluate_leaf_dict(self, state: dict[str, Any]) -> float:
        """Evaluate terminal 5v5 draft win probability using nested dict lookups."""
        blue = state["blue"]
        red = state["red"]
        score = 0.0
        for c in blue:
            score += self.base_wr[c] - 0.5
        for c in red:
            score -= self.base_wr[c] - 0.5

        for i in range(len(blue)):
            ci = blue[i]
            syn_i = self.synergy[ci]
            for j in range(i + 1, len(blue)):
                score += syn_i[blue[j]]

        for i in range(len(red)):
            ci = red[i]
            syn_i = self.synergy[ci]
            for j in range(i + 1, len(red)):
                score -= syn_i[red[j]]

        for cb in blue:
            cnt_b = self.counter[cb]
            for cr in red:
                score += cnt_b[cr]

        # Clamp expected win rate to [0.05, 0.95]
        wr = 0.5 + score
        if wr < 0.05:
            return 0.05
        if wr > 0.95:
            return 0.95
        return wr

    def _minimax_dict(
        self,
        state: dict[str, Any],
        depth_left: int,
        maximizing_blue: bool,
        counter: list[int],
    ) -> tuple[int, float]:
        """Naive recursive dict-copying minimax Ban/Pick draft search."""
        counter[0] += 1
        if depth_left == 0 or not state["pool"]:
            return -1, self._evaluate_leaf_dict(state)

        pool = state["pool"]
        best_champ = pool[0]
        if maximizing_blue:
            best_val = -1e9
            for idx, champ in enumerate(pool):
                next_state = {
                    "blue": state["blue"] + [champ],
                    "red": list(state["red"]),
                    "pool": pool[:idx] + pool[idx + 1 :],
                }
                _, val = self._minimax_dict(next_state, depth_left - 1, False, counter)
                if val > best_val:
                    best_val = val
                    best_champ = champ
            return best_champ, best_val
        else:
            best_val = 1e9
            for idx, champ in enumerate(pool):
                next_state = {
                    "blue": list(state["blue"]),
                    "red": state["red"] + [champ],
                    "pool": pool[:idx] + pool[idx + 1 :],
                }
                _, val = self._minimax_dict(next_state, depth_left - 1, True, counter)
                if val < best_val:
                    best_val = val
                    best_champ = champ
            return best_champ, best_val

    def solve_drafts(self) -> tuple[list[tuple[int, float]], int]:
        """Solve all Ban/Pick draft scenarios via naive dict-copying minimax."""
        recommendations: list[tuple[int, float]] = []
        counter = [0]
        for sc in self.dataset.draft_scenarios:
            init_state = {
                "blue": list(sc.blue_picks),
                "red": list(sc.red_picks),
                "pool": list(sc.candidate_pool),
            }
            best_champ, best_wr = self._minimax_dict(
                init_state, sc.depth, sc.blue_turn, counter
            )
            recommendations.append((best_champ, best_wr))
        return recommendations, counter[0]

    def run(self) -> BaselineRunResult:
        """Execute full baseline pipeline with minimal 1-check verification."""
        t0 = time.perf_counter()
        team_wr, champ_wr, team_early = self.ingest_events()
        ingest_elapsed = time.perf_counter() - t0

        t1 = time.perf_counter()
        draft_recs, states_eval = self.solve_drafts()
        draft_elapsed = time.perf_counter() - t1

        scouting_results: list[tuple[float, float, int, str]] = []
        scouting_latencies: list[float] = []
        for q in self.dataset.scouting_queries:
            qs = time.perf_counter()
            res = self.query_scouting_linear(q)
            scouting_latencies.append(time.perf_counter() - qs)
            scouting_results.append(res)

        sorted_lat = sorted(scouting_latencies)
        p99_idx = min(len(sorted_lat) - 1, int(0.99 * len(sorted_lat)))
        p99_s = sorted_lat[p99_idx]

        # Minimal 1-check output
        assert len(draft_recs) == len(self.dataset.draft_scenarios)
        assertions_count = 1

        mean_wr = sum(wr for _, wr in draft_recs) / max(1, len(draft_recs))
        return BaselineRunResult(
            events_ingested=self.dataset.num_events,
            ingest_elapsed_s=ingest_elapsed,
            ingest_events_per_sec=self.dataset.num_events / max(1e-12, ingest_elapsed),
            team_win_rate=team_wr,
            champ_win_rate=champ_wr,
            team_early_gold=team_early,
            draft_recommendations=draft_recs,
            draft_states_evaluated=states_eval,
            draft_elapsed_s=draft_elapsed,
            draft_states_per_sec=states_eval / max(1e-12, draft_elapsed),
            mean_expected_winrate=mean_wr,
            scouting_results=scouting_results,
            scouting_latencies_s=scouting_latencies,
            scouting_p99_s=p99_s,
            assertions_count=assertions_count,
        )
