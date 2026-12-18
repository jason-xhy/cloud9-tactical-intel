"""Deterministic GRID-like esports match-event stream & Ban/Pick draft dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

TEAMS: tuple[str, ...] = (
    "C9", "T1", "G2", "FNC", "GEN", "BLG", "TL", "FLY",
    "JDG", "TES", "HLE", "DK", "NRG", "SEN", "PRX", "DRX",
)

CHAMPIONS: tuple[str, ...] = (
    "Aatrox", "Ahri", "Akali", "Ashe", "Azir", "Braum", "Caitlyn", "Camille",
    "Darius", "Ezreal", "Fiora", "Gnar", "Graves", "Irelia", "Jax", "Jhin",
    "Jinx", "Kaisa", "KSante", "LeeSin", "Leona", "Lucian", "Maokai", "Nautilus",
    "Orianna", "Rell", "Renekton", "Sejuani", "Sylas", "Thresh", "Vi", "Xayah",
)

ROLES: tuple[str, ...] = ("TOP", "JUNGLE", "MID", "ADC", "SUPPORT")
EVENT_TYPES: tuple[str, ...] = ("KILL", "OBJECTIVE", "TOWER", "GOLD_TICK", "MATCH_END")

NUM_TEAMS = len(TEAMS)
NUM_CHAMPIONS = len(CHAMPIONS)
NUM_ROLES = len(ROLES)


@dataclass
class DraftScenario:
    """A partial Ban/Pick draft state to solve from."""

    scenario_id: int
    blue_picks: tuple[int, ...]
    red_picks: tuple[int, ...]
    bans: tuple[int, ...]
    candidate_pool: tuple[int, ...]
    blue_turn: bool
    depth: int


@dataclass
class ScoutingQuery:
    """A macro scouting query for a (team, champion) pair."""

    team_id: int
    champ_id: int
    min_timestamp_ms: int = 0


@dataclass
class Cloud9Dataset:
    """Deterministic GRID-like esports dataset for baseline & factory engines."""

    seed: int
    num_matches: int
    num_events: int
    events: list[dict[str, Any]]
    columnar_events: dict[str, np.ndarray]
    base_winrate: np.ndarray          # (NUM_CHAMPIONS,)
    synergy_matrix: np.ndarray        # (NUM_CHAMPIONS, NUM_CHAMPIONS) symmetric
    counter_matrix: np.ndarray        # (NUM_CHAMPIONS, NUM_CHAMPIONS) antisymmetric
    champ_roles: np.ndarray           # (NUM_CHAMPIONS,) int32 in [0, 4]
    draft_scenarios: list[DraftScenario]
    scouting_queries: list[ScoutingQuery]


def generate_cloud9_dataset(
    seed: int = 42,
    num_matches: int = 1000,
    events_per_match: int = 120,
    num_draft_scenarios: int = 24,
    num_scouting_queries: int = 120,
) -> Cloud9Dataset:
    """Generate a deterministic 60,000-event GRID-like esports dataset."""
    rng = np.random.default_rng(seed)
    num_events = num_matches * events_per_match

    # Champion meta parameters
    champ_roles = np.arange(NUM_CHAMPIONS, dtype=np.int32) % NUM_ROLES
    base_winrate = np.clip(0.50 + rng.normal(0.0, 0.035, size=NUM_CHAMPIONS), 0.40, 0.60)

    raw_syn = rng.normal(0.0, 0.025, size=(NUM_CHAMPIONS, NUM_CHAMPIONS))
    synergy_matrix = 0.5 * (raw_syn + raw_syn.T)
    np.fill_diagonal(synergy_matrix, 0.0)

    raw_cnt = rng.normal(0.0, 0.030, size=(NUM_CHAMPIONS, NUM_CHAMPIONS))
    counter_matrix = 0.5 * (raw_cnt - raw_cnt.T)
    np.fill_diagonal(counter_matrix, 0.0)

    # Team skill offsets
    team_skill = rng.normal(0.0, 0.06, size=NUM_TEAMS)

    # Vectorized generation of match-level assignments
    match_ids = np.repeat(np.arange(num_matches, dtype=np.int32), events_per_match)
    blue_teams = rng.integers(0, NUM_TEAMS, size=num_matches, dtype=np.int32)
    red_teams = (blue_teams + rng.integers(1, NUM_TEAMS, size=num_matches, dtype=np.int32)) % NUM_TEAMS

    # Pick 5 champions per team per match
    match_blue_champs = np.zeros((num_matches, 5), dtype=np.int32)
    match_red_champs = np.zeros((num_matches, 5), dtype=np.int32)
    match_blue_win = np.zeros(num_matches, dtype=np.int32)

    for m in range(num_matches):
        perm = rng.choice(NUM_CHAMPIONS, size=10, replace=False)
        match_blue_champs[m] = perm[:5]
        match_red_champs[m] = perm[5:]
        b_score = (
            team_skill[blue_teams[m]]
            - team_skill[red_teams[m]]
            + np.sum(base_winrate[perm[:5]] - 0.5)
            - np.sum(base_winrate[perm[5:]] - 0.5)
        )
        prob_blue = 1.0 / (1.0 + np.exp(-3.0 * b_score))
        match_blue_win[m] = int(rng.random() < prob_blue)

    # Per-event arrays
    side = rng.integers(0, 2, size=num_events, dtype=np.int32)  # 0=blue, 1=red
    slot = rng.integers(0, 5, size=num_events, dtype=np.int32)

    team_id_arr = np.where(side == 0, blue_teams[match_ids], red_teams[match_ids]).astype(np.int32)
    champ_id_arr = np.where(
        side == 0,
        match_blue_champs[match_ids, slot],
        match_red_champs[match_ids, slot],
    ).astype(np.int32)

    # Event timestamps 60s .. 2100s (in ms), last event per match is MATCH_END
    timestamps_ms = rng.integers(60_000, 2_100_000, size=num_events, dtype=np.int32)
    event_type_arr = rng.integers(0, 4, size=num_events, dtype=np.int32)
    # Mark final event of each match as MATCH_END (type 4)
    end_indices = np.arange(events_per_match - 1, num_events, events_per_match)
    event_type_arr[end_indices] = 4
    timestamps_ms[end_indices] = 2_100_000

    gold_delta_arr = rng.normal(120.0, 240.0, size=num_events).astype(np.float64)
    # Bias gold delta slightly toward winning side
    blue_won_ev = match_blue_win[match_ids]
    is_winner_ev = ((side == 0) & (blue_won_ev == 1)) | ((side == 1) & (blue_won_ev == 0))
    gold_delta_arr += np.where(is_winner_ev, 45.0, -45.0)

    objective_flag_arr = (event_type_arr == 1).astype(np.int32)
    kill_flag_arr = (event_type_arr == 0).astype(np.int32)
    win_flag_arr = is_winner_ev.astype(np.int32)

    columnar_events = {
        "match_id": match_ids,
        "team_id": team_id_arr,
        "champ_id": champ_id_arr,
        "event_type": event_type_arr,
        "timestamp_ms": timestamps_ms,
        "gold_delta": gold_delta_arr,
        "objective_flag": objective_flag_arr,
        "kill_flag": kill_flag_arr,
        "win_flag": win_flag_arr,
    }

    # Build Python list[dict] from exact same arrays for faithful baseline traversal
    m_list = match_ids.tolist()
    t_list = team_id_arr.tolist()
    c_list = champ_id_arr.tolist()
    et_list = event_type_arr.tolist()
    ts_list = timestamps_ms.tolist()
    gd_list = gold_delta_arr.tolist()
    obj_list = objective_flag_arr.tolist()
    kill_list = kill_flag_arr.tolist()
    win_list = win_flag_arr.tolist()

    events: list[dict[str, Any]] = [
        {
            "match_id": m_list[i],
            "team_id": t_list[i],
            "champ_id": c_list[i],
            "event_type": et_list[i],
            "timestamp_ms": ts_list[i],
            "gold_delta": gd_list[i],
            "objective_flag": obj_list[i],
            "kill_flag": kill_list[i],
            "win_flag": win_list[i],
        }
        for i in range(num_events)
    ]

    # Deterministic Ban/Pick draft scenarios (remaining 4 picks to complete 5v5)
    draft_scenarios: list[DraftScenario] = []
    for s_id in range(num_draft_scenarios):
        perm = rng.choice(NUM_CHAMPIONS, size=20, replace=False)
        bans = tuple(int(x) for x in perm[:4])
        blue_picks = tuple(int(x) for x in perm[4:7])   # 3 picks already locked
        red_picks = tuple(int(x) for x in perm[7:10])   # 3 picks already locked
        pool = tuple(int(x) for x in perm[10:20])       # 10 available champions
        draft_scenarios.append(
            DraftScenario(
                scenario_id=s_id,
                blue_picks=blue_picks,
                red_picks=red_picks,
                bans=bans,
                candidate_pool=pool,
                blue_turn=True,
                depth=4,  # 4 remaining picks: B4, R4, R5, B5
            )
        )

    # Deterministic tactical scouting queries
    scouting_queries: list[ScoutingQuery] = []
    for _ in range(num_scouting_queries):
        t_id = int(rng.integers(0, NUM_TEAMS))
        c_id = int(rng.integers(0, NUM_CHAMPIONS))
        scouting_queries.append(ScoutingQuery(team_id=t_id, champ_id=c_id, min_timestamp_ms=0))

    return Cloud9Dataset(
        seed=seed,
        num_matches=num_matches,
        num_events=num_events,
        events=events,
        columnar_events=columnar_events,
        base_winrate=base_winrate,
        synergy_matrix=synergy_matrix,
        counter_matrix=counter_matrix,
        champ_roles=champ_roles,
        draft_scenarios=draft_scenarios,
        scouting_queries=scouting_queries,
    )
