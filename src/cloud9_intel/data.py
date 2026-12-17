"""Indexed metadata & series loader for Cloud9 x JetBrains GRID hackathon data.

Enforces AGENTS.md rules:
- Reads exclusively from STL_DATA_DIR (never copies or writes raw GRID data).
- Joins all IDs on `(title, id)`.
- Strictly filters `session_valid == "True"` and `finished == "True"` for valid game results.
"""

from __future__ import annotations

import csv
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Iterable

VALID_TITLES = ("val", "lol")

# Canonical VALORANT agent roles covering all agents in meta/characters.csv
VAL_AGENT_ROLES: dict[str, str] = {
    "astra": "Controller",
    "breach": "Initiator",
    "brimstone": "Controller",
    "chamber": "Sentinel",
    "clove": "Controller",
    "cypher": "Sentinel",
    "deadlock": "Sentinel",
    "fade": "Initiator",
    "gekko": "Initiator",
    "harbor": "Controller",
    "iso": "Duelist",
    "jett": "Duelist",
    "kay/o": "Initiator",
    "killjoy": "Sentinel",
    "miks": "Controller",
    "neon": "Duelist",
    "omen": "Controller",
    "phoenix": "Duelist",
    "raze": "Duelist",
    "reyna": "Duelist",
    "sage": "Sentinel",
    "skye": "Initiator",
    "sova": "Initiator",
    "tejo": "Initiator",
    "veto": "Sentinel",
    "viper": "Controller",
    "vyse": "Sentinel",
    "waylay": "Duelist",
    "yoru": "Duelist",
}

LOL_ROLES = ("Top", "Jungle", "Mid", "Bot", "Support")
VAL_ROLES = ("Duelist", "Initiator", "Controller", "Sentinel")

# Unambiguous LoL anchor champions used to seed player <-> champion role propagation
# (handles tournaments where rosters.csv is not ordered Top->Support)
LOL_ROLE_ANCHORS: dict[str, str] = {
    # Top
    "aatrox": "Top", "ambessa": "Top", "camille": "Top", "fiora": "Top", "gnar": "Top",
    "gwen": "Top", "jax": "Top", "k'sante": "Top", "ornn": "Top", "renekton": "Top",
    "rumble": "Top", "sion": "Top", "yorick": "Top",
    # Jungle
    "ivern": "Jungle", "jarvan iv": "Jungle", "kindred": "Jungle", "lee sin": "Jungle",
    "lillia": "Jungle", "maokai": "Jungle", "nocturne": "Jungle", "sejuani": "Jungle",
    "skarner": "Jungle", "vi": "Jungle", "viego": "Jungle", "wukong": "Jungle", "xin zhao": "Jungle",
    # Mid
    "ahri": "Mid", "akali": "Mid", "anivia": "Mid", "aurora": "Mid", "azir": "Mid",
    "cassiopeia": "Mid", "hwei": "Mid", "leblanc": "Mid", "orianna": "Mid", "ryze": "Mid",
    "sylas": "Mid", "syndra": "Mid", "taliyah": "Mid", "viktor": "Mid", "yone": "Mid",
    # Bot
    "aphelios": "Bot", "ashe": "Bot", "caitlyn": "Bot", "draven": "Bot", "ezreal": "Bot",
    "jhin": "Bot", "jinx": "Bot", "kai'sa": "Bot", "kalista": "Bot", "kog'maw": "Bot",
    "lucian": "Bot", "miss fortune": "Bot", "sivir": "Bot", "varus": "Bot", "xayah": "Bot", "zeri": "Bot",
    # Support
    "alistar": "Support", "bard": "Support", "braum": "Support", "janna": "Support",
    "leona": "Support", "lulu": "Support", "milio": "Support", "nami": "Support",
    "nautilus": "Support", "rakan": "Support", "rell": "Support", "renata glasc": "Support",
    "tahm kench": "Support", "thresh": "Support",
}


def get_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve STL_DATA_DIR, defaulting to sibling cloud9-grid-starter or stl-hackathon-2026-grid-starter."""
    if data_dir is not None:
        return Path(data_dir)
    env_dir = os.environ.get("STL_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    parent_root = Path(__file__).resolve().parents[3]
    for candidate in ("cloud9-grid-starter", "stl-hackathon-2026-grid-starter"):
        path = parent_root / candidate
        if path.exists():
            return path
    return parent_root / "cloud9-grid-starter"


def parse_iso_dt(value: str | None) -> datetime | None:
    """Parse UTC ISO-8601 timestamp safely."""
    if not value:
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def parse_patch_tuple(patch: str | None) -> tuple[int, ...]:
    """Parse patch string like '15.10' or '10.06' into sortable integer tuple."""
    if not patch:
        return ()
    parts: list[int] = []
    for piece in patch.strip().split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if digits:
            parts.append(int(digits))
    return tuple(parts)


def _split_semicolon(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    return tuple(part.strip() for part in raw.split(";") if part.strip())


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@dataclass(frozen=True)
class TeamInfo:
    title: str
    team_id: str
    name: str
    other_names: tuple[str, ...]
    series_count: int
    events: tuple[str, ...]
    first_seen: str
    last_seen: str

    @property
    def all_names(self) -> tuple[str, ...]:
        return (self.name, *self.other_names)


@dataclass(frozen=True)
class PlayerInfo:
    title: str
    player_id: str
    name: str
    other_names: tuple[str, ...]
    latest_team_id: str
    latest_team_name: str
    team_ids: tuple[str, ...]
    series_count: int
    first_seen: str
    last_seen: str


@dataclass(frozen=True)
class CharacterInfo:
    title: str
    character_id: str
    name: str
    games_played: int


@dataclass(frozen=True)
class SeriesInfo:
    title: str
    series_id: str
    event: str
    stage: str
    scheduled_start: str
    scheduled_dt: datetime | None
    teams_label: str
    file: str
    ability_supplement: str


@dataclass(frozen=True)
class GameRecord:
    title: str
    series_id: str
    game_id: str
    game_number: int
    map_name: str
    patch: str
    started_at: str
    started_dt: datetime | None
    finished: bool
    winner_team_id: str
    team1_id: str
    team1_name: str
    team1_side: str
    team1_score: int
    team2_id: str
    team2_name: str
    team2_side: str
    team2_score: int
    session: str
    session_valid: bool

    @property
    def game_key(self) -> tuple[str, str, str, str]:
        return (self.title, self.series_id, self.game_id, self.session)

    @property
    def loser_team_id(self) -> str:
        if self.winner_team_id == self.team1_id:
            return self.team2_id
        if self.winner_team_id == self.team2_id:
            return self.team1_id
        return ""

    def team_side(self, team_id: str) -> str:
        if team_id == self.team1_id:
            return self.team1_side
        if team_id == self.team2_id:
            return self.team2_side
        return ""

    def team_score(self, team_id: str) -> int:
        if team_id == self.team1_id:
            return self.team1_score
        if team_id == self.team2_id:
            return self.team2_score
        return 0

    def opponent_id(self, team_id: str) -> str:
        if team_id == self.team1_id:
            return self.team2_id
        if team_id == self.team2_id:
            return self.team1_id
        return ""


@dataclass(frozen=True)
class RosterEntry:
    title: str
    series_id: str
    game_id: str
    game_number: int
    team_id: str
    team_name: str
    side: str
    player_id: str
    player_name: str
    character_id: str
    character_name: str
    participation_status: str
    session: str
    inferred_role: str = ""

    @property
    def game_key(self) -> tuple[str, str, str, str]:
        return (self.title, self.series_id, self.game_id, self.session)


@dataclass
class Dataset:
    """In-memory indexed dataset constructed strictly from valid/finished GRID metadata."""

    data_dir: Path
    teams: dict[tuple[str, str], TeamInfo]
    players: dict[tuple[str, str], PlayerInfo]
    characters: dict[tuple[str, str], CharacterInfo]
    characters_by_name: dict[tuple[str, str], CharacterInfo]
    series: dict[tuple[str, str], SeriesInfo]
    valid_games: list[GameRecord]
    all_games_count: dict[str, int]
    invalid_session_count: dict[str, int]
    unfinished_count: dict[str, int]
    rosters_by_game_team: dict[tuple[str, str, str, str, str], list[RosterEntry]]
    games_by_title: dict[str, list[GameRecord]]
    games_by_team: dict[tuple[str, str], list[GameRecord]]
    games_by_series: dict[tuple[str, str], list[GameRecord]]
    reference_dt: dict[str, datetime]
    character_roles: dict[tuple[str, str], str]
    character_role_counts: dict[tuple[str, str], Counter[str]]
    player_roles: dict[tuple[str, str], str]
    player_role_counts: dict[tuple[str, str], Counter[str]]
    teams_by_title: dict[str, list[TeamInfo]] = field(default_factory=dict)

    def resolve_team(self, title: str, query: str) -> TeamInfo:
        """Resolve a team by exact team_id, exact name, other_names, or ranked substring."""
        matches = self.find_teams(title, query)
        if not matches:
            raise ValueError(f"Team {query!r} not found for title={title!r}")
        return matches[0]

    def find_teams(self, title: str, query: str) -> list[TeamInfo]:
        """Return matching teams ranked by match quality and series volume."""
        title = title.lower()
        q = query.strip()
        if not q:
            return []
        if (title, q) in self.teams:
            return [self.teams[(title, q)]]

        ql = q.lower()
        exact: list[TeamInfo] = []
        alias_exact: list[TeamInfo] = []
        prefix: list[TeamInfo] = []
        substring: list[TeamInfo] = []

        for team in self.teams_by_title.get(title, []):
            nl = team.name.lower()
            aliases = [a.lower() for a in team.other_names]
            if nl == ql:
                exact.append(team)
            elif ql in aliases:
                alias_exact.append(team)
            elif nl.startswith(ql) or any(a.startswith(ql) for a in aliases):
                prefix.append(team)
            elif ql in nl or any(ql in a for a in aliases):
                substring.append(team)

        for bucket in (exact, alias_exact, prefix, substring):
            if bucket:
                return sorted(bucket, key=lambda t: (-t.series_count, t.name))
        return []

    def resolve_character(self, title: str, query: str) -> CharacterInfo | None:
        title = title.lower()
        ql = query.strip().lower()
        if (title, ql) in self.characters_by_name:
            return self.characters_by_name[(title, ql)]
        for (t, cname_l), info in self.characters_by_name.items():
            if t == title and ql in cname_l:
                return info
        return None

    def get_character_role(self, title: str, character_name: str) -> str:
        title = title.lower()
        if title == "val":
            return VAL_AGENT_ROLES.get(character_name.lower(), "Flex")
        return self.character_roles.get((title, character_name.lower()), "Flex")

    def get_player_role(self, title: str, player_id: str) -> str:
        return self.player_roles.get((title.lower(), player_id), "Flex")

    def get_series(self, title: str, series_id: str) -> SeriesInfo | None:
        return self.series.get((title.lower(), series_id))

    def get_team_games(
        self,
        title: str,
        team_id: str,
        event_filter: str | None = None,
    ) -> list[GameRecord]:
        games = self.games_by_team.get((title.lower(), team_id), [])
        if not event_filter:
            return games
        ef = event_filter.lower()
        out: list[GameRecord] = []
        for g in games:
            s = self.series.get((g.title, g.series_id))
            if s and ef in s.event.lower():
                out.append(g)
        return out

    def team_roster_games(self, title: str, team_id: str) -> Iterable[tuple[GameRecord, list[RosterEntry]]]:
        for g in self.games_by_team.get((title.lower(), team_id), []):
            entries = self.rosters_by_game_team.get((*g.game_key, team_id), [])
            yield g, entries


def _build_dataset(root: Path) -> Dataset:
    meta_dir = root / "meta"
    if not meta_dir.exists():
        raise FileNotFoundError(f"GRID metadata directory not found: {meta_dir}")

    teams: dict[tuple[str, str], TeamInfo] = {}
    teams_by_title: dict[str, list[TeamInfo]] = defaultdict(list)
    for row in _load_csv(meta_dir / "teams.csv"):
        t = TeamInfo(
            title=row["title"],
            team_id=row["team_id"],
            name=row["name"],
            other_names=_split_semicolon(row.get("other_names")),
            series_count=int(row.get("series_count") or 0),
            events=_split_semicolon(row.get("events")),
            first_seen=row.get("first_seen", ""),
            last_seen=row.get("last_seen", ""),
        )
        teams[(t.title, t.team_id)] = t
        teams_by_title[t.title].append(t)

    players: dict[tuple[str, str], PlayerInfo] = {}
    for row in _load_csv(meta_dir / "players.csv"):
        p = PlayerInfo(
            title=row["title"],
            player_id=row["player_id"],
            name=row["name"].strip(),
            other_names=_split_semicolon(row.get("other_names")),
            latest_team_id=row.get("latest_team_id", ""),
            latest_team_name=row.get("latest_team_name", ""),
            team_ids=_split_semicolon(row.get("team_ids")),
            series_count=int(row.get("series_count") or 0),
            first_seen=row.get("first_seen", ""),
            last_seen=row.get("last_seen", ""),
        )
        players[(p.title, p.player_id)] = p

    characters: dict[tuple[str, str], CharacterInfo] = {}
    characters_by_name: dict[tuple[str, str], CharacterInfo] = {}
    for row in _load_csv(meta_dir / "characters.csv"):
        c = CharacterInfo(
            title=row["title"],
            character_id=row["character_id"],
            name=row["name"],
            games_played=int(row.get("games_played") or 0),
        )
        characters[(c.title, c.character_id)] = c
        characters_by_name[(c.title, c.name.lower())] = c

    series: dict[tuple[str, str], SeriesInfo] = {}
    for title in VALID_TITLES:
        series_csv = root / title / "series.csv"
        if not series_csv.exists():
            continue
        for row in _load_csv(series_csv):
            s = SeriesInfo(
                title=title,
                series_id=row["series_id"],
                event=row.get("event", ""),
                stage=row.get("stage", ""),
                scheduled_start=row.get("scheduled_start", ""),
                scheduled_dt=parse_iso_dt(row.get("scheduled_start")),
                teams_label=row.get("teams", ""),
                file=row.get("file", ""),
                ability_supplement=row.get("ability_supplement", ""),
            )
            series[(title, s.series_id)] = s

    valid_games: list[GameRecord] = []
    valid_game_keys: set[tuple[str, str, str, str]] = set()
    all_games_count: dict[str, int] = Counter()
    invalid_session_count: dict[str, int] = Counter()
    unfinished_count: dict[str, int] = Counter()
    games_by_title: dict[str, list[GameRecord]] = defaultdict(list)
    games_by_team: dict[tuple[str, str], list[GameRecord]] = defaultdict(list)
    games_by_series: dict[tuple[str, str], list[GameRecord]] = defaultdict(list)
    max_dt: dict[str, datetime] = {}

    for row in _load_csv(meta_dir / "games.csv"):
        title = row["title"]
        all_games_count[title] += 1
        session_valid = row.get("session_valid") == "True"
        finished = row.get("finished") == "True"
        if not session_valid:
            invalid_session_count[title] += 1
            continue
        if not finished:
            unfinished_count[title] += 1
            continue

        started_at = row.get("started_at", "")
        dt = parse_iso_dt(started_at)
        if dt is None:
            s_info = series.get((title, row["series_id"]))
            dt = s_info.scheduled_dt if s_info else None

        rec = GameRecord(
            title=title,
            series_id=row["series_id"],
            game_id=row["game_id"],
            game_number=int(row.get("game_number") or 0),
            map_name=row.get("map", ""),
            patch=row.get("patch", ""),
            started_at=started_at,
            started_dt=dt,
            finished=True,
            winner_team_id=row.get("winner_team_id", ""),
            team1_id=row["team1_id"],
            team1_name=row.get("team1_name", ""),
            team1_side=row.get("team1_side", ""),
            team1_score=int(row.get("team1_score") or 0),
            team2_id=row["team2_id"],
            team2_name=row.get("team2_name", ""),
            team2_side=row.get("team2_side", ""),
            team2_score=int(row.get("team2_score") or 0),
            session=row.get("session", "1"),
            session_valid=True,
        )
        valid_games.append(rec)
        valid_game_keys.add(rec.game_key)
        games_by_title[title].append(rec)
        games_by_team[(title, rec.team1_id)].append(rec)
        games_by_team[(title, rec.team2_id)].append(rec)
        games_by_series[(title, rec.series_id)].append(rec)
        if dt is not None and (title not in max_dt or dt > max_dt[title]):
            max_dt[title] = dt

    for lst in games_by_title.values():
        lst.sort(key=lambda g: (g.started_dt or datetime.min.replace(tzinfo=timezone.utc), g.series_id, g.game_number))
    for lst in games_by_team.values():
        lst.sort(key=lambda g: (g.started_dt or datetime.min.replace(tzinfo=timezone.utc), g.series_id, g.game_number))
    for lst in games_by_series.values():
        lst.sort(key=lambda g: g.game_number)

    raw_rosters_by_game_team: dict[tuple[str, str, str, str, str], list[RosterEntry]] = defaultdict(list)
    for row in _load_csv(meta_dir / "rosters.csv"):
        if row.get("participation_status") != "active":
            continue
        char_name = (row.get("character_name") or "").strip()
        if not char_name:
            continue
        gkey = (row["title"], row["series_id"], row["game_id"], row.get("session", "1"))
        if gkey not in valid_game_keys:
            continue
        entry = RosterEntry(
            title=row["title"],
            series_id=row["series_id"],
            game_id=row["game_id"],
            game_number=int(row.get("game_number") or 0),
            team_id=row["team_id"],
            team_name=row.get("team_name", ""),
            side=row.get("side", ""),
            player_id=row["player_id"],
            player_name=(row.get("player_name") or "").strip(),
            character_id=row.get("character_id", ""),
            character_name=char_name,
            participation_status=row["participation_status"],
            session=row.get("session", "1"),
        )
        raw_rosters_by_game_team[(*gkey, entry.team_id)].append(entry)

    # Empirical role inference
    character_role_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    player_role_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    rosters_by_game_team: dict[tuple[str, str, str, str, str], list[RosterEntry]] = {}

    # Seed LoL player roles from anchor champions, then propagate to all champions & players
    lol_player_seed: dict[str, Counter[str]] = defaultdict(Counter)
    for key, entries in raw_rosters_by_game_team.items():
        if key[0] != "lol":
            continue
        for entry in entries:
            anchor = LOL_ROLE_ANCHORS.get(entry.character_name.lower())
            if anchor:
                lol_player_seed[entry.player_id][anchor] += 1

    lol_player_primary: dict[str, str] = {
        pid: counts.most_common(1)[0][0] for pid, counts in lol_player_seed.items() if counts
    }

    # Propagate player primary roles to LoL champions (fixing non-slot-ordered leagues)
    lol_champ_prop: dict[str, Counter[str]] = defaultdict(Counter)
    for key, entries in raw_rosters_by_game_team.items():
        if key[0] != "lol":
            continue
        for idx, entry in enumerate(entries):
            cl = entry.character_name.lower()
            prole = lol_player_primary.get(entry.player_id)
            if prole:
                lol_champ_prop[cl][prole] += 1
            elif len(entries) == 5:
                lol_champ_prop[cl][LOL_ROLES[idx]] += 1

    lol_champ_primary: dict[str, str] = {
        cl: LOL_ROLE_ANCHORS.get(cl) or counts.most_common(1)[0][0]
        for cl, counts in lol_champ_prop.items()
        if counts
    }

    for key, entries in raw_rosters_by_game_team.items():
        title = key[0]
        annotated: list[RosterEntry] = []
        if title == "lol":
            for idx, entry in enumerate(entries):
                cl = entry.character_name.lower()
                role = (
                    lol_player_primary.get(entry.player_id)
                    or lol_champ_primary.get(cl)
                    or (LOL_ROLES[idx] if len(entries) == 5 else "Flex")
                )
                if role != "Flex":
                    character_role_counts[(title, cl)][role] += 1
                    player_role_counts[(title, entry.player_id)][role] += 1
                annotated.append(
                    RosterEntry(
                        title=entry.title,
                        series_id=entry.series_id,
                        game_id=entry.game_id,
                        game_number=entry.game_number,
                        team_id=entry.team_id,
                        team_name=entry.team_name,
                        side=entry.side,
                        player_id=entry.player_id,
                        player_name=entry.player_name,
                        character_id=entry.character_id,
                        character_name=entry.character_name,
                        participation_status=entry.participation_status,
                        session=entry.session,
                        inferred_role=role,
                    )
                )
        elif title == "val":
            for entry in entries:
                role = VAL_AGENT_ROLES.get(entry.character_name.lower(), "Flex")
                character_role_counts[(title, entry.character_name.lower())][role] += 1
                player_role_counts[(title, entry.player_id)][role] += 1
                annotated.append(
                    RosterEntry(
                        title=entry.title,
                        series_id=entry.series_id,
                        game_id=entry.game_id,
                        game_number=entry.game_number,
                        team_id=entry.team_id,
                        team_name=entry.team_name,
                        side=entry.side,
                        player_id=entry.player_id,
                        player_name=entry.player_name,
                        character_id=entry.character_id,
                        character_name=entry.character_name,
                        participation_status=entry.participation_status,
                        session=entry.session,
                        inferred_role=role,
                    )
                )
        else:
            annotated = list(entries)
        rosters_by_game_team[key] = annotated

    character_roles: dict[tuple[str, str], str] = {
        k: counts.most_common(1)[0][0] for k, counts in character_role_counts.items() if counts
    }
    player_roles: dict[tuple[str, str], str] = {
        k: counts.most_common(1)[0][0] for k, counts in player_role_counts.items() if counts
    }

    now_utc = datetime.now(timezone.utc)
    reference_dt = {t: max_dt.get(t, now_utc) for t in VALID_TITLES}

    return Dataset(
        data_dir=root,
        teams=teams,
        players=players,
        characters=characters,
        characters_by_name=characters_by_name,
        series=series,
        valid_games=valid_games,
        all_games_count=dict(all_games_count),
        invalid_session_count=dict(invalid_session_count),
        unfinished_count=dict(unfinished_count),
        rosters_by_game_team=rosters_by_game_team,
        games_by_title=dict(games_by_title),
        games_by_team=dict(games_by_team),
        games_by_series=dict(games_by_series),
        reference_dt=reference_dt,
        character_roles=character_roles,
        character_role_counts=dict(character_role_counts),
        player_roles=player_roles,
        player_role_counts=dict(player_role_counts),
        teams_by_title=dict(teams_by_title),
    )


@lru_cache(maxsize=4)
def _cached_dataset(resolved_dir: str) -> Dataset:
    return _build_dataset(Path(resolved_dir))


def load_dataset(data_dir: str | Path | None = None, *, use_cache: bool = True) -> Dataset:
    """Load the indexed GRID metadata dataset from STL_DATA_DIR."""
    root = get_data_dir(data_dir).resolve()
    if use_cache:
        return _cached_dataset(str(root))
    return _build_dataset(root)
