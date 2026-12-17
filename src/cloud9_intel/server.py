"""Zero-dependency HTTP War-Room server & JSON API for Cloud9 Tactical Intelligence."""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .data import Dataset, load_dataset
from .dossier import generate_dossier
from .draft_engine import DraftEngine
from .grid_stream import inspect_feed_availability, summarize_series_stream
from .matchup import analyze_matchup
from .ratings import RatingEngine
from .web_ui import render_war_room_html


class IntelContext:
    """Pre-warmed analytics context shared across HTTP requests."""

    def __init__(self, data_dir: str | None = None) -> None:
        self.dataset: Dataset = load_dataset(data_dir)
        self.ratings: dict[str, RatingEngine] = {
            t: RatingEngine(self.dataset, t) for t in ("val", "lol")
        }
        self.drafts: dict[str, DraftEngine] = {
            t: DraftEngine(self.dataset, t, ratings=self.ratings[t]) for t in ("val", "lol")
        }
        self.feed_status = inspect_feed_availability(self.dataset.data_dir)
        self._html = render_war_room_html(embedded_bundle=None)


def make_handler(ctx: IntelContext) -> type[BaseHTTPRequestHandler]:
    class IntelHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            path = parsed.path

            try:
                if path == "/":
                    self._send_html(ctx._html)
                    return

                if path == "/api/health":
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "status": "ok",
                            "val_valid_games": len(ctx.dataset.games_by_title.get("val", [])),
                            "lol_valid_games": len(ctx.dataset.games_by_title.get("lol", [])),
                            "val_invalid_filtered": ctx.dataset.invalid_session_count.get("val", 0),
                            "lol_invalid_filtered": ctx.dataset.invalid_session_count.get("lol", 0),
                            "feed_status": ctx.feed_status,
                        },
                    )
                    return

                title = qs.get("title", ["val"])[0].lower()
                if title not in ("val", "lol"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid title: {title}"})
                    return

                re = ctx.ratings[title]
                de = ctx.drafts[title]

                if path == "/api/teams":
                    min_games = int(qs.get("min_games", ["2"])[0])
                    circuit = qs.get("circuit", [None])[0]
                    rows = re.leaderboard(min_games=min_games, circuit=circuit)
                    self._send_json(
                        HTTPStatus.OK,
                        {"title": title, "teams": [r.to_dict(include_maps=False) for r in rows]},
                    )
                    return

                if path == "/api/team":
                    team_q = qs.get("team", ["Cloud9"])[0]
                    tr = re.get_team(team_q)
                    pools = de.team_player_pools(tr.team_id)
                    self._send_json(
                        HTTPStatus.OK,
                        {"rating": tr.to_dict(include_maps=True), "pools": pools},
                    )
                    return

                if path == "/api/characters":
                    chars = [
                        m.to_dict()
                        for m in sorted(de.char_meta.values(), key=lambda x: (-x.games, x.name))
                    ]
                    self._send_json(HTTPStatus.OK, {"title": title, "characters": chars})
                    return

                if path == "/api/synergies":
                    char_q = qs.get("character", [""])[0]
                    if not char_q:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "character query required"})
                        return
                    min_g = int(qs.get("min_games", ["3"])[0])
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "title": title,
                            "character": de.display_name(char_q),
                            "synergies": de.top_synergies(char_q, min_games=min_g, limit=10),
                            "counters": de.top_counters(char_q, min_games=min_g, limit=10),
                        },
                    )
                    return

                if path == "/api/matchup":
                    ta = qs.get("team_a", ["Cloud9" if title == "val" else "Cloud9 Kia"])[0]
                    tb = qs.get("team_b", ["Sentinels" if title == "val" else "FlyQuest"])[0]
                    bo = int(qs.get("format", ["3"])[0])
                    res = analyze_matchup(
                        title,
                        ta,
                        tb,
                        best_of=bo,
                        dataset=ctx.dataset,
                        ratings=re,
                        draft_engine=de,
                    )
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/dossier":
                    ta = qs.get("team_a", ["Cloud9" if title == "val" else "Cloud9 Kia"])[0]
                    tb = qs.get("team_b", ["Sentinels" if title == "val" else "FlyQuest"])[0]
                    bo = int(qs.get("format", ["3"])[0])
                    res = generate_dossier(title, ta, tb, best_of=bo, dataset=ctx.dataset)
                    self._send_json(HTTPStatus.OK, res)
                    return

                if path == "/api/stream":
                    sid = qs.get("series_id", [""])[0]
                    if not sid:
                        self._send_json(HTTPStatus.BAD_REQUEST, {"error": "series_id required"})
                        return
                    res = summarize_series_stream(title, sid, data_dir=ctx.dataset.data_dir)
                    self._send_json(HTTPStatus.OK, res)
                    return

                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/draft/recommend":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {parsed.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8"))
                title = str(body.get("title", "val")).lower()
                if title not in ("val", "lol"):
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid title: {title}"})
                    return
                de = ctx.drafts[title]
                res = de.recommend(
                    str(body.get("our_team", "Cloud9" if title == "val" else "Cloud9 Kia")),
                    str(body.get("opp_team", "Sentinels" if title == "val" else "FlyQuest")),
                    our_side=body.get("our_side"),
                    map_name=body.get("map_name"),
                    bans=body.get("bans") or [],
                    our_picks=body.get("our_picks") or [],
                    opp_picks=body.get("opp_picks") or [],
                    phase=str(body.get("phase", "auto")),
                    top_k=int(body.get("top_k", 8)),
                )
                self._send_json(HTTPStatus.OK, res)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:  # pragma: no cover
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return IntelHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    data_dir: str | None = None,
) -> ThreadingHTTPServer:
    """Instantiate a configured ThreadingHTTPServer for the War-Room."""
    ctx = IntelContext(data_dir=data_dir)
    return ThreadingHTTPServer((host, port), make_handler(ctx))


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    data_dir: str | None = None,
) -> None:
    """Start the Cloud9 Tactical Intelligence War-Room server."""
    server = create_server(host, port, data_dir=data_dir)
    actual_host, actual_port = server.server_address[:2]
    print(f"Cloud9 Tactical Intelligence War-Room listening on http://{actual_host}:{actual_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down War-Room server...")
    finally:
        server.server_close()
