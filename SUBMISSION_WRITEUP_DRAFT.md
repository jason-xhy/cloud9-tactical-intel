# Cloud9 Tactical Intelligence & Draft Studio — Submission Writeup Draft

**Hackathon**: Cloud9 x JetBrains Sky's The Limit 2026  
**Repository**: `https://github.com/jason-xhy/cloud9-tactical-intel` (`main` @ `e59b4a2`)  
**Stack**: Pure Python (`>=3.11`, zero runtime third-party dependencies in `pyproject.toml`), Python 3.14 `compression.zstd` (with `zstandard` / `zstd` fallbacks), Zero-Dependency HTTP Server & Offline HTML War-Room

---

## 1. Project Overview

**Cloud9 Tactical Intelligence & Draft Studio** (`cloud9-intel` v1.0.0) is an end-to-end esports tactical intelligence, map-veto optimization, and real-time Pick/Ban Draft Studio built on licensed GRID VALORANT and League of Legends match data (2025–2026 seasons).

It solves three high-leverage coaching and scouting bottlenecks:
1. **Data Hygiene & Alias Drift**: Automatically filters out invalid/unfinished GRID sessions (`session_valid == "True"`, `finished == "True"`), joins strictly on `(title, id)`, resolves team aliases (e.g. `Team Liquid` / `Team Liquid Honda` / `Team Liquid Alienware`), and infers LoL lane positions (`Top/Jungle/Mid/Bot/Support`) and VALORANT agent roles without ever copying or committing licensed GRID data (`STL_DATA_DIR`).
2. **Calibrated Pre-Match & Live Draft Decisions**: Combines chronological Margin-of-Victory Elo, iterative Bradley-Terry MLE, empirical Bayes map-pool shrinkage with Wilson confidence intervals, pairwise log-odds synergy lift, and same-lane counter-pick matrices to output calibrated win-probability deltas and natural-language rationales.
3. **Game-Theoretic Map Veto & Event-Stream Analytics**: Solves exact Minimax Bo3/Bo5 map vetoes over a 7-map pool, runs 5,000-trial Monte Carlo series simulations, and streams `.jsonl.zst` GRID event feeds to extract first-blood conversion, economy, objective control, and ability supplement metrics.

---

## 2. Architecture (`src/cloud9_intel/`)

| Module | Responsibility |
|---|---|
| `data.py` | Data-compliant `STL_DATA_DIR` loader, session/finish filtering, `(title, id)` joins, team alias & role/lane inference |
| `ratings.py` | Time-decayed Margin-of-Victory Elo, Bayesian prior-anchored Bradley-Terry MLE, empirical Bayes map ratings + Wilson CIs + side splits (`Attacker/Defender`, `Blue/Red`) |
| `draft_engine.py` | Pairwise synergy lift, overall & same-lane counter-pick matrices, recency-weighted player comfort pools, interactive Pick/Ban Recommender |
| `matchup.py` | Exact Minimax Bo3/Bo5 map-veto solver, 5,000-trial Monte Carlo scoreline simulator, automated tactical exploit detection |
| `grid_stream.py` | Line-by-line `.jsonl.zst` streaming parser, incremental `seriesState` reconstruction, `series-!started-game` rollback handling, `val-ability-supplements` join on `grid_event_id` |
| `dossier.py`, `server.py`, `web_ui.py`, `cli.py` | CLI (`cloud9-intel`), Markdown scouting dossiers, zero-dependency HTTP War-Room server, and standalone offline HTML report exporter |

---

## 3. Verified Test & Artifact Evidence

All 10 automated tests pass on Python 3.14.7 (`.venv/bin/pytest -v` -> **`10 passed in 6.85s`**):
- `tests/test_analytics.py::test_dataset_filtering_and_alias_resolution` — **PASSED**
- `tests/test_analytics.py::test_ratings_bradley_terry_elo_symmetry_and_wilson` — **PASSED**
- `tests/test_analytics.py::test_draft_engine_synergy_counters_and_recommendations` — **PASSED**
- `tests/test_analytics.py::test_matchup_exact_dp_veto_and_monte_carlo` — **PASSED**
- `tests/test_analytics.py::test_grid_stream_synthetic_zst_and_ability_supplement` — **PASSED**
- `tests/test_analytics.py::test_http_server_endpoints` — **PASSED**
- `tests/test_analytics.py::test_dossier_cli_export_and_gitignore_safety` — **PASSED**
- `tests/test_factory_100x.py::test_factory_100x_results_contract` — **PASSED**
- `tests/test_scout.py::test_cloud9_val_report` — **PASSED**
- `tests/test_scout.py::test_cloud9_lol_report` — **PASSED**

Generated derived deliverables (git-ignored under `derived/`):
- `derived/cloud9_war_room.html` (~2.0 MB standalone offline War-Room report)
- `derived/dossier_c9_vs_fly_lol.md` (Cloud9 Kia vs FlyQuest Bo5 LoL scouting dossier)
- `derived/dossier_c9_vs_sen_val.md` (Cloud9 vs Sentinels Bo3 VALORANT scouting dossier)

---

## 4. 60-Second Demo Recording Script

- **0:00–0:10 — Hook & Setup**: Show terminal in `cloud9-baseline` with `STL_DATA_DIR=../cloud9-grid-starter`. State the problem: coaches need calibrated map vetoes, live draft win-probability deltas, and `.jsonl.zst` event-stream scouting without leaking licensed GRID data.
- **0:10–0:25 — Interactive Web War-Room**: Run `PYTHONPATH=src python3 -m cloud9_intel.cli serve --port 8765` and open the dark Cloud9-themed War-Room UI. Switch between VALORANT (`Cloud9` vs `Sentinels`) and LoL (`Cloud9 Kia` vs `FlyQuest`), highlighting Bradley-Terry/Elo ratings and side-split map confidence intervals.
- **0:25–0:40 — Live Draft Studio & Minimax Map Veto**: Run `PYTHONPATH=src python3 -m cloud9_intel.cli draft --title lol --team "Cloud9 Kia" --opp "Team Liquid Alienware" --side blue --our-picks "Azir,Xin Zhao" --opp-picks "Orianna,Vi"` (or interact in the Draft Studio UI) to show ranked pick/ban recommendations with win-probability deltas and rationales, then show the Bo3 Minimax veto + 5,000-trial Monte Carlo scoreline distribution (`matchup --title val --team-a "Cloud9" --team-b "G2 Esports" --format 3`).
- **0:40–0:52 — Scouting Dossier & Offline Export**: Show `derived/dossier_c9_vs_sen_val.md` and `derived/cloud9_war_room.html` exported via `export-report` (derived aggregate metrics only, zero raw GRID data committed).
- **0:52–1:00 — Verification & Close**: Run `.venv/bin/pytest -v` showing `10 passed` and display the GitHub repo URL (`jason-xhy/cloud9-tactical-intel`).
