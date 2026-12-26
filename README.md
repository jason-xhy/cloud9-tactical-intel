# Cloud9 Tactical Intelligence & Draft Studio

**Cloud9 x JetBrains Sky's The Limit 2026 Hackathon**

- **Live Demo Video (YouTube, 118s Interactive Screen Recording)**: https://youtu.be/y3bFFo_KtdU (updated 2026-12-23 on Devpost `#1354972`, replacing initial 60s preview `6E4DryM2Sxg`)

An end-to-end esports tactical intelligence, map-veto optimization, and real-time Pick/Ban Draft Studio built on GRID VALORANT & League of Legends match data (2025–2026 seasons).

## Key Capabilities

1. **Data-Compliant Indexed Engine (`cloud9_intel.data`)**
   - Reads directly from `STL_DATA_DIR` (default `../cloud9-grid-starter`) — never copies, embeds, or commits licensed GRID data.
   - Enforces `session_valid == "True"` and `finished == "True"` filtering (automatically excluding 142 invalid session game rows and unfinished games), joins strictly on `(title, id)`, handles team name aliases (`Team Liquid` / `Team Liquid Honda` / `Team Liquid Alienware`), and empirically infers LoL lane positions (`Top/Jungle/Mid/Bot/Support`) and VALORANT agent roles.
2. **Time-Decayed Bradley-Terry + Elo & Bayesian Map Ratings (`cloud9_intel.ratings`)**
   - Combines chronological Margin-of-Victory Elo with iterative Bradley-Terry MLE (Bayesian prior-anchored) and empirical Bayes map-pool shrinkage with Wilson confidence intervals and side splits (`Attacker/Defender`, `Blue/Red`).
3. **Synergy, Counter-Pick & Interactive Draft Studio (`cloud9_intel.draft_engine`)**
   - Pairwise log-odds synergy lift, overall + same-lane counter-pick matrices, recency-weighted player comfort pools, and an interactive **Pick/Ban Recommender** returning calibrated win-probability deltas and natural-language rationales.
4. **Exact Minimax Map-Veto & Monte Carlo Series Simulator (`cloud9_intel.matchup`)**
   - Exact game-theoretic Minimax Bo3/Bo5 veto solver over a 7-map pool + 5,000-trial Monte Carlo scoreline simulator and automated tactical exploit detection.
5. **Streaming `.zst` GRID Event Parser (`cloud9_intel.grid_stream`)**
   - Streams `.jsonl.zst` feeds line-by-line via Python 3.14 `compression.zstd` (with `zstandard` and `zstd -dc` fallbacks), reconstructs incremental `seriesState`, handles multi-session feeds and `series-!started-game` rollbacks, tracks first-blood conversion/economy/objectives, and joins `val-ability-supplements` on `grid_event_id`.
6. **Interactive Web War-Room & Offline HTML Report (`cloud9_intel.server`, `cloud9_intel.web_ui`)**
   - Zero-dependency Python HTTP server with a dark Cloud9-themed interactive UI + standalone offline HTML export (containing only derived aggregate metrics).

## Quick Start

```bash
# Run with PYTHONPATH=src or install editable in .venv
export STL_DATA_DIR=../cloud9-grid-starter

# 1. Launch Interactive Web War-Room
PYTHONPATH=src python3 -m cloud9_intel.cli serve --port 8765

# 2. Export standalone offline War-Room HTML report (written to git-ignored derived/)
PYTHONPATH=src python3 -m cloud9_intel.cli export-report --out derived/cloud9_war_room.html

# 3. Generate Opponent Scouting Dossier
PYTHONPATH=src python3 -m cloud9_intel.cli dossier --title val --team-a "Cloud9" --team-b "Sentinels" --format 3
PYTHONPATH=src python3 -m cloud9_intel.cli dossier --title lol --team-a "Cloud9 Kia" --team-b "FlyQuest" --format 5

# 4. Interactive Draft Recommendations
PYTHONPATH=src python3 -m cloud9_intel.cli draft --title lol --team "Cloud9 Kia" --opp "Team Liquid Alienware" --side blue --our-picks "Azir,Xin Zhao" --opp-picks "Orianna,Vi"

# 5. Matchup & Optimal Map Veto
PYTHONPATH=src python3 -m cloud9_intel.cli matchup --title val --team-a "Cloud9" --team-b "G2 Esports" --format 3
```

## Running Tests

```bash
.venv/bin/pytest -v
```
