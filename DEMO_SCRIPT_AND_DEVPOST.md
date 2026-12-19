# DEMO_SCRIPT_AND_DEVPOST.md

## 1. Demo Video Storyboard & Voiceover Script (Total: 2:55 / 175s ≤ 180s)

| Timestamp | Duration | Scene / View | On-Screen Action | Voiceover Script |
| :--- | :--- | :--- | :--- | :--- |
| **0:00–0:20** | 20s | **Hook & Title Card** | Fade in on the **Cloud9 Tactical Intel** landing screen in `web_ui.py`. Quick flash of a competitive match timeline and draft board. | "In pro esports, series are won or lost before the first pistol round or creep wave. Coaches have minutes to turn raw telemetry into a game plan. Meet **Cloud9 Tactical Intel**—an AI-assisted scouting, veto, and draft engine built to turn live data into decisive match-day calls." |
| **0:20–1:10** | 50s | **Live Tactical War Room** | Open the **Live Tactical War Room** (`grid_stream.py`, `dossier.py`, `server.py`). Trigger a live stream ingest / dossier refresh. Pan over opponent ratings (`ratings.py`), head-to-head matchup splits (`matchup.py`), and generated tactical dossier highlights. | "We start in the **Live Tactical War Room**. Powered by our `grid_stream` pipeline and local API server, it ingests live match state and historical telemetry continuously. Instead of digging through spreadsheets, coaches get instant opponent ratings, matchup differentials, and an auto-generated tactical dossier highlighting map or lane tendencies, tempo spikes, and exploitable patterns." |
| **1:10–2:00** | 50s | **Veto Simulator** | Switch to the **Veto Simulator**. Select two teams, step through simulated ban/pick phases, and toggle one alternative ban to show the live win-probability delta and recommended response updating in real time. | "Next, the **Veto Simulator**. Before teams step on stage, coaches can stress-test every ban-and-pick sequence. As I lock in a hypothetical opponent ban, the matchup engine recalculates map/side advantage, flags comfort-pick risks, and surfaces the highest-leverage counter-ban or pick—giving coaching staffs a fast, data-backed contingency tree." |
| **2:00–2:40** | 40s | **Draft Studio** | Switch to the **Draft Studio** (`draft_engine.py`). Step through a live draft sequence, show the top recommended picks/bans with rationale tags, lock in a counter-pick, and highlight the updated team-comp synergy and win-condition readout. | "Finally, the **Draft Studio**. Our `draft_engine` scores candidate picks and bans in real time based on opponent pools, composition synergy, and head-to-head matchups. Lock in a curveball pick and the board immediately adapts—re-ranking answers, warning about execution gaps, and summarizing your win condition before the clock hits zero." |
| **2:40–2:55** | 15s | **Closing & Call to Action** | Brief split-screen of CLI (`cli.py`) output + War Room UI, ending on the title card and GitHub repo badge (`cloud9-tactical-intel`). | "Accessible from both a fast web war room and a scriptable CLI, **Cloud9 Tactical Intel** compresses hours of prep into seconds. Check out the repo on GitHub—and thanks for watching." |

---

## 2. Ready-to-Paste Devpost Submission Fields

### Title
`Cloud9 Tactical Intel`

### Tagline
`Real-time scouting dossiers, veto simulation, and draft recommendations for competitive esports coaching staffs.`

### Inspiration
Pro esports coaching staffs operate under brutal time constraints between series and on stage. Scouting reports, map/draft veto trees, and live match telemetry are often fragmented across spreadsheets, VOD timestamps, and memory. We wanted to build a single, fast, deterministic-first tactical cockpit that unifies live stream ingestion, opponent ratings, matchup modeling, veto simulation, and draft optimization.

### What it does
**Cloud9 Tactical Intel** gives coaches and analysts three integrated workflows from a unified web UI and CLI:
- **Live Tactical War Room:** Streams and summarizes match data into structured scouting dossiers with opponent ratings, tendencies, and key matchup edges.
- **Veto Simulator:** Lets coaches step through hypothetical ban/pick sequences to quantify map/side advantages and test opponent curveballs before match day.
- **Draft Studio:** Evaluates live draft states to rank candidate picks and bans by synergy, comfort, and counter-value with clear tactical rationales.

### How we built it
We architected **Cloud9 Tactical Intel** as a modular Python package (`src/cloud9_intel/`) managed with `pyproject.toml`:
- **`data.py` & `grid_stream.py`:** Data ingestion and live stream processing layer for match and telemetry inputs.
- **`ratings.py` & `matchup.py`:** Team/player rating models and head-to-head matchup calculators driving veto and draft projections.
- **`dossier.py`:** Structured tactical report generator translating metrics into coach-ready scouting briefs.
- **`draft_engine.py`:** Core pick/ban scoring and recommendation engine powering the Draft Studio and Veto Simulator.
- **`server.py`, `web_ui.py`, & `cli.py`:** Lightweight server, interactive web interface (War Room, Veto Simulator, Draft Studio), and CLI entrypoint (`cloud9_scout.py`) for automated prep workflows.

### Challenges we ran into
- **Balancing speed with tactical clarity:** Coaches need sub-second feedback during live drafts without drowning in raw probability matrices. Designing concise, actionable rationales alongside quantitative deltas took several UI and scoring iterations.
- **Handling partial or noisy telemetry:** Live match streams can be incomplete or delayed, so we decoupled ingestion (`grid_stream.py`) from scoring (`ratings.py`, `matchup.py`, `draft_engine.py`) to keep recommendations resilient.
- **Unified state across War Room, Veto, and Draft:** Ensuring hypothetical "what-if" branches in the Veto Simulator and Draft Studio never mutate live match state required clean separation between live ingestion and simulation state.

### Accomplishments that we're proud of
- Delivered an end-to-end tactical pipeline—from raw data ingestion to interactive War Room, Veto Simulator, and Draft Studio—inside a clean, testable Python package with automated tests in `tests/`.
- Built a dual-interface experience: a visual web cockpit (`web_ui.py`) for stage/prep rooms and a scriptable CLI (`cli.py` / `cloud9_scout.py`) for batch scouting.
- Kept the system modular so rating formulas, data connectors, and draft heuristics can evolve independently without rewriting the UI.

### What's next for Cloud9 Tactical Intel
- Deeper live-API integrations and multi-region historical dataset support.
- Automated post-match review loops that compare recommended vetoes/drafts against actual outcomes to calibrate ratings.
- Shareable, one-click PDF/Markdown pre-match briefs for players and broadcast talent.

### Built With
`Python`, `pyproject.toml`, `HTML/CSS/JS` (Web UI), `REST/Streaming APIs`, `CLI`, `GitHub`

---

## 3. Secrets & PII Verification Checklist
- [x] No API keys, bearer tokens, or hardcoded credentials
- [x] No email addresses, phone numbers, or personal names
- [x] No local machine absolute file paths or private hostnames
- [x] Safe for public Devpost submission and GitHub commit
