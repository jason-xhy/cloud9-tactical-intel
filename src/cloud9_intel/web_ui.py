"""Self-contained interactive Web War-Room UI & offline aggregate HTML exporter."""

from __future__ import annotations

import json
from typing import Any

from .data import Dataset, load_dataset
from .dossier import generate_dossier
from .draft_engine import DraftEngine
from .grid_stream import inspect_feed_availability
from .ratings import RatingEngine


def build_embedded_bundle(
    data_dir: str | None = None,
    *,
    dataset: Dataset | None = None,
) -> dict[str, Any]:
    """Build an aggregate-only analytics bundle for offline standalone HTML reports.

    Contains ONLY derived ratings, team summaries, character meta, and precomputed
    Cloud9 dossiers — never raw GRID feeds or raw CSV tables.
    """
    ds = dataset or load_dataset(data_dir)
    feed_status = inspect_feed_availability(ds.data_dir)

    bundle: dict[str, Any] = {
        "mode": "embedded",
        "health": {
            "val_valid_games": len(ds.games_by_title.get("val", [])),
            "lol_valid_games": len(ds.games_by_title.get("lol", [])),
            "val_invalid_filtered": ds.invalid_session_count.get("val", 0),
            "lol_invalid_filtered": ds.invalid_session_count.get("lol", 0),
            "feed_status": feed_status,
        },
        "titles": {},
    }

    for title in ("val", "lol"):
        re = RatingEngine(ds, title)
        de = DraftEngine(ds, title, ratings=re)
        lb = re.leaderboard(min_games=3)

        # Include top 40 teams + all Cloud9 teams for rich offline browsing
        selected_ids: list[str] = []
        seen: set[str] = set()
        for r in lb:
            if "cloud9" in r.team_name.lower() or len(selected_ids) < 40:
                if r.team_id not in seen:
                    seen.add(r.team_id)
                    selected_ids.append(r.team_id)

        team_details: dict[str, Any] = {}
        for tid in selected_ids:
            tr = re.team_ratings[tid]
            pools = de.team_player_pools(tid)
            team_details[tid] = {
                "rating": tr.to_dict(include_maps=True),
                "pools": pools,
            }

        chars_out: list[dict[str, Any]] = []
        synergies_out: dict[str, Any] = {}
        counters_out: dict[str, Any] = {}
        for cl, meta in sorted(de.char_meta.items(), key=lambda kv: (-kv[1].games, kv[0])):
            chars_out.append(meta.to_dict())
            synergies_out[meta.name] = de.top_synergies(meta.name, min_games=3, limit=6)
            counters_out[meta.name] = de.top_counters(meta.name, min_games=3, limit=6)

        # Precompute flagship Cloud9 matchups
        default_matchups: list[dict[str, Any]] = []
        if title == "val":
            pairs = [("Cloud9", "Sentinels"), ("Cloud9", "G2 Esports"), ("Cloud9", "NRG"), ("Cloud9 GC", "FlyQuest Red")]
        else:
            pairs = [("Cloud9 Kia", "FlyQuest"), ("Cloud9 Kia", "Team Liquid Alienware"), ("Cloud9 Kia", "LYON"), ("Cloud9 Kia", "Shopify Rebellion")]
        for ta, tb in pairs:
            try:
                default_matchups.append(generate_dossier(title, ta, tb, best_of=3, dataset=ds))
            except ValueError:
                continue

        # Compact synergy & counter lookup dicts for client-side offline draft evaluator
        pair_syn = {
            f"{a}|{b}": round(de.synergy_lift(a, b)[0], 4)
            for (a, b), (_, cnt) in de.synergy_counts.items()
            if cnt >= 3
        }
        pair_ctr = {
            f"{a}|{b}": round(de.counter_advantage(a, b)[0], 4)
            for (a, b), (_, cnt) in de.counter_counts.items()
            if cnt >= 3
        }

        bundle["titles"][title] = {
            "leaderboard": [r.to_dict(include_maps=False) for r in lb],
            "team_details": team_details,
            "characters": chars_out,
            "synergies": synergies_out,
            "counters": counters_out,
            "pair_syn": pair_syn,
            "pair_ctr": pair_ctr,
            "default_matchups": default_matchups,
        }

    return bundle


def render_war_room_html(*, embedded_bundle: dict[str, Any] | None = None) -> str:
    """Render the interactive Cloud9 Tactical Intelligence & Draft Studio HTML."""
    bundle_json = json.dumps(embedded_bundle, ensure_ascii=False).replace("</", "<\\/") if embedded_bundle else "null"
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Cloud9 Tactical Intelligence & Draft Studio — Sky's The Limit 2026</title>
<style>
  :root {{
    --bg: #070b12;
    --panel: #0e1624;
    --panel-2: #131e31;
    --border: #1e2d45;
    --text: #e6eef8;
    --muted: #8ca0bc;
    --c9: #009ee0;
    --c9-glow: rgba(0, 158, 224, 0.22);
    --cyan: #38bdf8;
    --green: #10b981;
    --red: #f43f5e;
    --amber: #f59e0b;
    --purple: #a78bfa;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    background: radial-gradient(circle at top right, rgba(0, 158, 224, 0.12), transparent 36%), var(--bg);
    color: var(--text);
    line-height: 1.45;
  }}
  header {{
    position: sticky; top: 0; z-index: 20;
    backdrop-filter: blur(12px);
    background: rgba(7, 11, 18, 0.88);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
  }}
  .brand {{ display: flex; align-items: center; gap: 12px; }}
  .logo-badge {{
    width: 38px; height: 38px; border-radius: 10px;
    background: linear-gradient(135deg, var(--c9), #0284c7);
    display: grid; place-items: center; font-weight: 800; letter-spacing: -0.5px; color: #fff;
    box-shadow: 0 0 18px var(--c9-glow);
  }}
  .brand h1 {{ font-size: 16px; margin: 0; font-weight: 700; }}
  .brand .sub {{ font-size: 12px; color: var(--muted); }}
  .controls {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
  .seg {{
    display: inline-flex; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 3px;
  }}
  .seg button {{
    background: transparent; border: none; color: var(--muted); padding: 6px 12px;
    border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .seg button.active {{ background: var(--c9); color: #fff; }}
  .pill {{
    font-size: 11px; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  }}
  .pill.ok {{ border-color: rgba(16,185,129,0.4); color: var(--green); }}
  nav.tabs {{
    display: flex; gap: 6px; padding: 12px 24px 0; border-bottom: 1px solid var(--border); overflow-x: auto;
  }}
  nav.tabs button {{
    background: transparent; border: none; border-bottom: 2px solid transparent;
    color: var(--muted); padding: 10px 14px; font-size: 13px; font-weight: 600; cursor: pointer; white-space: nowrap;
  }}
  nav.tabs button.active {{ color: var(--cyan); border-bottom-color: var(--c9); }}
  main {{ max-width: 1380px; margin: 0 auto; padding: 20px 24px 48px; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  .grid {{ display: grid; gap: 16px; }}
  .g-4 {{ grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); }}
  .g-3 {{ grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); }}
  .g-2 {{ grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .card h2, .card h3 {{ margin: 0 0 10px; font-size: 14px; font-weight: 700; color: var(--text); }}
  .kpi-val {{ font-size: 26px; font-weight: 800; font-variant-numeric: tabular-nums; margin-top: 4px; }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .c9-card {{ border-color: rgba(0, 158, 224, 0.45); box-shadow: inset 0 0 24px rgba(0, 158, 224, 0.06); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; font-variant-numeric: tabular-nums; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid rgba(30,45,69,0.7); }}
  th {{ color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  tr.clickable:hover {{ background: rgba(0, 158, 224, 0.08); cursor: pointer; }}
  select, input[type="text"] {{
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 13px;
  }}
  button.btn {{
    background: var(--c9); color: #fff; border: none; border-radius: 8px;
    padding: 8px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
  }}
  button.btn.ghost {{
    background: var(--panel-2); border: 1px solid var(--border); color: var(--text);
  }}
  button.btn.danger {{ background: rgba(244,63,94,0.18); border: 1px solid rgba(244,63,94,0.45); color: #fda4af; }}
  .bar-wrap {{ height: 8px; background: #1a2538; border-radius: 999px; overflow: hidden; }}
  .bar-fill {{ height: 100%; background: linear-gradient(90deg, var(--c9), var(--cyan)); border-radius: 999px; }}
  .bar-fill.green {{ background: linear-gradient(90deg, #059669, var(--green)); }}
  .bar-fill.red {{ background: linear-gradient(90deg, #e11d48, var(--red)); }}
  .tag {{
    display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); color: var(--cyan);
  }}
  .tag.pos {{ color: var(--green); border-color: rgba(16,185,129,0.35); }}
  .tag.neg {{ color: var(--red); border-color: rgba(244,63,94,0.35); }}
  .tag.warn {{ color: var(--amber); border-color: rgba(245,158,11,0.35); }}
  .draft-slot {{
    display: flex; align-items: center; justify-content: space-between; gap: 8px;
    padding: 9px 12px; border-radius: 8px; border: 1px dashed var(--border); background: var(--panel-2);
    margin-bottom: 8px; min-height: 40px; font-size: 13px;
  }}
  .draft-slot.filled {{ border-style: solid; border-color: rgba(0, 158, 224, 0.5); }}
  .draft-slot.opp.filled {{ border-color: rgba(244, 63, 94, 0.5); }}
  .char-chip {{
    display: inline-flex; align-items: center; gap: 6px; padding: 6px 10px;
    border-radius: 8px; border: 1px solid var(--border); background: var(--panel-2);
    font-size: 12px; cursor: pointer; margin: 3px;
  }}
  .char-chip:hover {{ border-color: var(--c9); background: rgba(0,158,224,0.12); }}
  .char-chip.disabled {{ opacity: 0.32; pointer-events: none; }}
  .prob-banner {{
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 14px 18px; border-radius: 12px; background: linear-gradient(90deg, rgba(0,158,224,0.18), rgba(14,22,36,0.95));
    border: 1px solid rgba(0, 158, 224, 0.45); margin-bottom: 16px;
  }}
  .exploit-item {{
    padding: 10px 12px; border-radius: 8px; background: var(--panel-2);
    border-left: 3px solid var(--c9); margin-bottom: 8px; font-size: 13px;
  }}
  pre.dossier-md {{
    background: #05080f; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px; overflow-x: auto; font-size: 12px; max-height: 460px; white-space: pre-wrap;
  }}
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo-badge">C9</div>
    <div>
      <h1>Cloud9 Tactical Intelligence &amp; Draft Studio</h1>
      <div class="sub">Sky's The Limit 2026 &bull; Bradley-Terry Ratings &bull; Minimax Map Veto &bull; Live Draft Optimizer</div>
    </div>
  </div>
  <div class="controls">
    <div class="seg" id="titleSwitch">
      <button data-title="val" class="active">VALORANT</button>
      <button data-title="lol">League of Legends</button>
    </div>
    <span class="pill ok" id="validPill">Loading...</span>
    <span class="pill" id="modePill">Live Mode</span>
  </div>
</header>

<nav class="tabs" id="navTabs">
  <button class="active" data-tab="overview">1. Power Rankings &amp; Cloud9</button>
  <button data-tab="scouting">2. Team Scouting &amp; Pools</button>
  <button data-tab="matchup">3. Matchup &amp; Veto Simulator</button>
  <button data-tab="draft">4. Interactive Draft Studio</button>
  <button data-tab="matrix">5. Synergy &amp; Counter Matrix</button>
</nav>

<main>
  <!-- TAB 1: OVERVIEW -->
  <section class="tab-pane active" id="tab-overview">
    <div class="grid g-4" id="kpiStrip" style="margin-bottom:16px;"></div>
    <div class="grid g-3" id="c9Cards" style="margin-bottom:16px;"></div>
    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px;">
        <h2 style="margin:0;">Global Power Rankings (Bradley-Terry MLE + Time-Decayed Elo)</h2>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <input type="text" id="lbSearch" placeholder="Filter team or circuit..." />
          <select id="lbCircuit"><option value="">All Circuits</option></select>
        </div>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>#</th><th>Team</th><th>Circuit</th><th>BT-Elo</th><th>Elo</th>
              <th>Record</th><th>Win%</th><th>Last 10</th><th>Streak</th>
            </tr>
          </thead>
          <tbody id="lbBody"></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 2: TEAM SCOUTING -->
  <section class="tab-pane" id="tab-scouting">
    <div class="card" style="margin-bottom:16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
      <strong>Select Team:</strong>
      <select id="scoutTeamSelect" style="min-width:260px;"></select>
      <span class="kpi-sub" id="scoutTeamMeta"></span>
    </div>
    <div class="grid g-2" style="margin-bottom:16px;">
      <div class="card" id="scoutOverviewCard"></div>
      <div class="card" id="scoutMapsCard"></div>
    </div>
    <div class="card" id="scoutPlayersCard"></div>
  </section>

  <!-- TAB 3: MATCHUP & VETO -->
  <section class="tab-pane" id="tab-matchup">
    <div class="card" style="margin-bottom:16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
      <label>Our Team <select id="mTeamA"></select></label>
      <label>Opponent <select id="mTeamB"></select></label>
      <label>Format <select id="mFormat"><option value="3">Best of 3</option><option value="5">Best of 5</option></select></label>
      <button class="btn" id="runMatchupBtn">Simulate Matchup</button>
      <button class="btn ghost" id="toggleDossierBtn">View/Export Dossier</button>
    </div>
    <div id="matchupSummary"></div>
    <div class="grid g-2" style="margin-top:16px;">
      <div class="card" id="vetoCard"></div>
      <div class="card" id="exploitsCard"></div>
    </div>
    <div class="card" id="dossierCard" style="display:none;margin-top:16px;">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
        <h3 style="margin:0;">Scouting Dossier (Markdown)</h3>
        <button class="btn ghost" id="downloadDossierBtn">Download .md</button>
      </div>
      <pre class="dossier-md" id="dossierPre"></pre>
    </div>
  </section>

  <!-- TAB 4: INTERACTIVE DRAFT STUDIO -->
  <section class="tab-pane" id="tab-draft">
    <div class="card" style="margin-bottom:16px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;">
      <label>Our Team <select id="dTeamA"></select></label>
      <label>Opponent <select id="dTeamB"></select></label>
      <label>Our Side <select id="dSide"></select></label>
      <label id="dMapWrap">Map <select id="dMap"></select></label>
      <label>Click Action
        <select id="dActionMode">
          <option value="our_pick">Add to Our Picks</option>
          <option value="opp_pick">Add to Opp Picks</option>
          <option value="ban">Add to Bans</option>
        </select>
      </label>
      <label>AI Rec Mode
        <select id="dRecPhase">
          <option value="pick">Recommend Pick</option>
          <option value="ban">Recommend Ban</option>
          <option value="auto">Auto Pro Sequence</option>
        </select>
      </label>
      <button class="btn danger" id="dResetBtn">Reset Draft</button>
    </div>

    <div class="prob-banner" id="draftProbBanner"></div>

    <div class="grid g-3" style="margin-bottom:16px;">
      <div class="card">
        <h3 id="dOurTitle">Our Comp (0/5)</h3>
        <div id="dOurSlots"></div>
        <div style="margin-top:10px;">
          <div class="kpi-lbl">Bans</div>
          <div id="dBanChips" style="margin-top:6px;"></div>
        </div>
      </div>
      <div class="card">
        <h3>AI Top Tactical Recommendations</h3>
        <div class="kpi-sub" style="margin-bottom:8px;">Click any recommendation to apply it directly to the board.</div>
        <div id="dRecs"></div>
      </div>
      <div class="card">
        <h3 id="dOppTitle">Opponent Comp (0/5)</h3>
        <div id="dOppSlots"></div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:10px;">
        <h3 style="margin:0;">Character Pool (Click to Draft / Ban)</h3>
        <input type="text" id="dCharFilter" placeholder="Search character or role..." />
      </div>
      <div id="dCharGrid"></div>
    </div>
  </section>

  <!-- TAB 5: SYNERGY & COUNTER MATRIX -->
  <section class="tab-pane" id="tab-matrix">
    <div class="card" style="margin-bottom:16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;">
      <strong>Inspect Agent / Champion:</strong>
      <select id="mxCharSelect" style="min-width:220px;"></select>
      <span id="mxCharMeta" class="kpi-sub"></span>
    </div>
    <div class="grid g-3">
      <div class="card" id="mxSynCard"></div>
      <div class="card" id="mxGoodCard"></div>
      <div class="card" id="mxWeakCard"></div>
    </div>
  </section>
</main>

<script>
const EMBEDDED = {bundle_json};
const state = {{
  title: 'val',
  health: null,
  leaderboard: [],
  teamDetailsCache: {{}},
  characters: [],
  draft: {{ ourPicks: [], oppPicks: [], bans: [] }},
  lastDossierMd: '',
}};

const VAL_MAPS = ['haven', 'lotus', 'split', 'ascent', 'pearl', 'sunset', 'bind', 'icebox', 'fracture', 'corrode', 'breeze', 'abyss'];

async function apiGet(url) {{
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}}

async function apiPost(url, body) {{
  const res = await fetch(url, {{
    method: 'POST',
    headers: {{ 'Content-Type': 'application/json' }},
    body: JSON.stringify(body),
  }});
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}}

function pct(v) {{ return ((v || 0) * 100).toFixed(1) + '%'; }}
function signedPct(v) {{ const s = v >= 0 ? '+' : ''; return s + (v * 100).toFixed(1) + '%'; }}

async function init() {{
  document.querySelectorAll('#titleSwitch button').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('#titleSwitch button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.title = btn.dataset.title;
      state.draft = {{ ourPicks: [], oppPicks: [], bans: [] }};
      loadTitle();
    }});
  }});

  document.querySelectorAll('#navTabs button').forEach(btn => {{
    btn.addEventListener('click', () => {{
      document.querySelectorAll('#navTabs button').forEach(b => b.classList.remove('active'));
      document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));
      btn.classList.add('active');
      document.getElementById('tab-' + btn.dataset.tab).classList.add('active');
    }});
  }});

  document.getElementById('lbSearch').addEventListener('input', renderLeaderboard);
  document.getElementById('lbCircuit').addEventListener('change', renderLeaderboard);
  document.getElementById('scoutTeamSelect').addEventListener('change', loadScoutTeam);
  document.getElementById('runMatchupBtn').addEventListener('click', runMatchup);
  document.getElementById('toggleDossierBtn').addEventListener('click', () => {{
    const card = document.getElementById('dossierCard');
    card.style.display = card.style.display === 'none' ? 'block' : 'none';
  }});
  document.getElementById('downloadDossierBtn').addEventListener('click', () => {{
    const blob = new Blob([state.lastDossierMd], {{ type: 'text/markdown' }});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `cloud9_dossier_${{state.title}}.md`;
    a.click();
  }});

  ['dTeamA','dTeamB','dSide','dMap','dRecPhase'].forEach(id => {{
    document.getElementById(id).addEventListener('change', updateDraftRecs);
  }});
  document.getElementById('dResetBtn').addEventListener('click', () => {{
    state.draft = {{ ourPicks: [], oppPicks: [], bans: [] }};
    renderDraftBoard();
    updateDraftRecs();
  }});
  document.getElementById('dCharFilter').addEventListener('input', renderDraftCharGrid);
  document.getElementById('mxCharSelect').addEventListener('change', loadMatrixChar);

  if (EMBEDDED) {{
    document.getElementById('modePill').textContent = 'Offline Aggregate Report';
    state.health = EMBEDDED.health;
  }} else {{
    state.health = await apiGet('/api/health');
  }}
  const h = state.health;
  document.getElementById('validPill').textContent =
    `${{h.val_valid_games + h.lol_valid_games}} valid games (${{h.val_invalid_filtered + h.lol_invalid_filtered}} invalid filtered)`;
  await loadTitle();
}}

async function loadTitle() {{
  const t = state.title;
  if (EMBEDDED) {{
    const tb = EMBEDDED.titles[t];
    state.leaderboard = tb.leaderboard;
    state.characters = tb.characters;
  }} else {{
    const [lbRes, chRes] = await Promise.all([
      apiGet(`/api/teams?title=${{t}}`),
      apiGet(`/api/characters?title=${{t}}`),
    ]);
    state.leaderboard = lbRes.teams;
    state.characters = chRes.characters;
  }}

  // Populate KPI strip
  const h = state.health;
  const vg = t === 'val' ? h.val_valid_games : h.lol_valid_games;
  const ig = t === 'val' ? h.val_invalid_filtered : h.lol_invalid_filtered;
  const fs = h.feed_status;
  const zstCnt = t === 'val' ? `${{fs.val_zst_present}}/${{fs.val_series_indexed}}` : `${{fs.lol_zst_present}}/${{fs.lol_series_indexed}}`;
  document.getElementById('kpiStrip').innerHTML = `
    <div class="card"><div class="kpi-lbl">Valid Finished Games</div><div class="kpi-val">${{vg.toLocaleString()}}</div><div class="kpi-sub">${{ig}} invalid sessions excluded</div></div>
    <div class="card"><div class="kpi-lbl">Ranked Teams</div><div class="kpi-val">${{state.leaderboard.length}}</div><div class="kpi-sub">Time-decayed BT + Elo</div></div>
    <div class="card"><div class="kpi-lbl">${{t === 'val' ? 'Agents' : 'Champions'}}</div><div class="kpi-val">${{state.characters.length}}</div><div class="kpi-sub">Empirical role &amp; synergy graph</div></div>
    <div class="card"><div class="kpi-lbl">.zst Event Feeds</div><div class="kpi-val">${{zstCnt}}</div><div class="kpi-sub">${{fs.streaming_ready ? 'Live stream active' : 'Sparse metadata mode'}}</div></div>
  `;

  // Cloud9 cards
  const c9Teams = state.leaderboard.filter(x => x.team_name.toLowerCase().includes('cloud9'));
  document.getElementById('c9Cards').innerHTML = c9Teams.map(c => `
    <div class="card c9-card">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <h3 style="margin:0;color:var(--cyan);font-size:16px;">${{c.team_name}}</h3>
        <span class="tag">${{c.circuit}}</span>
      </div>
      <div style="display:flex;gap:18px;margin-top:10px;flex-wrap:wrap;">
        <div><div class="kpi-lbl">BT-Elo</div><div style="font-size:20px;font-weight:800;">${{c.bt_elo.toFixed(0)}}</div></div>
        <div><div class="kpi-lbl">Record</div><div style="font-size:20px;font-weight:800;">${{c.wins}}-${{c.games - c.wins}} <span style="font-size:13px;color:var(--muted);">(${{pct(c.win_rate)}})</span></div></div>
        <div><div class="kpi-lbl">Last 10</div><div style="font-size:20px;font-weight:800;">${{pct(c.recent_form_wr)}}</div></div>
      </div>
    </div>
  `).join('');

  // Circuits dropdown
  const circuits = [...new Set(state.leaderboard.map(x => x.circuit))].sort();
  document.getElementById('lbCircuit').innerHTML = '<option value="">All Circuits</option>' +
    circuits.map(c => `<option value="${{c}}">${{c}}</option>`).join('');
  renderLeaderboard();

  // Populate team selectors
  const opts = state.leaderboard.map(r => `<option value="${{r.team_id}}">${{r.team_name}} (${{r.circuit}}, BT ${{r.bt_elo.toFixed(0)}})</option>`).join('');
  ['scoutTeamSelect','mTeamA','mTeamB','dTeamA','dTeamB'].forEach(id => {{
    document.getElementById(id).innerHTML = opts;
  }});

  const c9Default = c9Teams[0]?.team_id || state.leaderboard[0]?.team_id;
  const oppDefaultName = t === 'val' ? 'Sentinels' : 'FlyQuest';
  const oppDefault = state.leaderboard.find(x => x.team_name === oppDefaultName)?.team_id || state.leaderboard[1]?.team_id;
  document.getElementById('scoutTeamSelect').value = c9Default;
  document.getElementById('mTeamA').value = c9Default;
  document.getElementById('mTeamB').value = oppDefault;
  document.getElementById('dTeamA').value = c9Default;
  document.getElementById('dTeamB').value = oppDefault;

  // Draft Side & Map controls
  document.getElementById('dSide').innerHTML = t === 'val'
    ? '<option value="attacker">Attacker Start</option><option value="defender">Defender Start</option>'
    : '<option value="blue">Blue Side</option><option value="red">Red Side</option>';
  document.getElementById('dMapWrap').style.display = t === 'val' ? 'inline-block' : 'none';
  document.getElementById('dMap').innerHTML = VAL_MAPS.map(m => `<option value="${{m}}">${{m[0].toUpperCase()+m.slice(1)}}</option>`).join('');

  // Matrix char dropdown
  document.getElementById('mxCharSelect').innerHTML = state.characters
    .map(c => `<option value="${{c.name}}">${{c.name}} (${{c.role}}, ${{c.games}}g)</option>`).join('');

  await Promise.all([loadScoutTeam(), runMatchup(), loadMatrixChar()]);
  renderDraftBoard();
  renderDraftCharGrid();
  await updateDraftRecs();
}}

function renderLeaderboard() {{
  const q = document.getElementById('lbSearch').value.toLowerCase();
  const cf = document.getElementById('lbCircuit').value;
  const rows = state.leaderboard.filter(r =>
    (!cf || r.circuit === cf) &&
    (!q || r.team_name.toLowerCase().includes(q) || r.circuit.toLowerCase().includes(q))
  );
  document.getElementById('lbBody').innerHTML = rows.slice(0, 60).map((r, i) => `
    <tr class="clickable" onclick="jumpToTeam('${{r.team_id}}')">
      <td>${{i + 1}}</td>
      <td><strong>${{r.team_name}}</strong></td>
      <td><span class="tag">${{r.circuit}}</span></td>
      <td><strong>${{r.bt_elo.toFixed(0)}}</strong></td>
      <td>${{r.elo.toFixed(0)}}</td>
      <td>${{r.wins}}-${{r.games - r.wins}}</td>
      <td>${{pct(r.win_rate)}}</td>
      <td>${{pct(r.recent_form_wr)}}</td>
      <td><span class="tag ${{r.streak >= 0 ? 'pos' : 'neg'}}">${{r.streak > 0 ? '+'+r.streak : r.streak}}</span></td>
    </tr>
  `).join('');
}}

function jumpToTeam(teamId) {{
  document.getElementById('scoutTeamSelect').value = teamId;
  document.querySelector('[data-tab="scouting"]').click();
  loadScoutTeam();
}}

async function getTeamDetails(teamId) {{
  const key = state.title + ':' + teamId;
  if (state.teamDetailsCache[key]) return state.teamDetailsCache[key];
  let data;
  if (EMBEDDED) {{
    data = EMBEDDED.titles[state.title].team_details[teamId];
  }} else {{
    data = await apiGet(`/api/team?title=${{state.title}}&team=${{encodeURIComponent(teamId)}}`);
  }}
  if (data) state.teamDetailsCache[key] = data;
  return data;
}}

async function loadScoutTeam() {{
  const tid = document.getElementById('scoutTeamSelect').value;
  const data = await getTeamDetails(tid);
  if (!data) {{
    document.getElementById('scoutOverviewCard').innerHTML = '<p>Team details not included in offline slice. Run live server for all 205 teams.</p>';
    return;
  }}
  const r = data.rating;
  document.getElementById('scoutTeamMeta').textContent = `${{r.circuit}} • ${{r.series_count}} series • ${{r.games}} valid games`;
  const sideHtml = Object.entries(r.side_splits || {{}}).map(([s, st]) => `
    <div style="margin-bottom:8px;">
      <div style="display:flex;justify-content:space-between;font-size:12px;">
        <strong>${{s.toUpperCase()}}</strong>
        <span>${{st.wins}}/${{st.games}} (${{pct(st.win_rate)}}) [CI ${{pct(st.wilson_low)}}–${{pct(st.wilson_high)}}]</span>
      </div>
      <div class="bar-wrap"><div class="bar-fill" style="width:${{st.win_rate*100}}%"></div></div>
    </div>
  `).join('');
  document.getElementById('scoutOverviewCard').innerHTML = `
    <h3>${{r.team_name}} — Profile &amp; Side Splits</h3>
    <div class="grid g-4" style="margin-bottom:12px;">
      <div><div class="kpi-lbl">BT-Elo</div><div style="font-size:20px;font-weight:800;">${{r.bt_elo.toFixed(0)}}</div></div>
      <div><div class="kpi-lbl">Elo</div><div style="font-size:20px;font-weight:800;">${{r.elo.toFixed(0)}}</div></div>
      <div><div class="kpi-lbl">Win Rate</div><div style="font-size:20px;font-weight:800;">${{pct(r.win_rate)}}</div></div>
      <div><div class="kpi-lbl">Last 10</div><div style="font-size:20px;font-weight:800;">${{pct(r.recent_form_wr)}}</div></div>
    </div>
    ${{sideHtml}}
  `;

  const maps = Object.values(r.map_ratings || {{}});
  document.getElementById('scoutMapsCard').innerHTML = `
    <h3>Map Pool (Bayesian Shrunk Win Rates)</h3>
    <table><thead><tr><th>Map</th><th>W-L</th><th>Raw</th><th>Shrunk</th><th>Avg Diff</th></tr></thead>
    <tbody>${{maps.map(m => `
      <tr>
        <td><strong>${{m.map_name.toUpperCase()}}</strong></td>
        <td>${{m.wins}}-${{m.games - m.wins}}</td>
        <td>${{pct(m.raw_win_rate)}}</td>
        <td><strong>${{pct(m.shrunk_win_rate)}}</strong></td>
        <td>${{m.avg_round_diff >= 0 ? '+' : ''}}${{m.avg_round_diff.toFixed(1)}}</td>
      </tr>`).join('')}}
    </tbody></table>
  `;

  document.getElementById('scoutPlayersCard').innerHTML = `
    <h3>Active Roster &amp; Signature Character Pools</h3>
    <table><thead><tr><th>Player</th><th>Role</th><th>Games</th><th>Top Signature Picks (W/G • Win% • Comfort)</th></tr></thead>
    <tbody>${{(data.pools.players || []).map(pl => `
      <tr>
        <td><strong>${{pl.player_name}}</strong></td>
        <td><span class="tag">${{pl.role}}</span></td>
        <td>${{pl.games}}</td>
        <td>${{pl.signature_picks.slice(0,5).map(p =>
          `<span class="tag ${{p.win_rate >= 0.55 ? 'pos' : ''}}" style="margin:2px;">${{p.character}} ${{p.wins}}/${{p.games}} (${{pct(p.win_rate)}}, C:${{p.comfort_score.toFixed(0)}})</span>`
        ).join(' ')}}</td>
      </tr>`).join('')}}
    </tbody></table>
  `;
}}

async function runMatchup() {{
  const ta = document.getElementById('mTeamA').value;
  const tb = document.getElementById('mTeamB').value;
  const bo = parseInt(document.getElementById('mFormat').value, 10);
  let dossier;
  if (EMBEDDED) {{
    const pre = EMBEDDED.titles[state.title].default_matchups.find(d => d.matchup.team_a.team_id === ta && d.matchup.team_b.team_id === tb && d.best_of === bo);
    dossier = pre || EMBEDDED.titles[state.title].default_matchups[0];
  }} else {{
    dossier = await apiGet(`/api/dossier?title=${{state.title}}&team_a=${{encodeURIComponent(ta)}}&team_b=${{encodeURIComponent(tb)}}&format=${{bo}}`);
  }}
  if (!dossier) return;
  const m = dossier.matchup;
  const sim = m.simulation;
  state.lastDossierMd = dossier.markdown || '';
  document.getElementById('dossierPre').textContent = state.lastDossierMd;

  const scoreBars = Object.entries(sim.score_distribution).map(([sc, pr]) => `
    <div style="display:flex;align-items:center;gap:10px;margin:4px 0;font-size:12px;">
      <span style="width:90px;">${{m.team_a.team_name}} ${{sc}}</span>
      <div class="bar-wrap" style="flex:1;"><div class="bar-fill ${{sc[0]>sc[2]?'green':'red'}}" style="width:${{pr*100}}%"></div></div>
      <span style="width:48px;text-align:right;">${{pct(pr)}}</span>
    </div>
  `).join('');

  document.getElementById('matchupSummary').innerHTML = `
    <div class="prob-banner">
      <div>
        <div class="kpi-lbl">Bo${{bo}} Series Projection</div>
        <div style="font-size:20px;font-weight:800;">${{m.team_a.team_name}} vs ${{m.team_b.team_name}}</div>
        <div class="kpi-sub">Head-to-Head: ${{m.head_to_head.team_a_wins}}-${{m.head_to_head.team_b_wins}} (${{m.head_to_head.games}} games)</div>
      </div>
      <div style="text-align:right;">
        <div class="kpi-lbl">${{m.team_a.team_name}} Series Win%</div>
        <div style="font-size:32px;font-weight:800;color:var(--cyan);">${{pct(sim.exact_win_prob)}}</div>
        <div class="kpi-sub">MC ${{sim.n_sims}} sims: ${{pct(sim.mc_win_prob)}}</div>
      </div>
    </div>
    <div class="card"><h3>Scoreline Distribution</h3>${{scoreBars}}</div>
  `;

  if (m.veto_plan) {{
    document.getElementById('vetoCard').innerHTML = `
      <h3>Optimal Minimax Map-Veto Sequence</h3>
      <div class="kpi-sub" style="margin-bottom:10px;">Projected Maps: <strong>${{m.veto_plan.played_maps.map(x=>x.toUpperCase()).join(' → ')}}</strong></div>
      <table><thead><tr><th>#</th><th>Team</th><th>Action</th><th>Map</th><th>Win%</th></tr></thead>
      <tbody>${{m.veto_plan.steps.map(s => `
        <tr>
          <td>${{s.step}}</td><td>${{s.team}}</td>
          <td><span class="tag ${{s.action==='ban'?'neg':s.action==='pick'?'pos':'warn'}}">${{s.action.toUpperCase()}}</span></td>
          <td><strong>${{s.map.toUpperCase()}}</strong></td><td>${{pct(s.team_a_map_win_prob)}}</td>
        </tr>`).join('')}}
      </tbody></table>
    `;
  }} else {{
    document.getElementById('vetoCard').innerHTML = `
      <h3>Side Selection Win Probabilities</h3>
      <table><thead><tr><th>Side</th><th>Win Probability</th></tr></thead>
      <tbody>${{m.map_breakdown.map(x => `<tr><td>${{x.map}}</td><td><strong>${{pct(x.team_a_matchup_prob)}}</strong></td></tr>`).join('')}}</tbody></table>
    `;
  }}

  document.getElementById('exploitsCard').innerHTML = `
    <h3>Tactical Exploits &amp; Target Bans</h3>
    ${{(m.exploits || []).map(e => `<div class="exploit-item">${{e}}</div>`).join('') || '<p class="kpi-sub">Balanced matchup profile.</p>'}}
    <h3 style="margin-top:14px;">Priority Bans</h3>
    ${{(dossier.ban_priorities || []).slice(0,4).map(b => `<div class="exploit-item" style="border-color:var(--red);"><strong>BAN ${{b.character}}</strong>: ${{b.rationale}}</div>`).join('')}}
  `;
}}

function renderDraftBoard() {{
  const renderSlots = (arr, isOpp) => [0,1,2,3,4].map(i => {{
    const val = arr[i];
    if (!val) return `<div class="draft-slot ${{isOpp?'opp':''}}"><span>Slot ${{i+1}} — Empty</span></div>`;
    return `<div class="draft-slot ${{isOpp?'opp':''}} filled">
      <strong>${{val}}</strong>
      <button class="btn ghost" style="padding:2px 8px;font-size:11px;" onclick="removeDraftPick('${{isOpp?'opp':'our'}}',${{i}})">✕</button>
    </div>`;
  }}).join('');
  document.getElementById('dOurTitle').textContent = `Our Comp (${{state.draft.ourPicks.length}}/5)`;
  document.getElementById('dOppTitle').textContent = `Opponent Comp (${{state.draft.oppPicks.length}}/5)`;
  document.getElementById('dOurSlots').innerHTML = renderSlots(state.draft.ourPicks, false);
  document.getElementById('dOppSlots').innerHTML = renderSlots(state.draft.oppPicks, true);
  document.getElementById('dBanChips').innerHTML = state.draft.bans.map((b, i) =>
    `<span class="tag neg" style="margin:2px;cursor:pointer;" onclick="removeBan(${{i}})">${{b}} ✕</span>`
  ).join('') || '<span class="kpi-sub">None</span>';
}}

window.removeDraftPick = (who, idx) => {{
  if (who === 'our') state.draft.ourPicks.splice(idx, 1);
  else state.draft.oppPicks.splice(idx, 1);
  renderDraftBoard(); renderDraftCharGrid(); updateDraftRecs();
}};
window.removeBan = (idx) => {{
  state.draft.bans.splice(idx, 1);
  renderDraftBoard(); renderDraftCharGrid(); updateDraftRecs();
}};

function applyCharToDraft(name, forceMode) {{
  const mode = forceMode || document.getElementById('dActionMode').value;
  if (mode === 'ban') {{
    if (!state.draft.bans.includes(name)) state.draft.bans.push(name);
  }} else if (mode === 'opp_pick') {{
    if (state.draft.oppPicks.length < 5 && !state.draft.oppPicks.includes(name)) state.draft.oppPicks.push(name);
  }} else {{
    if (state.draft.ourPicks.length < 5 && !state.draft.ourPicks.includes(name)) state.draft.ourPicks.push(name);
  }}
  renderDraftBoard(); renderDraftCharGrid(); updateDraftRecs();
}}

function renderDraftCharGrid() {{
  const q = document.getElementById('dCharFilter').value.toLowerCase();
  const taken = new Set([...state.draft.bans, ...(state.title==='lol'?state.draft.oppPicks:[]), ...state.draft.ourPicks]);
  const list = state.characters.filter(c => !q || c.name.toLowerCase().includes(q) || c.role.toLowerCase().includes(q));
  document.getElementById('dCharGrid').innerHTML = list.map(c => `
    <span class="char-chip ${{taken.has(c.name) ? 'disabled' : ''}}" onclick="applyCharToDraft('${{c.name.replace(/'/g, "\\\\'")}}')">
      <strong>${{c.name}}</strong><span class="tag">${{c.role}}</span>
    </span>
  `).join('');
}}

function offlineRecommend() {{
  const tb = EMBEDDED.titles[state.title];
  const taId = document.getElementById('dTeamA').value;
  const tbId = document.getElementById('dTeamB').value;
  const ra = state.leaderboard.find(x => x.team_id === taId);
  const rb = state.leaderboard.find(x => x.team_id === tbId);
  const btProb = ra.bt_strength / (ra.bt_strength + rb.bt_strength);
  const phase = document.getElementById('dRecPhase').value === 'ban' ? 'ban' : 'pick';
  const taken = new Set([...state.draft.bans, ...state.draft.ourPicks, ...(state.title==='lol'?state.draft.oppPicks:[])]);
  const recs = state.characters.filter(c => !taken.has(c.name) && c.games >= 5).map(c => {{
    let syn = 0;
    state.draft.ourPicks.forEach(p => {{
      const k = [c.name.toLowerCase(), p.toLowerCase()].sort().join('|');
      syn += tb.pair_syn[k] || 0;
    }});
    let ctr = 0;
    state.draft.oppPicks.forEach(p => {{
      const k = c.name.toLowerCase() + '|' + p.toLowerCase();
      ctr += tb.pair_ctr[k] || 0;
    }});
    const delta = (c.shrunk_win_rate - 0.5) * 0.25 + syn * 0.8 + ctr * 0.7;
    return {{
      character: c.name, role: c.role, action: phase,
      win_prob_after: Math.max(0.05, Math.min(0.95, btProb + delta)),
      win_prob_delta: delta,
      rationale: `Meta ${{pct(c.shrunk_win_rate)}} shrunk WR • Syn ${{signedPct(syn)}} • Ctr ${{signedPct(ctr)}}`,
    }};
  }}).sort((a,b) => b.win_prob_delta - a.win_prob_delta).slice(0, 8);
  return {{
    current_win_prob: btProb, step_label: phase.toUpperCase(), missing_roles: [], recommendations: recs,
  }};
}}

async function updateDraftRecs() {{
  const payload = {{
    title: state.title,
    our_team: document.getElementById('dTeamA').value,
    opp_team: document.getElementById('dTeamB').value,
    our_side: document.getElementById('dSide').value,
    map_name: state.title === 'val' ? document.getElementById('dMap').value : null,
    bans: state.draft.bans,
    our_picks: state.draft.ourPicks,
    opp_picks: state.draft.oppPicks,
    phase: document.getElementById('dRecPhase').value,
    top_k: 8,
  }};
  const res = EMBEDDED ? offlineRecommend() : await apiPost('/api/draft/recommend', payload);
  document.getElementById('draftProbBanner').innerHTML = `
    <div>
      <div class="kpi-lbl">Live Draft State &bull; ${{res.step_label}}</div>
      <div style="font-size:15px;font-weight:700;">Open Roles: ${{(res.missing_roles || []).join(', ') || 'All Core Roles Covered'}}</div>
    </div>
    <div style="text-align:right;">
      <div class="kpi-lbl">Projected Win Probability</div>
      <div style="font-size:28px;font-weight:800;color:var(--cyan);">${{pct(res.current_win_prob)}}</div>
    </div>
  `;
  document.getElementById('dRecs').innerHTML = (res.recommendations || []).map(r => `
    <div class="exploit-item" style="cursor:pointer;" onclick="applyCharToDraft('${{r.character.replace(/'/g, "\\\\'")}}','${{r.action==='ban'?'ban':'our_pick'}}')">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <span><strong>${{r.action.toUpperCase()}} ${{r.character}}</strong> <span class="tag">${{r.role}}</span></span>
        <span class="tag ${{r.win_prob_delta >= 0 ? 'pos' : 'neg'}}">${{pct(r.win_prob_after)}} (${{signedPct(r.win_prob_delta)}})</span>
      </div>
      <div class="kpi-sub">${{r.rationale}}</div>
    </div>
  `).join('');
}}

async function loadMatrixChar() {{
  const cname = document.getElementById('mxCharSelect').value;
  if (!cname) return;
  const meta = state.characters.find(c => c.name === cname);
  document.getElementById('mxCharMeta').textContent = meta
    ? `${{meta.role}} • ${{meta.wins}}/${{meta.games}} (${{pct(meta.raw_win_rate)}} raw, ${{pct(meta.shrunk_win_rate)}} shrunk) • ${{pct(meta.pick_rate)}} pick rate`
    : '';
  let data;
  if (EMBEDDED) {{
    const tb = EMBEDDED.titles[state.title];
    data = {{
      synergies: tb.synergies[cname] || [],
      counters: tb.counters[cname] || {{ good_against: [], weak_against: [] }},
    }};
  }} else {{
    data = await apiGet(`/api/synergies?title=${{state.title}}&character=${{encodeURIComponent(cname)}}`);
  }}
  const tbl = (rows, key, label) => `
    <table><thead><tr><th>Character</th><th>Role</th><th>W/G</th><th>${{label}}</th></tr></thead>
    <tbody>${{rows.map(x => `
      <tr><td><strong>${{x.character}}</strong></td><td><span class="tag">${{x.role}}</span></td>
      <td>${{x.wins}}/${{x.games}}</td>
      <td><span class="tag ${{x[key]>=0?'pos':'neg'}}">${{signedPct(x[key])}}</span></td></tr>`).join('')}}
    </tbody></table>`;
  document.getElementById('mxSynCard').innerHTML = `<h3>Best Teammate Synergies</h3>${{tbl(data.synergies, 'synergy_lift', 'Lift')}}`;
  document.getElementById('mxGoodCard').innerHTML = `<h3>Strongest Matchups</h3>${{tbl(data.counters.good_against, 'counter_delta', 'Delta')}}`;
  document.getElementById('mxWeakCard').innerHTML = `<h3>Hardest Counters / Threats</h3>${{tbl(data.counters.weak_against, 'counter_delta', 'Delta')}}`;
}}

init();
</script>
</body>
</html>
"""


def export_standalone_html(
    output_path: str,
    *,
    data_dir: str | None = None,
) -> str:
    """Write a self-contained offline interactive War-Room HTML report."""
    from pathlib import Path

    bundle = build_embedded_bundle(data_dir=data_dir)
    html = render_war_room_html(embedded_bundle=bundle)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return str(out)
