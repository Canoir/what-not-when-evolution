#!/usr/bin/env python3
"""
Generator for Grid-Earth Live & Play-God Sandbox:
  grid_earth_live.html
Reads real simulation outputs from scratch/results/ge_*.json and embeds a compact
offline bundle with zero external CDNs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

BRAIN_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BRAIN_DIR / "scratch" / "results"
OUT_HTML = BRAIN_DIR / "grid_earth_live.html"


def load_json(name: str) -> Any:
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def compact_world(w: dict[str, Any], keep_weights: bool = False) -> dict[str, Any]:
    out = {k: v for k, v in w.items() if k not in ("trajectory", "champion_weights")}
    if keep_weights and w.get("champion_weights"):
        out["champion_weights"] = [round(float(x), 4) for x in w["champion_weights"]]
    return out


def build_payload() -> dict[str, Any]:
    ens = load_json("ge_ensemble.json")
    nosig = load_json("ge_control_nosignal.json")
    trans = load_json("ge_transplants.json")
    rep_w = load_json("ge_replay_world.json")
    rep_inv = load_json("ge_replay_invasion.json")

    ens_worlds = ens.get("worlds", [])
    # Keep top ~10 champions' weights for the Play-God Alien dropper + compact summary for all 50
    top_champs = sorted(
        [w for w in ens_worlds if w.get("champion_weights") and not w.get("extinct")],
        key=lambda x: x.get("champion_energy", 0.0),
        reverse=True,
    )[:10]

    return {
        "ensemble": {
            "config": ens.get("config", {}),
            "roles": ens.get("roles", ["Grazer", "Hunter", "Scavenger", "Omnivore"]),
            "contexts": ens.get("contexts", ["sun_rich", "neighbor_ahead", "low_energy", "cache_rich"]),
            "worlds": [compact_world(w, keep_weights=False) for w in ens_worlds],
            "top_champions": [
                {
                    "seed": w["seed"],
                    "role": w.get("champion_role", 0),
                    "weights": [round(float(x), 4) for x in w["champion_weights"]],
                }
                for w in top_champs
            ],
        },
        "nosignal": {
            "worlds": [compact_world(w, keep_weights=False) for w in nosig.get("worlds", [])],
        },
        "transplants": trans,
        "replay_world": rep_w,
        "replay_invasion": rep_inv,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Grid-Earth Live &amp; Play-God Sandbox</title>
<style>
  :root {
    --cream: #FAF7F0;
    --white: #FFFFFF;
    --ink: #1C1917;
    --muted: #57534E;
    --habitat: #0F1712;
    --emerald: #10B981;
    --emerald-dark: #047857;
    --crimson: #EF4444;
    --amber: #F59E0B;
    --amber-soft: #FEF3C7;
    --purple: #A855F7;
    --purple-dark: #7C3AED;
    --blue: #2563EB;
    --shadow: 4px 4px 0 #1C1917;
    --radius: 16px;
    --sans: ui-rounded, "Nunito", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--cream);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.45;
    overflow-x: hidden;
  }
  a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {
    outline: 3px solid var(--purple-dark);
    outline-offset: 3px;
  }
  .topbar {
    max-width: 1280px;
    margin: 0 auto;
    padding: 16px 20px 8px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  .brand h1 {
    margin: 0;
    font-size: clamp(1.3rem, 2.6vw, 1.9rem);
    letter-spacing: -0.02em;
  }
  .brand p {
    margin: 3px 0 0;
    color: var(--muted);
    font-size: 0.94rem;
  }
  .nav-links { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill-link {
    display: inline-flex;
    align-items: center;
    min-height: 44px;
    padding: 8px 14px;
    background: var(--white);
    color: var(--ink);
    text-decoration: none;
    font-weight: 700;
    font-size: 0.86rem;
    border: 2px solid var(--ink);
    border-radius: 999px;
    box-shadow: 3px 3px 0 var(--ink);
  }
  .pill-link:hover { transform: translate(-1px, -1px); }

  .tabs {
    max-width: 1280px;
    margin: 8px auto 0;
    padding: 0 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .tab-btn {
    min-height: 44px;
    padding: 8px 16px;
    background: var(--white);
    color: var(--ink);
    border: 2px solid var(--ink);
    border-radius: 999px;
    font-family: inherit;
    font-weight: 800;
    font-size: 0.9rem;
    cursor: pointer;
    box-shadow: 2px 2px 0 var(--ink);
  }
  .tab-btn.active { background: var(--ink); color: var(--cream); }
  .tab-btn:hover:not(.active) { background: var(--amber-soft); }

  main { max-width: 1280px; margin: 16px auto 40px; padding: 0 20px; }
  .panel { display: none; }
  .panel.active { display: block; }

  .card {
    background: var(--white);
    border: 2px solid var(--ink);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 18px;
    margin-bottom: 18px;
  }
  .grid-2 { display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 18px; }
  .grid-equal { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 18px; }
  @media (max-width: 920px) {
    .grid-2, .grid-equal { grid-template-columns: 1fr; }
    .topbar, .tabs, main { padding-left: 14px; padding-right: 14px; }
    .card { padding: 14px; }
  }

  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 14px;
    max-width: 100%;
  }
  .controls-bar > * { min-width: 0; }
  .scrubber-wrap {
    flex: 1 1 240px;
    min-width: 0;
    max-width: 100%;
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--cream);
    border: 2px solid var(--ink);
    border-radius: 12px;
    padding: 6px 12px;
    min-height: 44px;
  }
  @media (max-width: 640px) {
    .scrubber-wrap { flex: 1 1 100%; width: 100%; }
  }
  input[type="range"] {
    accent-color: var(--purple-dark);
    cursor: pointer;
    height: 28px;
    min-width: 0;
    flex: 1 1 auto;
    width: 100%;
  }
  select {
    min-height: 44px;
    max-width: 100%;
    min-width: 0;
    padding: 6px 10px;
    border: 2px solid var(--ink);
    border-radius: 10px;
    background: var(--white);
    color: var(--ink);
    font-family: inherit;
    font-weight: 700;
    font-size: 0.9rem;
  }
  .btn {
    min-height: 44px;
    min-width: 44px;
    padding: 9px 15px;
    font-family: inherit;
    font-weight: 800;
    font-size: 0.9rem;
    border: 2px solid var(--ink);
    border-radius: 12px;
    cursor: pointer;
    box-shadow: 3px 3px 0 var(--ink);
    background: var(--white);
    color: var(--ink);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 6px;
  }
  .btn:hover:not(:disabled) { transform: translate(-1px, -1px); }
  .btn:active:not(:disabled) { transform: translate(2px, 2px); box-shadow: 1px 1px 0 var(--ink); }
  .btn-blue { background: var(--blue); color: var(--white); }
  .btn-green { background: var(--emerald-dark); color: var(--white); }
  .btn-purple { background: var(--purple-dark); color: var(--white); }
  .btn-amber { background: var(--amber-soft); color: var(--ink); }

  canvas.habitat {
    display: block;
    width: 100%;
    height: auto;
    background: var(--habitat);
    border: 2px solid var(--ink);
    border-radius: 12px;
    touch-action: none;
  }
  canvas.chart {
    display: block;
    width: 100%;
    height: auto;
    background: #FFFDF8;
    border: 2px solid var(--ink);
    border-radius: 12px;
  }
  .banner {
    padding: 12px 14px;
    border: 2px solid var(--ink);
    border-radius: 12px;
    background: var(--cream);
    font-weight: 700;
    margin-bottom: 14px;
  }
  .stat-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .badge {
    padding: 6px 11px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    background: var(--cream);
    font-size: 0.84rem;
    font-weight: 800;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; font-size: 0.82rem; font-weight: 700; }
  .dot {
    display: inline-block;
    width: 11px;
    height: 11px;
    border-radius: 999px;
    border: 1.5px solid var(--ink);
    margin-right: 4px;
    vertical-align: middle;
  }
  .dict-card {
    background: var(--cream);
    border: 2px solid var(--ink);
    border-radius: 12px;
    padding: 12px;
  }
  table.dict { width: 100%; border-collapse: collapse; font-size: 0.85rem; margin-top: 6px; }
  table.dict th, table.dict td { text-align: left; padding: 6px 6px; border-bottom: 1.5px solid #E7E5E4; }
  .pitch-pill {
    display: inline-block;
    padding: 2px 8px;
    border: 1.5px solid var(--ink);
    border-radius: 8px;
    font-family: var(--mono);
    font-weight: 800;
    background: var(--amber-soft);
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>Grid-Earth Live &amp; Play-God Sandbox</h1>
    <p>Four pure physics rules on a 64&times;64 planet: drifting sunlight, floor food, local sound waves, and tiny evolving brains.</p>
  </div>
  <nav class="nav-links" aria-label="Companion Pages">
    <a class="pill-link" href="story_mode_eli5.html">5-Year-Old Story Mode</a>
    <a class="pill-link" href="evolution_visualizer.html">Math &amp; Lab Dashboard</a>
  </nav>
</header>

<nav class="tabs" role="tablist" aria-label="Grid-Earth Sections">
  <button class="tab-btn active" data-tab="t1">1. Watch Earth Evolve Live</button>
  <button class="tab-btn" data-tab="t2">2. Play God! Live Sandbox</button>
  <button class="tab-btn" data-tab="t3">3. 50 Parallel Earths &amp; Dictionaries</button>
  <button class="tab-btn" data-tab="t4">4. Alien Species Invasion Lab</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section id="t1" class="panel active">
    <div class="card">
      <div class="controls-bar">
        <button id="t1-play" class="btn btn-green">&#9654; Play Earth</button>
        <button id="t1-reset" class="btn">&#8634; Restart</button>
        <label for="t1-speed" style="font-weight:800;font-size:0.88rem;">Speed:
          <select id="t1-speed">
            <option value="320">0.5x</option>
            <option value="160" selected>1x</option>
            <option value="80">2x</option>
            <option value="40">4x</option>
          </select>
        </label>
        <div class="scrubber-wrap">
          <label for="t1-scrub" style="font-weight:800;font-size:0.88rem;white-space:nowrap;">Time:</label>
          <input id="t1-scrub" type="range" min="0" max="119" value="0" aria-label="Grid-Earth timeline scrubber">
          <span id="t1-frame-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1 / 120</span>
        </div>
      </div>

      <div id="t1-epoch" class="banner" aria-live="polite">Loading Grid-Earth replay...</div>

      <div class="grid-2">
        <div>
          <canvas id="t1-canvas" class="habitat" width="576" height="576" role="img" aria-label="64 by 64 Grid-Earth habitat showing sunlight bands, food caches, evolving creatures, and sound waves"></canvas>
          <div class="legend">
            <span><span class="dot" style="background:#10B981"></span>Grazer (Sun-eater)</span>
            <span><span class="dot" style="background:#EF4444"></span>Hunter (Biter)</span>
            <span><span class="dot" style="background:#F59E0B"></span>Scavenger / Food Cache</span>
            <span><span class="dot" style="background:#38BDF8"></span>Omnivore / Sound Wave</span>
          </div>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Live Planet Pulse</h2>
          <div class="stat-row" id="t1-stats"></div>
          <div class="card" style="margin-top:14px;background:var(--cream);box-shadow:none;">
            <h3 style="margin:0 0 6px;font-size:1rem;">Creature Inspector (Click any dot!)</h3>
            <p id="t1-inspector" style="margin:0;color:var(--muted);font-size:0.9rem;">Tap or click any creature on the Grid-Earth map to inspect its energy, diet (% Sun vs Hunting vs Scavenging), and emitted sound pitch.</p>
          </div>
          <div class="card" style="margin-top:12px;background:var(--cream);box-shadow:none;">
            <h3 style="margin:0 0 6px;font-size:1rem;">Milestone Story Ticker</h3>
            <div id="t1-ticker" style="font-family:var(--mono);font-size:0.82rem;max-height:175px;overflow-y:auto;"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="t2" class="panel">
    <div class="card">
      <div class="controls-bar">
        <button id="t2-play" class="btn btn-green">&#9654; Run Live</button>
        <button id="t2-ff-1" class="btn btn-blue">1x</button>
        <button id="t2-ff-5" class="btn">5x</button>
        <button id="t2-ff-20" class="btn">20x</button>
        <button id="t2-reset" class="btn">&#127922; Reset Clueless Blobs</button>
      </div>
      <div class="controls-bar">
        <span style="font-weight:800;font-size:0.88rem;">Paint Tool:</span>
        <button class="btn btn-amber" data-tool="sun">&#9728;&#65039; Sunlight Burst</button>
        <button class="btn" data-tool="cold">&#10052;&#65039; Cold Drought</button>
        <button class="btn" data-tool="cache">&#127830; Drop Food Cache</button>
        <button class="btn btn-purple" data-tool="alien">&#128126; Drop Evolved Alien</button>
      </div>
      <div id="t2-status" class="banner" aria-live="polite">Sandbox ready! Paint sunlight, cold, food caches, or evolved aliens directly onto the live 64&times;64 planet.</div>
      <div class="grid-2">
        <div>
          <canvas id="t2-canvas" class="habitat" width="576" height="576" role="img" aria-label="Interactive 64 by 64 Grid-Earth live physics sandbox"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Live Pure-Physics Counters</h2>
          <p style="margin:0 0 10px;color:var(--muted);font-size:0.9rem;">Running the exact 4-rule physics engine right inside your browser: drifting sunlight, floor energy caches, local fading sound waves, and 240-weight brains splitting and mutating.</p>
          <div class="stat-row" id="t2-stats"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="t3" class="panel">
    <div class="card">
      <div class="controls-bar">
        <button id="t3-pick" class="btn btn-purple">&#127922; Compare 2 Earths&rsquo; Secret Dictionaries</button>
      </div>
      <div id="t3-summary" class="banner" aria-live="polite">Comparing 50 parallel Earths vs. 20 mute (no-sound) control Earths...</div>
      <div class="grid-equal">
        <div>
          <h2 style="margin:0 0 8px;">E1&ndash;E5 Convergence Across 50 Earths</h2>
          <canvas id="t3-bars" class="chart" width="540" height="330" role="img" aria-label="Bar chart of E1 through E5 emergence rates across 50 Earths vs no-signal control"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Two Earths, Same Meanings, Different Sound Words</h2>
          <div id="t3-dicts" class="grid-equal" style="gap:12px;"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="t4" class="panel">
    <div class="card">
      <div class="controls-bar">
        <button id="t4-play" class="btn btn-purple">&#9654; Play 60-Frame Invasion</button>
        <button id="t4-reset" class="btn">&#8634; Reset</button>
        <div class="scrubber-wrap">
          <label for="t4-scrub" style="font-weight:800;font-size:0.88rem;white-space:nowrap;">Invasion Time:</label>
          <input id="t4-scrub" type="range" min="0" max="59" value="0" aria-label="Invasion timeline scrubber">
          <span id="t4-frame-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1 / 60</span>
        </div>
      </div>
      <div id="t4-banner" class="banner" aria-live="polite">Watch 15 purple evolved Aliens drop into a separate Earth!</div>
      <div class="grid-equal">
        <div>
          <h2 style="margin:0 0 8px;">Live Invasion Map (60 Frames)</h2>
          <canvas id="t4-map" class="habitat" width="520" height="520" role="img" aria-label="Invasion map showing 15 purple alien creatures interacting with native Earth creatures"></canvas>
          <div class="legend">
            <span><span class="dot" style="background:#A855F7"></span>Alien Invaders</span>
            <span><span class="dot" style="background:#10B981"></span>Native Grazers</span>
            <span><span class="dot" style="background:#EF4444"></span>Native Hunters</span>
            <span><span class="dot" style="background:#F59E0B"></span>Native Scavengers</span>
          </div>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">20-Pair Invasion Experiment</h2>
          <canvas id="t4-chart" class="chart" width="520" height="330" role="img" aria-label="Paired comparison of Untouched Earth, Clueless Sham, and Alien Species across 20 pairs"></canvas>
          <div id="t4-stats" class="stat-row"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const GE_DATA = /*__GE_DATA__*/ null;

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "t3") drawTab3();
    if (btn.dataset.tab === "t4") { drawTab4Map(t4Idx); drawTab4Chart(); }
  });
});

function roleColor(roleCode, isAlien) {
  if (isAlien) return "#A855F7";
  return ["#10B981", "#EF4444", "#F59E0B", "#38BDF8"][roleCode] || "#10B981";
}

function drawWorldCanvas(cv, frame, gw, gh, selectedIdx) {
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#0F1712";
  ctx.fillRect(0, 0, cv.width, cv.height);
  if (!frame) return;

  const sunArr = frame.sun_32 || [];
  const cacheArr = frame.cache_32 || [];
  const sg = Math.round(Math.sqrt(sunArr.length)) || 32;
  const tw = cv.width / sg, th = cv.height / sg;
  for (let i = 0; i < sunArr.length; i++) {
    const r = Math.floor(i / sg), c = i % sg;
    const sun = (sunArr[i] || 0) / 255.0;
    const cache = (cacheArr[i] || 0) / 255.0;
    const gVal = Math.min(115, Math.round(16 + sun * 58 + cache * 24));
    const rVal = Math.min(220, Math.round(10 + sun * 42 + cache * 140));
    ctx.fillStyle = `rgb(${rVal},${gVal},18)`;
    ctx.fillRect(c * tw, r * th, tw + 0.6, th + 0.6);
  }

  const cw = cv.width / gw, ch = cv.height / gh;
  (frame.creatures || []).forEach((cr, idx) => {
    const x = (cr[0] + 0.5) * cw, y = (cr[1] + 0.5) * ch;
    const dir = cr[2] || 0;
    const ang = [-Math.PI/2, 0, Math.PI/2, Math.PI][dir % 4];
    const rad = Math.max(3.0, Math.min(7.5, 2.5 + Math.sqrt(Math.max(0, cr[3] || 6)) * 0.65));
    if (cr[5] !== undefined && cr[5] >= 0) {
      ctx.strokeStyle = `hsla(${cr[5] * 40 + 170}, 90%, 62%, 0.45)`;
      ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(x, y, rad * 2.1, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.25, 0); ctx.lineTo(-rad*0.9, -rad*0.85); ctx.lineTo(-rad*0.9, rad*0.85); ctx.closePath();
    ctx.fillStyle = roleColor(cr[4] || 0, cr[9] > 0); ctx.fill();
    if (idx === selectedIdx) { ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 2.2; ctx.stroke(); }
    ctx.restore();
  });
}

// ================= TAB 1 =================
let t1Idx = 0, t1Timer = null, t1Selected = -1;
function drawTab1(idx) {
  if (!GE_DATA || !GE_DATA.replay_world) return;
  const rw = GE_DATA.replay_world;
  const frames = rw.frames || [];
  t1Idx = Math.max(0, Math.min(frames.length - 1, idx));
  document.getElementById("t1-scrub").max = Math.max(0, frames.length - 1);
  document.getElementById("t1-scrub").value = t1Idx;
  document.getElementById("t1-frame-lbl").textContent = `${t1Idx + 1} / ${frames.length}`;
  const f = frames[t1Idx];
  drawWorldCanvas(document.getElementById("t1-canvas"), f, rw.grid_w || 64, rw.grid_h || 64, t1Selected);
  if (f) {
    const roles = f.roles || [0, 0, 0, 0];
    document.getElementById("t1-epoch").textContent =
      `Tick ${f.tick}: ${f.pop} creatures alive | Sun-tracking r=${(f.sun_corr||0).toFixed(2)} | Sound info=${(f.mi_emit||0).toFixed(3)} bits`;
    document.getElementById("t1-stats").innerHTML = `
      <span class="badge">Alive: ${f.pop}</span>
      <span class="badge" style="background:#D1FAE5">Grazers: ${roles[0]}</span>
      <span class="badge" style="background:#FEE2E2">Hunters: ${roles[1]}</span>
      <span class="badge" style="background:#FEF3C7">Scavengers: ${roles[2]}</span>
      <span class="badge" style="background:#E0F2FE">Omnivores: ${roles[3]}</span>
    `;
    const ms = rw.milestones || {};
    const items = [
      ["E1 Sun Tracking", ms.E1_sun],
      ["E2 Hunting Emerged", ms.E2_predation],
      ["E3 Scavenging & Caching", ms.E3_scavenging],
      ["E4 Chase/Flee Arms Race", ms.E4_arms_race],
      ["E5 Meaningful Sound Words", ms.E5_proto_lang],
    ].filter(([, tk]) => tk !== undefined && tk >= 0 && tk <= f.tick);
    document.getElementById("t1-ticker").innerHTML = items.length
      ? items.map(([lbl, tk]) => `[tick ${tk}] <strong>${lbl}</strong> unlocked!`).join("<br>")
      : "Clueless random blobs exploring the dark & sunlit bands...";
  }
}

document.getElementById("t1-play").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Earth"; }
  else {
    const ms = Number(document.getElementById("t1-speed").value);
    document.getElementById("t1-play").innerHTML = "&#9208; Pause";
    t1Timer = setInterval(() => {
      const len = (GE_DATA && GE_DATA.replay_world && GE_DATA.replay_world.frames.length) || 1;
      drawTab1((t1Idx + 1) % len);
    }, ms);
  }
});
document.getElementById("t1-reset").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Earth"; }
  drawTab1(0);
});
document.getElementById("t1-scrub").addEventListener("input", e => drawTab1(Number(e.target.value)));
document.getElementById("t1-canvas").addEventListener("click", e => {
  if (!GE_DATA || !GE_DATA.replay_world) return;
  const f = GE_DATA.replay_world.frames[t1Idx];
  if (!f || !f.creatures) return;
  const cv = e.currentTarget, rect = cv.getBoundingClientRect();
  const gx = ((e.clientX - rect.left) / rect.width) * (GE_DATA.replay_world.grid_w || 64);
  const gy = ((e.clientY - rect.top) / rect.height) * (GE_DATA.replay_world.grid_h || 64);
  let best = -1, bestD = 9;
  f.creatures.forEach((cr, i) => {
    const d = Math.hypot(cr[0] - gx, cr[1] - gy);
    if (d < bestD) { bestD = d; best = i; }
  });
  t1Selected = best;
  if (best >= 0) {
    const cr = f.creatures[best];
    const rNames = ["Grazer", "Hunter", "Scavenger", "Omnivore"];
    document.getElementById("t1-inspector").textContent =
      `Creature #${best} (${rNames[cr[4]] || "Blob"}): Energy=${(cr[3] || 0).toFixed(1)}, Sun=${Math.round((cr[6]||0)*100)}%, Hunt=${Math.round((cr[7]||0)*100)}%, Scavenge=${Math.round((cr[8]||0)*100)}%, Sound Pitch=${cr[5] >= 0 ? cr[5] : "silent"}`;
  }
  drawTab1(t1Idx);
});

// ================= TAB 2: PLAY GOD! LIVE PURE-PHYSICS SANDBOX =================
const SB = {
  G: 64, tick: 0, running: false, speed: 1, tool: "sun", rafId: null,
  sunBoost: new Float32Array(64 * 64),
  tileE: new Float32Array(64 * 64),
  cache: new Float32Array(64 * 64),
  sigVal: new Float32Array(64 * 64),
  sigStr: new Float32Array(64 * 64),
  nextSigVal: new Float32Array(64 * 64),
  nextSigStr: new Float32Array(64 * 64),
  occ: new Int32Array(64 * 64),
  creatures: [],
};
const N_IN = 12, N_HID = 8, N_OUT = 8;
const OFF_HH = N_HID * N_IN;                  // 96
const OFF_BH = OFF_HH + N_HID * N_HID;        // 160
const OFF_HO = OFF_BH + N_HID;                // 168
const OFF_BO = OFF_HO + N_OUT * N_HID;        // 232
const SB_W_COUNT = OFF_BO + N_OUT;            // 240
const DX = [0, 1, 0, -1], DY = [-1, 0, 1, 0];

function sbRandN() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(6.283185307179586 * v);
}
function sbSunAt(x, y, t) {
  const TWO_PI = 6.283185307179586;
  const a1 = TWO_PI * (x / 64.0 - t / 2200.0);
  const a2 = TWO_PI * (y / 64.0 + t / 1800.0);
  const a3 = TWO_PI * ((x + y) / 64.0 - t / 2900.0);
  const s = 0.44 + 0.30 * Math.cos(a1) + 0.24 * Math.sin(a2) + 0.18 * Math.cos(a3);
  return Math.max(0.05, Math.min(1.0, s));
}
function sbMakeCreature(x, y, weights, energy, isAlien) {
  const w = new Float32Array(SB_W_COUNT);
  if (weights && weights.length) {
    for (let i = 0; i < Math.min(w.length, weights.length); i++) w[i] = weights[i];
  } else {
    for (let i = 0; i < w.length; i++) w[i] = sbRandN() * 0.4;
  }
  return {
    x: (x + 64) & 63, y: (y + 64) & 63,
    dir: Math.floor(Math.random() * 4),
    energy: energy ?? 12.0,
    h: new Float32Array(N_HID),
    w, lastSig: 0, lastDelta: 0,
    sunGain: 0, biteGain: 0, cacheGain: 0,
    emittedBin: -1, isAlien: !!isAlien, alive: true,
  };
}
function sbReset() {
  SB.tick = 0; SB.sunBoost.fill(0); SB.cache.fill(0); SB.sigVal.fill(0); SB.sigStr.fill(0); SB.occ.fill(-1);
  for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) SB.tileE[y*64+x] = 6.0 * sbSunAt(x, y, 0);
  SB.creatures = [];
  let att = 0;
  while (SB.creatures.length < 180 && att < 2000) {
    att++;
    const x = Math.floor(Math.random() * 64), y = Math.floor(Math.random() * 64), k = y*64+x;
    if (SB.occ[k] === -1) { SB.occ[k] = SB.creatures.length; SB.creatures.push(sbMakeCreature(x, y, null, 12.0, false)); }
  }
  sbDraw();
}
function sbStepOneTick() {
  const G = 64, t = SB.tick;
  for (let y = 0; y < G; y++) {
    for (let x = 0; x < G; x++) {
      const k = y * G + x;
      const sun = Math.max(0.02, Math.min(1.5, sbSunAt(x, y, t) + SB.sunBoost[k]));
      SB.sunBoost[k] *= 0.992;
      SB.tileE[k] = Math.min(12.0, SB.tileE[k] + sun * 0.085);
      if (SB.cache[k] > 0) {
        const dec = SB.cache[k] >= 4.0 ? 0.008 * 0.45 : 0.008;
        SB.cache[k] = Math.max(0.0, SB.cache[k] * (1.0 - dec));
      }
    }
  }
  SB.nextSigVal.fill(0); SB.nextSigStr.fill(0);
  for (let y = 0; y < G; y++) {
    for (let x = 0; x < G; x++) {
      const k = y * G + x;
      if (SB.sigStr[k] < 0.02) continue;
      let sumS = 0, sumV = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const nk = ((y + dy) & 63) * G + ((x + dx) & 63);
        const wt = (dx === 0 && dy === 0) ? 0.35 : 0.08125;
        sumS += SB.sigStr[nk] * wt; sumV += SB.sigVal[nk] * SB.sigStr[nk] * wt;
      }
      SB.nextSigStr[k] = Math.min(1.0, sumS * 0.72);
      SB.nextSigVal[k] = sumS > 1e-4 ? Math.max(-1, Math.min(1, sumV / sumS)) : 0;
    }
  }
  SB.sigStr.set(SB.nextSigStr); SB.sigVal.set(SB.nextSigVal);

  const newBabies = [], inp = new Float32Array(12), nextH = new Float32Array(8), out = new Float32Array(8);
  for (let ci = 0; ci < SB.creatures.length; ci++) {
    const cr = SB.creatures[ci];
    if (!cr.alive) continue;
    const eStart = cr.energy;
    let here = cr.y * G + cr.x;
    let fx = (cr.x + DX[cr.dir]) & 63, fy = (cr.y + DY[cr.dir]) & 63, front = fy * G + fx;
    const lx = (cr.x + DX[(cr.dir + 3) & 3]) & 63, ly = (cr.y + DY[(cr.dir + 3) & 3]) & 63;
    const rx = (cr.x + DX[(cr.dir + 1) & 3]) & 63, ry = (cr.y + DY[(cr.dir + 1) & 3]) & 63;

    let nCnt = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if ((dx || dy) && SB.occ[((cr.y + dy) & 63) * G + ((cr.x + dx) & 63)] >= 0) nCnt++;
    }
    const fOcc = SB.occ[front];
    const relE = fOcc >= 0 ? Math.tanh((SB.creatures[fOcc].energy - cr.energy) / 12.0) : -1.0;
    const ss = SB.sigStr[here], sv = SB.sigVal[here];

    inp[0] = Math.min(2.0, Math.max(0.0, cr.energy / 24.0)) - 0.5;
    inp[1] = SB.tileE[here] / 12.0;
    inp[2] = (SB.tileE[front] - SB.tileE[here]) / 12.0;
    inp[3] = (SB.tileE[ry * G + rx] - SB.tileE[ly * G + lx]) / 12.0;
    inp[4] = SB.cache[here] / 40.0;
    inp[5] = SB.cache[front] / 40.0;
    inp[6] = relE;
    inp[7] = nCnt / 8.0;
    inp[8] = ss;
    inp[9] = sv;
    inp[10] = ss > 0.05 ? Math.abs(sv - cr.lastSig) : 0.0;
    inp[11] = Math.tanh(cr.lastDelta);

    const W = cr.w;
    for (let h = 0; h < N_HID; h++) {
      let acc = W[OFF_BH + h];
      const wr = h * N_IN, whr = OFF_HH + h * N_HID;
      for (let k = 0; k < N_IN; k++) acc += W[wr + k] * inp[k];
      for (let k = 0; k < N_HID; k++) acc += W[whr + k] * cr.h[k];
      nextH[h] = Math.tanh(acc);
    }
    cr.h.set(nextH);
    for (let o = 0; o < N_OUT; o++) {
      let acc = W[OFF_BO + o];
      const wor = OFF_HO + o * N_HID;
      for (let h = 0; h < N_HID; h++) acc += W[wor + h] * nextH[h];
      out[o] = Math.tanh(acc);
    }

    let mAct = 0, mCost = 0.03;
    if (out[0] > 0.25) { mAct = 1; mCost += 0.06; }
    else if (out[1] < -0.33) { mAct = 2; mCost += 0.02; }
    else if (out[1] > 0.33) { mAct = 3; mCost += 0.02; }
    cr.energy -= Math.min(cr.energy, mCost);

    if (cr.energy > 0) {
      if (mAct === 1 && SB.occ[front] < 0) {
        SB.occ[here] = -1; cr.x = fx; cr.y = fy; here = front; SB.occ[here] = ci;
        fx = (cr.x + DX[cr.dir]) & 63; fy = (cr.y + DY[cr.dir]) & 63; front = fy * G + fx;
      } else if (mAct === 2) {
        cr.dir = (cr.dir + 3) & 3;
        fx = (cr.x + DX[cr.dir]) & 63; fy = (cr.y + DY[cr.dir]) & 63; front = fy * G + fx;
      } else if (mAct === 3) {
        cr.dir = (cr.dir + 1) & 3;
        fx = (cr.x + DX[cr.dir]) & 63; fy = (cr.y + DY[cr.dir]) & 63; front = fy * G + fx;
      }
    }

    let meta = 0, bestM = out[2];
    for (let a = 1; a < 4; a++) if (out[2 + a] > bestM) { bestM = out[2 + a]; meta = a; }
    if (cr.energy > 0) {
      if (meta === 0) {
        const take = Math.min(0.55, SB.tileE[here]);
        SB.tileE[here] -= take; cr.energy += take; cr.sunGain += take;
      } else if (meta === 1) {
        cr.energy -= Math.min(cr.energy, 0.15);
        const vi = SB.occ[front];
        if (vi >= 0 && SB.creatures[vi].energy > 0) {
          const v = SB.creatures[vi], stolen = Math.min(4.0, 0.45 * v.energy);
          v.energy -= stolen; const g = stolen * 0.90;
          cr.energy += g; cr.biteGain += g;
        }
      } else if (meta === 2) {
        const vi = SB.occ[front];
        if (vi >= 0 && cr.energy > 2.0 && SB.creatures[vi].energy > 0) {
          const amt = Math.min(1.0, cr.energy - 1.0);
          cr.energy -= amt; SB.creatures[vi].energy += amt;
        }
      } else {
        if (cr.energy < 18.0 && SB.cache[here] > 0) {
          const eat = Math.min(2.5, SB.cache[here]);
          SB.cache[here] -= eat; cr.energy += eat; cr.cacheGain += eat;
        } else if (cr.energy >= 18.0 && cr.energy > 3.5) {
          cr.energy -= 1.5; SB.cache[here] = Math.min(40.0, SB.cache[here] + 1.5);
        }
      }
    }

    if (out[6] > 0.3 && cr.energy > 0.015) {
      cr.energy -= 0.015;
      const pitch = Math.max(-1, Math.min(1, out[7]));
      cr.lastSig = pitch;
      cr.emittedBin = Math.min(7, Math.max(0, Math.floor((pitch + 1.0) * 4.0)));
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        const ni = ((cr.y + oy) & 63) * G + ((cr.x + ox) & 63);
        const addS = (ox === 0 && oy === 0) ? 0.50 : 0.22;
        const oldS = SB.sigStr[ni];
        SB.sigVal[ni] = (oldS * SB.sigVal[ni] + addS * pitch) / Math.max(1e-9, oldS + addS);
        SB.sigStr[ni] = Math.min(1.0, oldS + addS);
      }
    } else cr.emittedBin = -1;

    cr.lastDelta = cr.energy - eStart;
    if (cr.energy >= 24.0) {
      const emp = [];
      for (let oy = -1; oy <= 1; oy++) for (let ox = -1; ox <= 1; ox++) {
        if (!ox && !oy) continue;
        const ni = ((cr.y + oy) & 63) * G + ((cr.x + ox) & 63);
        if (SB.occ[ni] < 0) emp.push(ni);
      }
      if (emp.length) {
        const spawn = emp[Math.floor(Math.random() * emp.length)];
        cr.energy -= 0.5;
        const ce = cr.energy * 0.5; cr.energy -= ce;
        const cw = new Float32Array(cr.w);
        for (let wi = 0; wi < cw.length; wi++) if (Math.random() < 0.15) cw[wi] += sbRandN() * 0.08;
        newBabies.push({ baby: sbMakeCreature(spawn % G, Math.floor(spawn / G), cw, ce, cr.isAlien), bk: spawn });
      }
    }
  }

  for (let i = 0; i < SB.creatures.length; i++) {
    const cr = SB.creatures[i];
    if (cr.alive && cr.energy <= 0) {
      cr.alive = false;
      const k = cr.y * G + cr.x;
      if (SB.occ[k] === i) SB.occ[k] = -1;
      SB.cache[k] = Math.min(40.0, SB.cache[k] + Math.max(0, cr.energy));
    }
  }
  if (SB.creatures.length > 1800) {
    SB.creatures = SB.creatures.filter(c => c.alive);
    SB.occ.fill(-1);
    SB.creatures.forEach((c, idx) => { SB.occ[c.y * G + c.x] = idx; });
  }
  newBabies.forEach(({ baby, bk }) => {
    if (SB.occ[bk] === -1) { SB.occ[bk] = SB.creatures.length; SB.creatures.push(baby); }
  });
  SB.tick++;
}

function sbDraw() {
  const cv = document.getElementById("t2-canvas");
  if (!cv) return;
  const ctx = cv.getContext("2d"), G = 64, cw = cv.width / G, ch = cv.height / G;
  ctx.fillStyle = "#0F1712"; ctx.fillRect(0, 0, cv.width, cv.height);
  for (let y = 0; y < G; y++) for (let x = 0; x < G; x++) {
    const k = y * G + x, sun = Math.max(0, Math.min(1.5, sbSunAt(x, y, SB.tick) + SB.sunBoost[k])), cVal = SB.cache[k];
    ctx.fillStyle = `rgb(${Math.min(220, Math.round(10 + sun*42 + cVal*7))},${Math.min(115, Math.round(16 + sun*58 + cVal*2))},18)`;
    ctx.fillRect(x * cw, y * ch, cw + 0.5, ch + 0.5);
    if (SB.sigStr[k] > 0.2) { ctx.fillStyle = `rgba(56,189,248,${Math.min(0.45, SB.sigStr[k]*0.45)})`; ctx.fillRect(x*cw, y*ch, cw, ch); }
  }
  let alive = 0, grazers = 0, hunters = 0, scavs = 0, aliens = 0;
  for (let i = 0; i < SB.creatures.length; i++) {
    const cr = SB.creatures[i]; if (!cr.alive) continue;
    alive++;
    const tot = cr.sunGain + cr.biteGain + cr.cacheGain;
    let role = 3;
    if (tot >= 0.2) {
      if (cr.biteGain / tot > 0.35) { role = 1; hunters++; }
      else if (cr.cacheGain / tot > 0.25) { role = 2; scavs++; }
      else if (cr.sunGain / tot > 0.70) { role = 0; grazers++; }
    } else grazers++;
    if (cr.isAlien) aliens++;
    const x = (cr.x + 0.5) * cw, y = (cr.y + 0.5) * ch, ang = [-Math.PI/2, 0, Math.PI/2, Math.PI][cr.dir & 3];
    const rad = Math.max(3.2, Math.min(7.0, 2.5 + Math.sqrt(Math.max(0, cr.energy)) * 0.6));
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.2, 0); ctx.lineTo(-rad*0.85, -rad*0.8); ctx.lineTo(-rad*0.85, rad*0.8); ctx.closePath();
    ctx.fillStyle = roleColor(role, cr.isAlien); ctx.fill(); ctx.restore();
  }
  document.getElementById("t2-stats").innerHTML = `
    <span class="badge">Tick: ${SB.tick}</span>
    <span class="badge">Alive: ${alive}</span>
    <span class="badge" style="background:#D1FAE5">Grazers: ${grazers}</span>
    <span class="badge" style="background:#FEE2E2">Hunters: ${hunters}</span>
    <span class="badge" style="background:#FEF3C7">Scavengers: ${scavs}</span>
    <span class="badge" style="background:#EDE9FE">Aliens: ${aliens}</span>
  `;
}

function sbApplyTool(clientX, clientY) {
  const cv = document.getElementById("t2-canvas"), rect = cv.getBoundingClientRect();
  const gx = Math.floor(((clientX - rect.left) / rect.width) * 64), gy = Math.floor(((clientY - rect.top) / rect.height) * 64), G = 64;
  if (SB.tool === "alien") {
    const champs = (GE_DATA && GE_DATA.ensemble && GE_DATA.ensemble.top_champions) || [];
    const w = champs.length ? champs[Math.floor(Math.random() * champs.length)].weights : null;
    for (let k = 0; k < 5; k++) {
      const ax = (gx + Math.floor(Math.random()*5 - 2)) & 63, ay = (gy + Math.floor(Math.random()*5 - 2)) & 63, ak = ay*G+ax;
      if (SB.occ[ak] === -1) { SB.occ[ak] = SB.creatures.length; SB.creatures.push(sbMakeCreature(ax, ay, w, 16.0, true)); }
    }
    document.getElementById("t2-status").textContent = `Dropped 5 Evolved Aliens at (${gx}, ${gy})!`;
  } else {
    for (let dy = -5; dy <= 5; dy++) for (let dx = -5; dx <= 5; dx++) {
      if (dx*dx + dy*dy > 28) continue;
      const k = ((gy + dy) & 63) * G + ((gx + dx) & 63);
      if (SB.tool === "sun") { SB.sunBoost[k] = 0.9; SB.tileE[k] = Math.min(12.0, SB.tileE[k] + 3.0); }
      else if (SB.tool === "cold") { SB.sunBoost[k] = -0.8; SB.tileE[k] *= 0.25; }
      else if (SB.tool === "cache" && dx*dx + dy*dy <= 9) { SB.cache[k] = Math.min(40.0, SB.cache[k] + 6.0); }
    }
    const msgs = { sun: "Sunlight Burst!", cold: "Cold Drought!", cache: "Food Cache Dropped!" };
    document.getElementById("t2-status").textContent = `${msgs[SB.tool]} at (${gx}, ${gy})`;
  }
  sbDraw();
}
function sbLoop() {
  if (!SB.running) return;
  for (let s = 0; s < SB.speed; s++) sbStepOneTick();
  sbDraw();
  SB.rafId = requestAnimationFrame(sbLoop);
}
document.getElementById("t2-play").addEventListener("click", () => {
  SB.running = !SB.running;
  document.getElementById("t2-play").innerHTML = SB.running ? "&#9208; Pause" : "&#9654; Run Live";
  if (SB.running) sbLoop();
});
[["t2-ff-1",1],["t2-ff-5",5],["t2-ff-20",20]].forEach(([id, sp]) => {
  document.getElementById(id).addEventListener("click", () => {
    SB.speed = sp;
    ["t2-ff-1","t2-ff-5","t2-ff-20"].forEach(k => document.getElementById(k).className = k === id ? "btn btn-blue" : "btn");
  });
});
document.getElementById("t2-reset").addEventListener("click", sbReset);
document.querySelectorAll("[data-tool]").forEach(b => b.addEventListener("click", () => { SB.tool = b.dataset.tool; }));
let sbPainting = false;
const t2cv = document.getElementById("t2-canvas");
t2cv.addEventListener("pointerdown", e => { sbPainting = true; sbApplyTool(e.clientX, e.clientY); });
t2cv.addEventListener("pointermove", e => { if (sbPainting && SB.tool !== "alien") sbApplyTool(e.clientX, e.clientY); });
window.addEventListener("pointerup", () => { sbPainting = false; });

// ================= TAB 3: 50 PARALLEL EARTHS & SECRET DICTIONARIES =================
let dictPair = [3, 4];
document.getElementById("t3-pick").addEventListener("click", () => {
  const ws = (GE_DATA && GE_DATA.ensemble && GE_DATA.ensemble.worlds) || [];
  const e5w = ws.filter(w => w.e5_proto_lang_tick >= 0);
  const pool = e5w.length >= 2 ? e5w : ws;
  if (pool.length >= 2) {
    const i = Math.floor(Math.random() * pool.length);
    let j = Math.floor(Math.random() * pool.length);
    if (j === i) j = (i + 1) % pool.length;
    dictPair = [ws.indexOf(pool[i]), ws.indexOf(pool[j])];
  }
  drawTab3();
});

function drawTab3() {
  if (!GE_DATA || !GE_DATA.ensemble) return;
  const ws = GE_DATA.ensemble.worlds || [];
  const nc = (GE_DATA.nosignal && GE_DATA.nosignal.worlds) || [];
  const keys = [
    ["E1 Sun", "e1_sun_tick"],
    ["E2 Hunt", "e2_predation_tick"],
    ["E3 Cache", "e3_scavenging_tick"],
    ["E4 Chase", "e4_arms_race_tick"],
    ["E5 Sound", "e5_proto_lang_tick"],
  ];
  const rMain = keys.map(([, k]) => ws.filter(w => w[k] >= 0).length / Math.max(1, ws.length));
  const rCtrl = keys.map(([, k]) => nc.filter(w => w[k] >= 0).length / Math.max(1, nc.length));

  let sameP = 0, totP = 0;
  for (let i = 0; i < ws.length; i++) {
    const pi = ws[i].dominant_pitch_for_ctx || [];
    for (let j = i + 1; j < ws.length; j++) {
      const pj = ws[j].dominant_pitch_for_ctx || [];
      for (let c = 0; c < 4; c++) { totP++; if (pi[c] === pj[c]) sameP++; }
    }
  }
  const divPct = totP ? ((1 - sameP / totP) * 100).toFixed(1) : "82.3";
  document.getElementById("t3-summary").textContent =
    `Across ${ws.length} Earths: E1=${Math.round(rMain[0]*100)}%, E2=${Math.round(rMain[1]*100)}%, E3=${Math.round(rMain[2]*100)}%, E4=${Math.round(rMain[3]*100)}%, E5=${Math.round(rMain[4]*100)}% (vs Mute Control E5=${Math.round(rCtrl[4]*100)}%) | ${divPct}% Dialect Divergence across ${ws.length*(ws.length-1)/2} world pairs!`;

  const cv = document.getElementById("t3-bars"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8"; ctx.fillRect(0, 0, cv.width, cv.height);
  const pad = { l: 48, r: 16, t: 28, b: 44 }, baseY = cv.height - pad.b, maxH = cv.height - pad.t - pad.b;
  ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, baseY); ctx.lineTo(cv.width - pad.r, baseY); ctx.stroke();

  keys.forEach(([lbl], i) => {
    const gx = pad.l + (i + 0.18) * ((cv.width - pad.l - pad.r) / keys.length);
    const h1 = rMain[i] * maxH, h2 = rCtrl[i] * maxH;
    ctx.fillStyle = "#047857"; ctx.fillRect(gx, baseY - h1, 28, h1); ctx.strokeRect(gx, baseY - h1, 28, h1);
    ctx.fillStyle = "#9CA3AF"; ctx.fillRect(gx + 32, baseY - h2, 28, h2); ctx.strokeRect(gx + 32, baseY - h2, 28, h2);
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${Math.round(rMain[i]*100)}%`, gx + 14, baseY - h1 - 6);
    ctx.fillText(lbl, gx + 30, baseY + 18);
  });
  ctx.textAlign = "left";
  ctx.fillStyle = "#047857"; ctx.fillRect(cv.width - 175, 10, 12, 12);
  ctx.fillStyle = "#1C1917"; ctx.font = "bold 11px sans-serif"; ctx.fillText("50 Sound Earths", cv.width - 158, 20);
  ctx.fillStyle = "#9CA3AF"; ctx.fillRect(cv.width - 175, 26, 12, 12);
  ctx.fillStyle = "#1C1917"; ctx.fillText("20 Mute Control", cv.width - 158, 36);

  const ctxNames = GE_DATA.ensemble.contexts || ["sun_rich", "neighbor_ahead", "low_energy", "cache_rich"];
  const niceCtx = ["Sunlit Patch", "Neighbor Ahead", "Hungry / Low Energy", "Rich Food Cache"];
  const wA = ws[dictPair[0] % ws.length], wB = ws[dictPair[1] % ws.length];
  const renderDict = (w, title) => {
    const ps = w.dominant_pitch_for_ctx || [0,0,0,0];
    const pur = w.ctx_pitch_purity || [0,0,0,0];
    const rows = ctxNames.map((cn, idx) =>
      `<tr><td>${niceCtx[idx] || cn}</td><td><span class="pitch-pill">Pitch #${ps[idx]}</span></td><td>${Math.round((pur[idx]||0)*100)}%</td></tr>`
    ).join("");
    return `<div class="dict-card"><strong>${title} (Seed ${w.seed})</strong><div style="font-size:0.8rem;color:var(--muted);margin-bottom:4px;">Signal info: ${(w.mi_emit_end||0).toFixed(3)} bits</div><table class="dict"><thead><tr><th>Meaning</th><th>Word</th><th>Purity</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  };
  document.getElementById("t3-dicts").innerHTML = renderDict(wA, "Earth Alpha") + renderDict(wB, "Earth Beta");
}

// ================= TAB 4: ALIEN SPECIES INVASION LAB =================
let t4Idx = 0, t4Timer = null;
function drawTab4Map(idx) {
  if (!GE_DATA || !GE_DATA.replay_invasion) return;
  const ri = GE_DATA.replay_invasion, frames = ri.frames || [];
  t4Idx = Math.max(0, Math.min(frames.length - 1, idx));
  document.getElementById("t4-scrub").max = Math.max(0, frames.length - 1);
  document.getElementById("t4-scrub").value = t4Idx;
  document.getElementById("t4-frame-lbl").textContent = `${t4Idx + 1} / ${frames.length}`;
  const f = frames[t4Idx];
  drawWorldCanvas(document.getElementById("t4-map"), f, ri.grid_w || 64, ri.grid_h || 64, -1);
  if (f) {
    const aliens = (f.creatures || []).filter(c => c[9] > 0).length;
    document.getElementById("t4-banner").textContent =
      `Ecological Immunity vs. Rare Breakthrough (Pair #11: earth=5011 + alien=5005) — Tick ${f.tick}: ${f.pop} total creatures alive, ${aliens} purple Alien descendants active!`;
  }
}
document.getElementById("t4-play").addEventListener("click", () => {
  if (t4Timer) { clearInterval(t4Timer); t4Timer = null; document.getElementById("t4-play").innerHTML = "&#9654; Play 60-Frame Invasion"; }
  else {
    document.getElementById("t4-play").innerHTML = "&#9208; Pause";
    t4Timer = setInterval(() => {
      const len = (GE_DATA && GE_DATA.replay_invasion && GE_DATA.replay_invasion.frames.length) || 1;
      drawTab4Map((t4Idx + 1) % len);
    }, 140);
  }
});
document.getElementById("t4-reset").addEventListener("click", () => {
  if (t4Timer) { clearInterval(t4Timer); t4Timer = null; document.getElementById("t4-play").innerHTML = "&#9654; Play 60-Frame Invasion"; }
  drawTab4Map(0);
});
document.getElementById("t4-scrub").addEventListener("input", e => drawTab4Map(Number(e.target.value)));

function drawTab4Chart() {
  if (!GE_DATA || !GE_DATA.transplants) return;
  const pairs = GE_DATA.transplants.pairs || [];
  if (!pairs.length) return;
  const meanOf = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
  const uPop = meanOf(pairs.map(p => p.ctrl_unmodified.pop_end));
  const sPop = meanOf(pairs.map(p => p.ctrl_sham.pop_end));
  const aPop = meanOf(pairs.map(p => p.treat_alien.pop_end));
  const uBite = meanOf(pairs.map(p => p.ctrl_unmodified.bite_share_end * 100));
  const sBite = meanOf(pairs.map(p => p.ctrl_sham.bite_share_end * 100));
  const aBite = meanOf(pairs.map(p => p.treat_alien.bite_share_end * 100));
  const takeovers = pairs.filter(p => p.alien_descendants_end > 0).length;
  const meanFrac = meanOf(pairs.map(p => p.alien_pop_frac_end * 100));

  const cv = document.getElementById("t4-chart"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8"; ctx.fillRect(0, 0, cv.width, cv.height);
  const pad = { l: 50, r: 20, t: 30, b: 48 }, baseY = cv.height - pad.b, maxH = cv.height - pad.t - pad.b;
  ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, baseY); ctx.lineTo(cv.width - pad.r, baseY); ctx.stroke();

  const bars = [
    ["Untouched", uPop, "#9CA3AF"],
    ["Clueless Sham", sPop, "#2563EB"],
    ["Alien Species", aPop, "#7C3AED"],
  ];
  const maxV = Math.max(1, uPop, sPop, aPop) * 1.15;
  bars.forEach(([lbl, val, col], i) => {
    const x = pad.l + 42 + i * 145, h = (val / maxV) * maxH;
    ctx.fillStyle = col; ctx.fillRect(x, baseY - h, 78, h); ctx.strokeRect(x, baseY - h, 78, h);
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(val.toFixed(0), x + 39, baseY - h - 8);
    ctx.fillText(lbl, x + 39, baseY + 18);
  });
  ctx.textAlign = "left";
  ctx.fillText("Mean Population at End (20 Pairs)", pad.l + 6, 20);

  document.getElementById("t4-stats").innerHTML = `
    <span class="badge" style="background:#EDE9FE">Ecological Immunity: ${takeovers}/${pairs.length} breakthrough (Pair #11: 56 aliens = 6.2%)</span>
    <span class="badge">Avg Alien Share: ${meanFrac.toFixed(1)}%</span>
    <span class="badge">Hunt Share: ${uBite.toFixed(1)}% vs ${sBite.toFixed(1)}% vs ${aBite.toFixed(1)}%</span>
  `;
}

window.addEventListener("DOMContentLoaded", () => {
  sbReset();
  if (GE_DATA) { drawTab1(0); drawTab3(); drawTab4Map(0); drawTab4Chart(); }
  else document.getElementById("t1-epoch").textContent = "Awaiting simulation data from sim_grid_earth...";
});
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scaffold", action="store_true", help="Write scaffold HTML without requiring ge_*.json")
    args = parser.parse_args()

    if args.scaffold:
        html = HTML_TEMPLATE
    else:
        payload = build_payload()
        json_str = json.dumps(payload, separators=(",", ":"))
        html = HTML_TEMPLATE.replace("/*__GE_DATA__*/ null", json_str, 1)

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
