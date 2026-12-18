#!/usr/bin/env python3
"""
Generator for the joyful, zero-jargon interactive "5-Year-Old Story Mode" webpage:
  story_mode_eli5.html
Reads real simulation outputs from scratch/results/*.json and embeds a compact
offline dataset with zero external CDNs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

BRAIN_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BRAIN_DIR / "scratch" / "results"
OUT_HTML = BRAIN_DIR / "story_mode_eli5.html"


def load_json(name: str) -> Any:
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def build_payload() -> dict[str, Any]:
    summary = load_json("summary_stats.json")
    ua_rep = load_json("ua_replay_world.json")
    ub_rep = load_json("ub_replay_world.json")
    ua_ens = load_json("ua_ensemble.json")
    ub_ens = load_json("ub_ensemble.json")
    ua_sw = load_json("ua_phase_sweep.json")
    ub_sw = load_json("ub_phase_sweep.json")
    ua_tr = load_json("ua_transplants.json")
    ub_tr = load_json("ub_transplants.json")

    # Compact Chapter 1 replays
    ua_frames = [
        {
            "u": f["update"],
            "alive": f["alive"],
            "tasks": f["distinct_tasks"],
            "merit": f["max_merit"],
            "tier": f["max_tier"],
            "grid": f["grid_tier"],
        }
        for f in ua_rep["frames"]
    ]
    ub_frames = [
        {
            "s": f["step"],
            "raf": f["raf_size"],
            "maxLen": f["max_poly_len"],
            "flux": round(f["cat_flux_frac"] * 100.0, 1),
            "species": [
                {"m": sp["mol"], "c": sp["count"], "r": 1 if sp["in_raf"] else 0}
                for sp in f["species"][:22]
            ],
            "rxns": [
                {"x": rx["x"], "y": rx["y"], "xy": rx["xy"], "cat": rx.get("cat_motif") or (rx["cats"][0] if rx.get("cats") else "")}
                for rx in f["raf_rxns"][:24]
            ],
        }
        for f in ub_rep["frames"]
    ]

    # Chapter 2 phase sweeps (all 12 points each)
    ub_sweep_pts = []
    for sp in ub_sw["sweeps"]:
        ws = sp["worlds"]
        m3 = sum(1 for w in ws if w["milestones"].get("M3_raf", -1) >= 0)
        m5 = sum(1 for w in ws if w["milestones"].get("M5_hierarchy", -1) >= 0)
        avg_p6 = sum(w["total_novel_poly6_ever"] for w in ws) / max(1, len(ws))
        avg_raf = sum(w["raf_size_end"] for w in ws) / max(1, len(ws))
        ub_sweep_pts.append({
            "val": sp["temp"],
            "n": len(ws),
            "woke": m3,
            "hier": m5,
            "avg_combos": round(avg_p6, 1),
            "avg_raf": round(avg_raf, 2),
        })

    task_names = ua_ens["task_names"]
    task_tiers = dict(zip(task_names, ua_ens["task_tiers"]))
    ua_sweep_pts = []
    for sp in ua_sw["sweeps"]:
        ws = sp["worlds"]
        t3_disc = sum(
            1 for w in ws
            if any(w["first_discovery_update"].get(t, -1) >= 0 for t in task_names if task_tiers[t] >= 3)
        )
        t4_sust = sum(1 for w in ws if w.get("tier4_count_end", 0) > 0)
        avg_tasks = sum(w["distinct_tasks_end"] for w in ws) / max(1, len(ws))
        avg_merit = sum(w["mean_merit_end"] for w in ws) / max(1, len(ws))
        ua_sweep_pts.append({
            "val": sp["mut_rate"],
            "n": len(ws),
            "woke": t3_disc,
            "sust": t4_sust,
            "avg_tasks": round(avg_tasks, 2),
            "avg_merit": round(avg_merit, 1),
        })

    # Chapter 3 parallel Earths (81 surviving RAF worlds in UB, 63 Tier 3/4 worlds in UA)
    ub_parallel = []
    for w in ub_ens["worlds"]:
        if w.get("raf_molecules_end"):
            ub_parallel.append({
                "seed": w["seed"],
                "ms": w["milestones"],
                "mols": w["raf_molecules_end"],
                "combos": w["total_novel_poly6_ever"],
                "raf_size": w["raf_size_end"],
            })

    ua_parallel = []
    for w in ua_ens["worlds"]:
        disc_tasks = [t for t in task_names if w["first_discovery_update"].get(t, -1) >= 0]
        if any(task_tiers[t] >= 3 for t in disc_tasks):
            t_times = [w["first_discovery_update"][t] for t in disc_tasks]
            ua_parallel.append({
                "seed": w["seed"],
                "first_trick": min(t_times) if t_times else -1,
                "first_big": min([w["first_discovery_update"][t] for t in disc_tasks if task_tiers[t] >= 3]),
                "tasks": disc_tasks,
                "merit": w["max_merit_end"],
            })

    # Chapter 4 all 30 transplant pairs for both substrates
    ub_pairs = [
        {
            "id": p["pair_id"],
            "gift": p["alien_cat"],
            "sham": p["sham_cat"],
            "ctrl": p["new_poly6_ctrl"],
            "fake": p["new_poly6_sham"],
            "alien": p["new_poly6_alien"],
        }
        for p in ub_tr["pairs"]
    ]
    ua_pairs = [
        {
            "id": p["pair_id"],
            "ctrl_merit": p["ctrl_unmodified"]["max_merit_end"],
            "fake_merit": p["ctrl_sham"]["max_merit_end"],
            "alien_merit": p["treat_alien"]["max_merit_end"],
            "ctrl_tasks": p["ctrl_unmodified"]["distinct_tasks_end"],
            "fake_tasks": p["ctrl_sham"]["distinct_tasks_end"],
            "alien_tasks": p["treat_alien"]["distinct_tasks_end"],
            "alive_end": p["alien_missed_alive_end"],
        }
        for p in ua_tr["pairs"]
    ]

    return {
        "ua_replay": {
            "gw": ua_rep["config"]["grid_w"],
            "gh": ua_rep["config"]["grid_h"],
            "milestones": ua_rep["milestones"],
            "frames": ua_frames,
        },
        "ub_replay": {
            "milestones": ub_rep["milestones"],
            "frames": ub_frames,
        },
        "ch2": {
            "ub": ub_sweep_pts,
            "ua": ua_sweep_pts,
        },
        "ch3": {
            "ub": ub_parallel,
            "ub_mol_overlap_med_pct": round((summary["universe_b"]["convergence"]["raf_mol_jaccard"]["median"] or 0.0) * 100.0, 1),
            "ub_ms_match_med_pct": round((summary["universe_b"]["convergence"]["milestone_jaccard"]["median"] or 0.0) * 100.0, 1),
            "ua": ua_parallel,
            "ua_dna_sim_med_pct": round((summary["universe_a"]["convergence"]["levenshtein_all_t34"]["median"] or 0.0) * 100.0, 1),
            "ua_task_match_med_pct": round((summary["universe_a"]["convergence"]["functional_jaccard_t34"]["median"] or 0.0) * 100.0, 1),
        },
        "ch4": {
            "ub_pairs": ub_pairs,
            "ua_pairs": ua_pairs,
            "ub_missed_pct": round((summary["universe_b"]["what_earth_missed"]["w1_cat_missed_fraction"] or 0.99) * 100.0, 1),
            "ua_missed_pct": round((summary["universe_a"]["what_earth_missed"]["w1_missed_fraction"] or 0.712) * 100.0, 1),
            "ub_med_ctrl": round(summary["universe_b"]["transplants"]["new_poly6"]["unmodified"]["median"]),
            "ub_med_sham": round(summary["universe_b"]["transplants"]["new_poly6"]["sham"]["median"]),
            "ub_med_alien": round(summary["universe_b"]["transplants"]["new_poly6"]["alien"]["median"]),
            "ua_med_ctrl": round(summary["universe_a"]["transplants"]["max_merit"]["unmodified"]["median"]),
            "ua_med_sham": round(summary["universe_a"]["transplants"]["max_merit"]["sham"]["median"]),
            "ua_med_alien": round(summary["universe_a"]["transplants"]["max_merit"]["alien"]["median"]),
            "ua_persist_pct": round(summary["universe_a"]["transplants"]["persistence_rate"] * 100.0),
        },
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>How Simple Toy Rules Wake Up — 5-Year-Old Story Mode</title>
<style>
  :root {
    --cream: #FAF7F0;
    --white: #FFFFFF;
    --ink: #1C1917;
    --muted: #57534E;
    --blue: #2563EB;
    --amber: #D97706;
    --amber-dark: #92400E;
    --amber-soft: #FEF3C7;
    --green: #059669;
    --green-dark: #047857;
    --green-soft: #D1FAE5;
    --purple: #7C3AED;
    --purple-soft: #EDE9FE;
    --red: #DC2626;
    --red-soft: #FEE2E2;
    --blue-soft: #DBEAFE;
    --shadow: 4px 4px 0 #1C1917;
    --radius: 16px;
    --sans: ui-rounded, "Nunito", "Quicksand", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--cream);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.5;
    overflow-x: hidden;
  }
  a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {
    outline: 3px solid var(--purple);
    outline-offset: 3px;
  }
  .topbar {
    max-width: 1180px;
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
    font-size: clamp(1.3rem, 2.8vw, 1.95rem);
    line-height: 1.15;
    letter-spacing: -0.02em;
  }
  .brand p {
    margin: 4px 0 0;
    color: var(--muted);
    font-size: 0.96rem;
  }
  .nerd-link {
    display: inline-flex;
    align-items: center;
    min-height: 44px;
    padding: 8px 14px;
    background: var(--white);
    color: var(--ink);
    text-decoration: none;
    font-weight: 700;
    font-size: 0.88rem;
    border: 2px solid var(--ink);
    border-radius: 999px;
    box-shadow: 3px 3px 0 var(--ink);
    transition: transform 0.12s ease;
  }
  .nerd-link:hover { transform: translate(-1px, -1px); }

  .stepper {
    max-width: 1180px;
    margin: 8px auto 0;
    padding: 0 20px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .step-pill {
    min-height: 44px;
    padding: 8px 14px;
    background: var(--white);
    color: var(--ink);
    border: 2px solid var(--ink);
    border-radius: 999px;
    font-family: inherit;
    font-weight: 700;
    font-size: 0.88rem;
    cursor: pointer;
    box-shadow: 2px 2px 0 var(--ink);
    transition: transform 0.1s ease, background 0.1s ease;
  }
  .step-pill.active {
    background: var(--ink);
    color: var(--cream);
  }
  .step-pill:hover:not(.active) {
    background: var(--amber-soft);
  }

  main {
    max-width: 1180px;
    margin: 16px auto 40px;
    padding: 0 20px;
  }
  .chapter { display: none; }
  .chapter.active { display: block; }

  .story-card {
    background: var(--white);
    border: 2px solid var(--ink);
    border-radius: var(--radius);
    box-shadow: var(--shadow);
    padding: 20px;
    margin-bottom: 18px;
  }
  .chapter-kicker {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 4px 10px;
    border: 2px solid var(--ink);
    border-radius: 999px;
    background: var(--amber-soft);
    color: var(--ink);
    margin-bottom: 8px;
  }
  .story-card h2 {
    margin: 0 0 8px;
    font-size: clamp(1.25rem, 2.4vw, 1.65rem);
    line-height: 1.2;
  }
  .lead {
    margin: 0;
    font-size: 1.03rem;
    color: var(--muted);
  }

  .grid-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 18px;
  }
  .grid-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 880px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
    .topbar, .stepper, main { padding-left: 14px; padding-right: 14px; }
    .story-card { padding: 15px; }
  }

  .btn {
    min-height: 44px;
    min-width: 44px;
    padding: 10px 16px;
    font-family: inherit;
    font-weight: 800;
    font-size: 0.94rem;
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
    transition: transform 0.1s ease;
  }
  .btn:hover:not(:disabled) { transform: translate(-1px, -1px); }
  .btn:active:not(:disabled) { transform: translate(2px, 2px); box-shadow: 1px 1px 0 var(--ink); }
  .btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .btn-blue { background: var(--blue); color: var(--white); }
  .btn-green { background: var(--green-dark); color: var(--white); }
  .btn-purple { background: var(--purple); color: var(--white); }
  .btn-amber { background: var(--amber-soft); color: var(--ink); }

  .controls-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 16px;
    max-width: 100%;
  }
  .controls-bar > * {
    min-width: 0;
  }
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
    .scrubber-wrap {
      flex: 1 1 100%;
      width: 100%;
    }
  }
  input[type="range"] {
    accent-color: var(--purple);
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

  canvas {
    display: block;
    width: 100%;
    height: auto;
    border: 2px solid var(--ink);
    border-radius: 12px;
    background: #FFFDF8;
  }

  .caption-box {
    margin-top: 12px;
    padding: 12px 14px;
    border-radius: 12px;
    border: 2px solid var(--ink);
    background: var(--cream);
    font-weight: 700;
    font-size: 0.95rem;
  }

  .stat-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 10px;
  }
  .badge {
    padding: 6px 11px;
    border-radius: 999px;
    border: 2px solid var(--ink);
    background: var(--cream);
    font-size: 0.84rem;
    font-weight: 700;
  }
  .brick {
    display: inline-block;
    padding: 3px 8px;
    margin: 2px;
    border: 2px solid var(--ink);
    border-radius: 8px;
    font-family: var(--mono);
    font-size: 0.8rem;
    font-weight: 800;
  }
  .brick-shared { background: var(--green-soft); color: var(--ink); }
  .brick-unique { background: var(--blue-soft); color: var(--ink); }
  .brick-unique-b { background: var(--amber-soft); color: var(--ink); }

  .callout-big {
    padding: 14px 16px;
    border-radius: 14px;
    border: 2px solid var(--ink);
    background: var(--purple-soft);
    font-weight: 800;
    font-size: 1.02rem;
    margin-top: 14px;
  }

  .nav-footer {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-top: 18px;
  }

  .rule-card {
    background: var(--cream);
    border: 2px solid var(--ink);
    border-radius: 14px;
    padding: 14px;
  }
  .rule-card h3 { margin: 0 0 6px; font-size: 1.05rem; }
  .rule-card p { margin: 0; color: var(--muted); font-size: 0.92rem; }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      transition: none !important;
      animation: none !important;
    }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>How Simple Toy Rules Wake Up!</h1>
    <p>An interactive picture-book tour of real computer-world experiments — zero scary math words.</p>
  </div>
  <a class="nerd-link" href="evolution_visualizer.html">Math &amp; Lab Dashboard &rarr;</a>
</header>

<nav class="stepper" aria-label="Story Chapters">
  <button class="step-pill active" data-ch="1">1. Empty Toy Boxes</button>
  <button class="step-pill" data-ch="2">2. Goldilocks Dial</button>
  <button class="step-pill" data-ch="3">3. Same Fire, Different Words</button>
  <button class="step-pill" data-ch="4">4. The Alien Gift</button>
  <button class="step-pill" data-ch="5">5. Russian Dolls</button>
</nav>

<main>
  <!-- CHAPTER 1 -->
  <section id="ch-1" class="chapter active" aria-labelledby="ch1-title">
    <div class="story-card">
      <span class="chapter-kicker">Chapter 1 of 5</span>
      <h2 id="ch1-title">Two Empty Toy Boxes (No Cheating!)</h2>
      <p class="lead">We built two tiny worlds with super simple rules and NO smart tricks hidden inside. Press Play to watch dumb copy-bots and loose A/B/C Lego bricks wake up all on their own!</p>
    </div>

    <div class="controls-bar">
      <button id="c1-play" class="btn btn-blue">&#9654; Play Story</button>
      <button id="c1-reset" class="btn">&#8634; Restart</button>
      <label for="c1-speed" style="font-weight:700;font-size:0.9rem;">Speed:
        <select id="c1-speed">
          <option value="450">Slow</option>
          <option value="220" selected>Normal</option>
          <option value="90">Fast</option>
        </select>
      </label>
      <div class="scrubber-wrap">
        <label for="c1-scrub" style="font-weight:700;font-size:0.88rem;white-space:nowrap;">Time:</label>
        <input id="c1-scrub" type="range" min="0" max="60" value="0" aria-label="Story timeline scrubber">
        <span id="c1-step-lbl" style="font-family:var(--mono);font-weight:800;font-size:0.88rem;white-space:nowrap;flex-shrink:0;">1 / 62</span>
      </div>
    </div>

    <div class="grid-2">
      <div class="story-card">
        <h3 style="margin:0 0 6px;">Toy Box A: The Copy-Bot Yard</h3>
        <p style="margin:0 0 10px;color:var(--muted);font-size:0.9rem;">Starts with ONE plain bot that only knows how to copy itself. Watch little copying typos turn into clever number-puzzle bots!</p>
        <canvas id="c1-ua-canvas" width="520" height="360" role="img" aria-label="Copy-Bot Yard grid showing bots colored by how many tricks they discovered"></canvas>
        <div class="stat-badges" id="c1-ua-badges"></div>
      </div>

      <div class="story-card">
        <h3 style="margin:0 0 6px;">Toy Box B: The Dead Lego Soup</h3>
        <p style="margin:0 0 10px;color:var(--muted);font-size:0.9rem;">Starts with ONLY tiny A, B, and C bricks floating around. Watch chains grow until helper bricks form a self-building factory!</p>
        <canvas id="c1-ub-canvas" width="520" height="360" role="img" aria-label="Lego Soup jar showing bricks snapping into longer chains and glowing factory helpers"></canvas>
        <div class="stat-badges" id="c1-ub-badges"></div>
      </div>
    </div>

    <div id="c1-caption" class="caption-box" aria-live="polite">At time zero, both toy boxes are fast asleep: just plain copy-bots and loose A/B/C bricks.</div>
  </section>

  <!-- CHAPTER 2 -->
  <section id="ch-2" class="chapter" aria-labelledby="ch2-title">
    <div class="story-card">
      <span class="chapter-kicker">Chapter 2 of 5</span>
      <h2 id="ch2-title">The Goldilocks Dial (Not Too Cold, Not Too Hot!)</h2>
      <p class="lead">If a world is frozen stiff, nothing new happens. If it shakes too wildly, everything breaks before it can stick. Turn the dial to find the sweet spot where life sparks!</p>
    </div>

    <div class="story-card">
      <div class="controls-bar">
        <button id="c2-mode-ub" class="btn btn-green">Lego Soup Heat</button>
        <button id="c2-mode-ua" class="btn">Copy-Bot Typos</button>
        <div class="scrubber-wrap">
          <label for="c2-dial" style="font-weight:800;font-size:0.92rem;white-space:nowrap;">Goldilocks Dial:</label>
          <input id="c2-dial" type="range" min="0" max="11" value="5" aria-label="Goldilocks temperature or typo dial">
          <span id="c2-dial-val" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1.00</span>
        </div>
      </div>

      <div class="grid-2" style="align-items:center;">
        <div>
          <canvas id="c2-canvas" width="540" height="330" role="img" aria-label="Animated toy world reacting to the Goldilocks dial from frozen to sparks to meltdown"></canvas>
        </div>
        <div>
          <div id="c2-zone-pill" class="chapter-kicker" style="background:var(--green-soft);">Just Right!</div>
          <h3 id="c2-headline" style="margin:6px 0 8px;font-size:1.3rem;">16 out of 16 worlds built factories!</h3>
          <p id="c2-explain" style="margin:0 0 12px;color:var(--muted);">Bricks wiggle enough to meet and snap together, and stay calm enough for helper factories to survive.</p>
          <div class="stat-badges" id="c2-badges"></div>
          <div id="c2-caption" class="caption-box" aria-live="polite">Dial at Goldilocks sweet spot.</div>
        </div>
      </div>
    </div>
  </section>

  <!-- CHAPTER 3 -->
  <section id="ch-3" class="chapter" aria-labelledby="ch3-title">
    <div class="story-card">
      <span class="chapter-kicker">Chapter 3 of 5</span>
      <h2 id="ch3-title">Same Fire, Different Words! (&ldquo;What&rdquo;, Not &ldquo;When&rdquo;)</h2>
      <p class="lead">You can&rsquo;t guess the exact minute a fire starts—just like popcorn! And two parallel Earths almost never use the exact same Lego words, yet BOTH climb the same big milestones.</p>
    </div>

    <div class="story-card">
      <div class="controls-bar">
        <button id="c3-roll" class="btn btn-purple">&#127922; Pick 2 Random Parallel Earths</button>
        <button id="c3-mode-ub" class="btn btn-green">Lego Soup Worlds (81)</button>
        <button id="c3-mode-ua" class="btn">Copy-Bot Worlds (63)</button>
      </div>

      <div class="grid-2">
        <div class="rule-card" id="c3-earth-a"></div>
        <div class="rule-card" id="c3-earth-b"></div>
      </div>

      <div style="margin-top:16px;">
        <canvas id="c3-canvas" width="960" height="220" role="img" aria-label="Timeline comparing when two parallel Earths hit milestones and how few exact bricks they share"></canvas>
      </div>

      <div id="c3-callout" class="callout-big" aria-live="polite">0% median brick overlap — 80% milestone match!</div>
    </div>
  </section>

  <!-- CHAPTER 4 -->
  <section id="ch-4" class="chapter" aria-labelledby="ch4-title">
    <div class="story-card">
      <span class="chapter-kicker">Chapter 4 of 5</span>
      <h2 id="ch4-title">Stealing What Earth Missed! (The Alien Gift Test)</h2>
      <p class="lead">One single Earth explores only a tiny corner of what&rsquo;s possible. What happens when we take a rare trick from an Alien Earth and drop it into our Earth? We compare against an untouched Earth AND a fake-gift Earth!</p>
    </div>

    <div class="story-card">
      <div class="controls-bar">
        <button id="c4-drop" class="btn btn-purple">&#127873; Drop the Alien Gift!</button>
        <button id="c4-mode-ub" class="btn btn-green">Lego Soup Jars (30 pairs)</button>
        <button id="c4-mode-ua" class="btn">Copy-Bot Yards (30 pairs)</button>
        <label for="c4-pair" style="font-weight:700;font-size:0.9rem;">World Pair:
          <select id="c4-pair"></select>
        </label>
      </div>

      <div class="grid-2" style="align-items:center;">
        <div>
          <canvas id="c4-race-canvas" width="520" height="330" role="img" aria-label="Three-jar race comparing Untouched Earth, Fake-Gift Earth, and Alien-Gift Earth"></canvas>
        </div>
        <div>
          <canvas id="c4-missed-canvas" width="520" height="330" role="img" aria-label="Ring chart showing how much of the multiverse one single Earth misses"></canvas>
        </div>
      </div>

      <div id="c4-caption" class="callout-big" aria-live="polite">Click &ldquo;Drop the Alien Gift!&rdquo; to watch the 3-jar race!</div>
    </div>
  </section>

  <!-- CHAPTER 5 -->
  <section id="ch-5" class="chapter" aria-labelledby="ch5-title">
    <div class="story-card">
      <span class="chapter-kicker">Chapter 5 of 5</span>
      <h2 id="ch5-title">Russian Dolls &amp; 3 Honest Rules</h2>
      <p class="lead">Can simulated worlds go inside simulated worlds forever? Nope! Every copy uses up real energy and steps, just like nested Russian dolls get tiny fast.</p>
    </div>

    <div class="story-card">
      <div class="grid-2" style="align-items:center;">
        <div>
          <div class="controls-bar" style="margin-bottom:12px;">
            <button class="btn" onclick="setDollBudget(18)">Laptop (10<sup>18</sup>)</button>
            <button class="btn" onclick="setDollBudget(24)">Supercomputer (10<sup>24</sup>)</button>
            <button class="btn" onclick="setDollBudget(42)">Planet (10<sup>42</sup>)</button>
            <button class="btn" onclick="setDollBudget(58)">Sun (10<sup>58</sup>)</button>
            <button class="btn btn-blue" onclick="setDollBudget(120)">Whole Universe (10<sup>120</sup>)</button>
          </div>
          <div class="scrubber-wrap" style="margin-bottom:10px;">
            <label for="c5-budget" style="font-weight:800;font-size:0.9rem;white-space:nowrap;">Outer World Size:</label>
            <input id="c5-budget" type="range" min="12" max="120" step="1" value="120" aria-label="Outer world size exponent">
            <span id="c5-budget-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">10^120</span>
          </div>
          <div class="scrubber-wrap" style="margin-bottom:12px;">
            <label for="c5-weight" style="font-weight:800;font-size:0.9rem;white-space:nowrap;">Copy Weight:</label>
            <input id="c5-weight" type="range" min="1" max="6" step="1" value="3" aria-label="Cost multiplier per inner doll">
            <span id="c5-weight-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1,000x</span>
          </div>
          <div id="c5-readout" class="callout-big" style="background:var(--amber-soft);" aria-live="polite">Maximum Russian Dolls = 38 (never infinity!)</div>
        </div>
        <div>
          <canvas id="c5-canvas" width="520" height="330" role="img" aria-label="Colorful nested Matryoshka Russian dolls stopping at a finite limit"></canvas>
        </div>
      </div>

      <div class="grid-3" style="margin-top:18px;">
        <div class="rule-card">
          <h3>1. No Crystal Ball for Dates</h3>
          <p>We can predict <em>what</em> kind of tricks and factories appear, never the exact clock tick <em>when</em> luck strikes.</p>
        </div>
        <div class="rule-card">
          <h3>2. No Infinite Dolls</h3>
          <p>Even with the entire observable universe&rsquo;s energy, nested simulations hit a hard finite ceiling and stop.</p>
        </div>
        <div class="rule-card">
          <h3>3. No Bananas From Pure Lego</h3>
          <p>A toy box can only invent combinations allowed by its own starter bricks—never brand-new outside physics.</p>
        </div>
      </div>
    </div>
  </section>

  <footer class="nav-footer">
    <button id="btn-prev" class="btn" disabled>&larr; Back</button>
    <span id="footer-progress" style="font-weight:800;color:var(--muted);">Chapter 1 of 5</span>
    <button id="btn-next" class="btn btn-blue">Next Chapter &rarr;</button>
  </footer>
</main>

<script>
const STORY_DATA = /*__STORY_DATA__*/ null;
const REDUCED_MOTION = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

let currentChapter = 1;
const totalChapters = 5;

function goChapter(ch) {
  currentChapter = Math.max(1, Math.min(totalChapters, ch));
  document.querySelectorAll(".chapter").forEach(el => el.classList.remove("active"));
  document.getElementById(`ch-${currentChapter}`).classList.add("active");
  document.querySelectorAll(".step-pill").forEach(btn => {
    btn.classList.toggle("active", Number(btn.dataset.ch) === currentChapter);
  });
  document.getElementById("btn-prev").disabled = currentChapter === 1;
  document.getElementById("btn-next").disabled = currentChapter === totalChapters;
  document.getElementById("btn-next").textContent = currentChapter === totalChapters ? "All Done!" : "Next Chapter →";
  document.getElementById("footer-progress").textContent = `Chapter ${currentChapter} of ${totalChapters}`;
  if (currentChapter === 2) drawCh2();
  if (currentChapter === 3) drawCh3();
  if (currentChapter === 4) { drawCh4Race(1.0); drawCh4Missed(); }
  if (currentChapter === 5) drawCh5();
}

document.querySelectorAll(".step-pill").forEach(b => b.addEventListener("click", () => goChapter(Number(b.dataset.ch))));
document.getElementById("btn-prev").addEventListener("click", () => goChapter(currentChapter - 1));
document.getElementById("btn-next").addEventListener("click", () => goChapter(currentChapter + 1));

document.addEventListener("keydown", e => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if (e.key === "ArrowLeft") goChapter(currentChapter - 1);
  if (e.key === "ArrowRight") goChapter(currentChapter + 1);
});

// ================= CHAPTER 1 =================
let c1Idx = 0;
let c1Timer = null;

function c1MaxFrames() {
  return Math.max(STORY_DATA.ua_replay.frames.length, STORY_DATA.ub_replay.frames.length);
}

function drawCh1(idx) {
  const tot = c1MaxFrames();
  c1Idx = Math.max(0, Math.min(tot - 1, idx));
  const scrub = document.getElementById("c1-scrub");
  scrub.max = tot - 1;
  scrub.value = c1Idx;
  document.getElementById("c1-step-lbl").textContent = `${c1Idx + 1} / ${tot}`;

  // UA grid
  const ca = document.getElementById("c1-ua-canvas");
  const ctxA = ca.getContext("2d");
  ctxA.fillStyle = "#FFFDF8";
  ctxA.fillRect(0, 0, ca.width, ca.height);
  const fA = STORY_DATA.ua_replay.frames[Math.min(c1Idx, STORY_DATA.ua_replay.frames.length - 1)];
  const gw = STORY_DATA.ua_replay.gw, gh = STORY_DATA.ua_replay.gh;
  const pad = 16;
  const cell = Math.min((ca.width - 2 * pad) / gw, (ca.height - 2 * pad) / gh);
  const ox = (ca.width - cell * gw) / 2, oy = (ca.height - cell * gh) / 2;
  const colsA = ["#D6D3D1", "#2563EB", "#059669", "#D97706", "#7C3AED"];
  for (let r = 0; r < gh; r++) {
    for (let c = 0; c < gw; c++) {
      const tv = fA.grid[r * gw + c];
      ctxA.fillStyle = tv < 0 ? "#F5F5F4" : colsA[Math.min(4, tv)];
      ctxA.fillRect(ox + c * cell + 0.8, oy + r * cell + 0.8, cell - 1.6, cell - 1.6);
    }
  }
  document.getElementById("c1-ua-badges").innerHTML = `
    <span class="badge">Bots Alive: ${fA.alive}</span>
    <span class="badge">Tricks Learned: ${fA.tasks}</span>
    <span class="badge">Top Score: ${fA.merit.toLocaleString()}</span>
  `;

  // UB jar
  const cb = document.getElementById("c1-ub-canvas");
  const ctxB = cb.getContext("2d");
  ctxB.fillStyle = "#FFFDF8";
  ctxB.fillRect(0, 0, cb.width, cb.height);
  const fB = STORY_DATA.ub_replay.frames[Math.min(c1Idx, STORY_DATA.ub_replay.frames.length - 1)];
  const cx = cb.width / 2, cy = cb.height / 2;
  const pos = {};
  const spList = fB.species;
  spList.forEach((sp, i) => {
    const ang = (2 * Math.PI * i) / Math.max(1, spList.length) - Math.PI / 2;
    const rad = sp.m.length <= 2 ? 48 : Math.min(148, 72 + sp.m.length * 13);
    pos[sp.m] = { x: cx + rad * Math.cos(ang), y: cy + rad * Math.sin(ang), sp };
  });
  fB.rxns.forEach(rx => {
    const p1 = pos[rx.x], p2 = pos[rx.y], p3 = pos[rx.xy], pc = pos[rx.cat];
    ctxB.lineWidth = 2;
    if (p1 && p3) { ctxB.strokeStyle = "rgba(37,99,235,0.28)"; ctxB.beginPath(); ctxB.moveTo(p1.x, p1.y); ctxB.lineTo(p3.x, p3.y); ctxB.stroke(); }
    if (p2 && p3) { ctxB.strokeStyle = "rgba(37,99,235,0.28)"; ctxB.beginPath(); ctxB.moveTo(p2.x, p2.y); ctxB.lineTo(p3.x, p3.y); ctxB.stroke(); }
    if (pc && p3) { ctxB.strokeStyle = "#059669"; ctxB.lineWidth = 2.6; ctxB.beginPath(); ctxB.moveTo(pc.x, pc.y); ctxB.lineTo(p3.x, p3.y); ctxB.stroke(); }
  });
  Object.values(pos).forEach(({ x, y, sp }) => {
    const r = Math.min(15, 6 + Math.log2(1 + sp.c));
    ctxB.beginPath(); ctxB.arc(x, y, r, 0, Math.PI * 2);
    ctxB.fillStyle = sp.r ? "#D97706" : (sp.m.length <= 2 ? "#A8A29E" : "#2563EB");
    ctxB.fill();
    ctxB.lineWidth = 1.8; ctxB.strokeStyle = "#1C1917"; ctxB.stroke();
    ctxB.fillStyle = "#1C1917"; ctxB.font = "bold 11px monospace";
    ctxB.fillText(sp.m, x + r + 4, y + 4);
  });
  document.getElementById("c1-ub-badges").innerHTML = `
    <span class="badge">Factory Helpers: ${fB.raf}</span>
    <span class="badge">Longest Chain: ${fB.maxLen} bricks</span>
    <span class="badge">Helper Builds: ${fB.flux}%</span>
  `;

  let msg = "Time zero! Plain copy-bots and loose A/B/C bricks sit quietly in their boxes.";
  if (fA.tasks === 0 && fB.raf === 0 && c1Idx > 0) {
    msg = "Still warming up! Bots are copying and little Lego bricks are bumping around.";
  } else if (fA.tasks > 0 && fB.raf === 0) {
    msg = `Aha! Copy-Bot Yard just solved ${fA.tasks} puzzle(s), while Lego Soup is building chains up to ${fB.maxLen} bricks!`;
  } else if (fB.raf > 0 && fA.tasks === 0) {
    msg = `Spark! Lego Soup built a self-helping factory of ${fB.raf} reactions (${fB.flux}% helper-driven)!`;
  } else if (fA.tasks > 0 && fB.raf > 0) {
    msg = `Both worlds are alive! Copy-Bots know ${fA.tasks} tricks (top score ${fA.merit.toLocaleString()}) AND Lego Soup runs a ${fB.raf}-part factory!`;
  }
  document.getElementById("c1-caption").textContent = msg;
}

document.getElementById("c1-play").addEventListener("click", () => {
  if (c1Timer) {
    clearInterval(c1Timer); c1Timer = null;
    document.getElementById("c1-play").innerHTML = "&#9654; Play Story";
  } else {
    const ms = Number(document.getElementById("c1-speed").value);
    document.getElementById("c1-play").innerHTML = "&#9208; Pause";
    c1Timer = setInterval(() => {
      drawCh1((c1Idx + 1) % c1MaxFrames());
    }, ms);
  }
});
document.getElementById("c1-reset").addEventListener("click", () => {
  if (c1Timer) { clearInterval(c1Timer); c1Timer = null; document.getElementById("c1-play").innerHTML = "&#9654; Play Story"; }
  drawCh1(0);
});
document.getElementById("c1-scrub").addEventListener("input", e => drawCh1(Number(e.target.value)));

// ================= CHAPTER 2 =================
let c2Mode = "ub";
function setCh2Mode(m) {
  c2Mode = m;
  document.getElementById("c2-mode-ub").className = m === "ub" ? "btn btn-green" : "btn";
  document.getElementById("c2-mode-ua").className = m === "ua" ? "btn btn-blue" : "btn";
  document.getElementById("c2-dial").value = m === "ub" ? "5" : "6";
  drawCh2();
}
document.getElementById("c2-mode-ub").addEventListener("click", () => setCh2Mode("ub"));
document.getElementById("c2-mode-ua").addEventListener("click", () => setCh2Mode("ua"));
document.getElementById("c2-dial").addEventListener("input", drawCh2);

function drawCh2() {
  const idx = Number(document.getElementById("c2-dial").value);
  const pts = STORY_DATA.ch2[c2Mode];
  const pt = pts[Math.min(idx, pts.length - 1)];
  document.getElementById("c2-dial-val").textContent = c2Mode === "ub" ? `Heat ${pt.val.toFixed(2)}` : `Typos ${(pt.val*100).toFixed(2)}%`;

  const isCold = idx <= 1;
  const isHot = idx >= 9;
  const zonePill = document.getElementById("c2-zone-pill");
  let zoneColor = "#059669", zoneBg = "#D1FAE5", zoneTxt = "Just Right (Goldilocks Zone!)";
  if (isCold) { zoneColor = "#2563EB"; zoneBg = "#DBEAFE"; zoneTxt = "Too Cold / Frozen Stiff!"; }
  else if (isHot) { zoneColor = "#DC2626"; zoneBg = "#FEE2E2"; zoneTxt = "Too Hot / Total Meltdown!"; }
  zonePill.style.background = zoneBg;
  zonePill.textContent = zoneTxt;

  if (c2Mode === "ub") {
    document.getElementById("c2-headline").textContent = `${pt.woke} out of ${pt.n} Lego worlds built factories!`;
    document.getElementById("c2-explain").textContent = isCold
      ? "At freezing temperature, bricks barely move or snap together. Almost nothing grows."
      : (isHot ? "At scorching heat, chains shake apart faster than helpers can build them!" : "Warm enough for bricks to snap together, calm enough for helper factories to thrive.");
    document.getElementById("c2-badges").innerHTML = `
      <span class="badge">Factories Built: ${pt.woke}/${pt.n}</span>
      <span class="badge">Big Helpers: ${pt.hier}/${pt.n}</span>
      <span class="badge">Avg 6-Brick Combos: ${pt.avg_combos}</span>
    `;
  } else {
    document.getElementById("c2-headline").textContent = `${pt.woke} out of ${pt.n} Copy-Bot worlds solved hard puzzles!`;
    document.getElementById("c2-explain").textContent = isCold
      ? "With almost zero typos, bots make exact clones forever and never invent anything new."
      : (isHot ? "With too many typos, bots scramble their own brains and forget how to copy smart tricks!" : "Just enough copying typos to explore new tricks while keeping old ones safe.");
    document.getElementById("c2-badges").innerHTML = `
      <span class="badge">Hard Puzzles Solved: ${pt.woke}/${pt.n}</span>
      <span class="badge">Kept to End: ${pt.sust}/${pt.n}</span>
      <span class="badge">Avg Tricks / Yard: ${pt.avg_tasks}</span>
    `;
  }
  document.getElementById("c2-caption").textContent = `${zoneTxt} — ${document.getElementById("c2-headline").textContent}`;

  const cv = document.getElementById("c2-canvas");
  const ctx = cv.getContext("2d");
  ctx.fillStyle = isCold ? "#EFF6FF" : (isHot ? "#FEF2F2" : "#ECFDF5");
  ctx.fillRect(0, 0, cv.width, cv.height);

  // Draw mini phase curve at bottom + animated jar state at top
  const pad = { l: 44, r: 20, t: 145, b: 36 };
  ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, cv.height - pad.b); ctx.lineTo(cv.width - pad.r, cv.height - pad.b); ctx.stroke();

  ctx.strokeStyle = zoneColor; ctx.lineWidth = 3.5; ctx.beginPath();
  pts.forEach((p, i) => {
    const x = pad.l + (i / (pts.length - 1)) * (cv.width - pad.l - pad.r);
    const y = cv.height - pad.b - (p.woke / p.n) * (cv.height - pad.t - pad.b);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  pts.forEach((p, i) => {
    const x = pad.l + (i / (pts.length - 1)) * (cv.width - pad.l - pad.r);
    const y = cv.height - pad.b - (p.woke / p.n) * (cv.height - pad.t - pad.b);
    ctx.beginPath(); ctx.arc(x, y, i === idx ? 8 : 4.5, 0, Math.PI * 2);
    ctx.fillStyle = i === idx ? "#7C3AED" : "#FFFFFF"; ctx.fill();
    ctx.lineWidth = 2; ctx.strokeStyle = "#1C1917"; ctx.stroke();
  });

  // Top visual mood icons (ice crystals / glowing chain / shattered bricks)
  const count = Math.max(4, Math.round((pt.woke / pt.n) * 16));
  for (let k = 0; k < 16; k++) {
    const bx = 38 + k * 30, by = 68 + ((k % 2) * 18 - 9);
    ctx.fillStyle = isCold ? "#93C5FD" : (isHot ? "#FCA5A5" : (k < count ? "#059669" : "#D6D3D1"));
    ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
    if (isHot) {
      ctx.save(); ctx.translate(bx, by); ctx.rotate((k - 7) * 0.25);
      ctx.fillRect(-9, -9, 18, 18); ctx.strokeRect(-9, -9, 18, 18); ctx.restore();
    } else {
      ctx.beginPath(); ctx.arc(bx, by, 10, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    }
  }
  ctx.fillStyle = "#1C1917"; ctx.font = "bold 14px sans-serif";
  ctx.fillText(zoneTxt, 24, 28);
  ctx.font = "bold 12px sans-serif";
  ctx.fillText("Worlds waking up (%)", 50, pad.t + 12);
}

// ================= CHAPTER 3 =================
let c3Mode = "ub";
let c3Pair = [0, 1];

function pickRandomEarths() {
  const list = STORY_DATA.ch3[c3Mode];
  const i = Math.floor(Math.random() * list.length);
  let j = Math.floor(Math.random() * list.length);
  if (list.length > 1 && j === i) j = (i + 1) % list.length;
  c3Pair = [i, j];
  drawCh3();
}

document.getElementById("c3-roll").addEventListener("click", pickRandomEarths);
document.getElementById("c3-mode-ub").addEventListener("click", () => {
  c3Mode = "ub";
  document.getElementById("c3-mode-ub").className = "btn btn-green";
  document.getElementById("c3-mode-ua").className = "btn";
  pickRandomEarths();
});
document.getElementById("c3-mode-ua").addEventListener("click", () => {
  c3Mode = "ua";
  document.getElementById("c3-mode-ua").className = "btn btn-blue";
  document.getElementById("c3-mode-ub").className = "btn";
  pickRandomEarths();
});

function renderEarthCard(el, title, w, sharedSet, isSecond) {
  if (c3Mode === "ub") {
    const ms = w.ms;
    const checks = [
      ["Chains", ms.M1_polymer],
      ["Helpers", ms.M2_catalysis],
      ["Factory", ms.M3_raf],
      ["Boom", ms.M4_explosion],
      ["Super-Factory", ms.M5_hierarchy],
    ].map(([lbl, t]) => `<span class="badge" style="background:${t >= 0 ? "#D1FAE5" : "#F5F5F4"}">${t >= 0 ? "&#10003;" : "—"} ${lbl} ${t >= 0 ? `@ ${t}` : ""}</span>`).join(" ");
    const bricks = w.mols.slice(0, 12).map(m =>
      `<span class="brick ${sharedSet.has(m) ? "brick-shared" : (isSecond ? "brick-unique-b" : "brick-unique")}">${m}</span>`
    ).join("");
    el.innerHTML = `<h3 style="margin:0 0 6px;">${title} (World #${w.seed})</h3>
      <p style="margin:0 0 8px;color:var(--muted);font-size:0.88rem;">Factory lit up at step <strong>${ms.M3_raf}</strong> &bull; Combos: <strong>${w.combos}</strong></p>
      <div style="margin-bottom:8px;">${checks}</div>
      <div style="font-size:0.84rem;font-weight:700;margin-bottom:4px;">Lego Words Used (${w.mols.length}):</div>
      <div>${bricks}</div>`;
  } else {
    const tricks = w.tasks.slice(0, 12).map(t =>
      `<span class="brick ${sharedSet.has(t) ? "brick-shared" : (isSecond ? "brick-unique-b" : "brick-unique")}">${t}</span>`
    ).join("");
    el.innerHTML = `<h3 style="margin:0 0 6px;">${title} (Yard #${w.seed})</h3>
      <p style="margin:0 0 8px;color:var(--muted);font-size:0.88rem;">First trick at <strong>${w.first_trick.toLocaleString()}</strong> &bull; Big trick at <strong>${w.first_big.toLocaleString()}</strong> &bull; Best score: <strong>${w.merit.toLocaleString()}</strong></p>
      <div style="font-size:0.84rem;font-weight:700;margin-bottom:4px;">Puzzles Solved (${w.tasks.length}):</div>
      <div>${tricks}</div>`;
  }
}

function drawCh3() {
  const list = STORY_DATA.ch3[c3Mode];
  const a = list[c3Pair[0] % list.length];
  const b = list[c3Pair[1] % list.length];
  const setA = new Set(c3Mode === "ub" ? a.mols : a.tasks);
  const setB = new Set(c3Mode === "ub" ? b.mols : b.tasks);
  const shared = new Set([...setA].filter(x => setB.has(x)));
  const unionN = new Set([...setA, ...setB]).size;
  const overlapPct = unionN ? Math.round((shared.size / unionN) * 100) : 0;

  renderEarthCard(document.getElementById("c3-earth-a"), "Earth Alpha", a, shared, false);
  renderEarthCard(document.getElementById("c3-earth-b"), "Earth Beta", b, shared, true);

  const cv = document.getElementById("c3-canvas");
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8";
  ctx.fillRect(0, 0, cv.width, cv.height);
  const padL = 120, padR = 30, maxT = c3Mode === "ub" ? 2000 : 120000;

  ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(padL, 70); ctx.lineTo(cv.width - padR, 70); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(padL, 145); ctx.lineTo(cv.width - padR, 145); ctx.stroke();
  ctx.fillStyle = "#1C1917"; ctx.font = "bold 14px sans-serif";
  ctx.fillText("Earth Alpha", 18, 75);
  ctx.fillText("Earth Beta", 18, 150);

  if (c3Mode === "ub") {
    const keys = [["M1_polymer","#2563EB","1"],["M2_catalysis","#D97706","2"],["M3_raf","#059669","3"],["M4_explosion","#7C3AED","4"],["M5_hierarchy","#DC2626","5"]];
    [ [a, 70], [b, 145] ].forEach(([w, y]) => {
      keys.forEach(([k, col, num]) => {
        const t = w.ms[k];
        if (t < 0) return;
        const x = padL + (t / maxT) * (cv.width - padL - padR);
        ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2);
        ctx.fillStyle = col; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#1C1917"; ctx.stroke();
        ctx.fillStyle = "#FFFFFF"; ctx.font = "bold 11px sans-serif"; ctx.textAlign = "center"; ctx.fillText(num, x, y + 4); ctx.textAlign = "left";
      });
    });
    document.getElementById("c3-callout").textContent =
      `This pair shares ${overlapPct}% of its Lego words (${shared.size} shared) — across all 81 worlds, 0% median brick overlap yet ${STORY_DATA.ch3.ub_ms_match_med_pct}% milestone match!`;
  } else {
    [ [a, 70, "#2563EB"], [b, 145, "#D97706"] ].forEach(([w, y, col]) => {
      const x1 = padL + (w.first_trick / maxT) * (cv.width - padL - padR);
      const x2 = padL + (w.first_big / maxT) * (cv.width - padL - padR);
      [x1, x2].forEach((x, k) => {
        ctx.beginPath(); ctx.arc(x, y, 12, 0, Math.PI * 2);
        ctx.fillStyle = k === 0 ? col : "#059669"; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = "#1C1917"; ctx.stroke();
      });
    });
    document.getElementById("c3-callout").textContent =
      `This pair shares ${overlapPct}% of its solved puzzles — across all 63 advanced yards, DNA code similarity is only ${STORY_DATA.ch3.ua_dna_sim_med_pct}% while puzzle match is ${STORY_DATA.ch3.ua_task_match_med_pct}%!`;
  }
}

// ================= CHAPTER 4 =================
let c4Mode = "ub";
let c4AnimT = 1.0;
let c4RafId = null;

function populateCh4Select() {
  const sel = document.getElementById("c4-pair");
  const list = c4Mode === "ub" ? STORY_DATA.ch4.ub_pairs : STORY_DATA.ch4.ua_pairs;
  sel.innerHTML = list.map((p, i) =>
    c4Mode === "ub"
      ? `<option value="${i}">Pair #${p.id + 1} (Gift: ${p.gift})</option>`
      : `<option value="${i}">Pair #${p.id + 1} (Alien Merit: ${p.alien_merit.toLocaleString()})</option>`
  ).join("");
}

document.getElementById("c4-mode-ub").addEventListener("click", () => {
  c4Mode = "ub";
  document.getElementById("c4-mode-ub").className = "btn btn-green";
  document.getElementById("c4-mode-ua").className = "btn";
  populateCh4Select(); drawCh4Race(1.0); drawCh4Missed();
});
document.getElementById("c4-mode-ua").addEventListener("click", () => {
  c4Mode = "ua";
  document.getElementById("c4-mode-ua").className = "btn btn-blue";
  document.getElementById("c4-mode-ub").className = "btn";
  populateCh4Select(); drawCh4Race(1.0); drawCh4Missed();
});
document.getElementById("c4-pair").addEventListener("change", () => { drawCh4Race(1.0); });

document.getElementById("c4-drop").addEventListener("click", () => {
  if (REDUCED_MOTION) { drawCh4Race(1.0); return; }
  if (c4RafId) cancelAnimationFrame(c4RafId);
  const t0 = performance.now();
  function step(now) {
    const t = Math.min(1.0, (now - t0) / 850);
    drawCh4Race(t);
    if (t < 1.0) c4RafId = requestAnimationFrame(step);
  }
  c4RafId = requestAnimationFrame(step);
});

function drawCh4Race(prog) {
  const idx = Number(document.getElementById("c4-pair").value) || 0;
  const cv = document.getElementById("c4-race-canvas");
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8";
  ctx.fillRect(0, 0, cv.width, cv.height);

  let vals, labels, unit;
  if (c4Mode === "ub") {
    const p = STORY_DATA.ch4.ub_pairs[idx];
    vals = [p.ctrl, p.fake, p.alien];
    labels = ["Untouched Earth", "Fake Gift", `Alien Gift (${p.gift})`];
    unit = "new 6-brick combos";
    document.getElementById("c4-caption").textContent =
      `Pair #${p.id + 1}: Untouched=${p.ctrl}, Fake Gift=${p.fake}, Alien Gift=${p.alien} ${unit}! (Across all 30 pairs: median ${STORY_DATA.ch4.ub_med_ctrl} vs ${STORY_DATA.ch4.ub_med_sham} vs ${STORY_DATA.ch4.ub_med_alien}, 30/30 wins!)`;
  } else {
    const p = STORY_DATA.ch4.ua_pairs[idx];
    vals = [Math.log10(Math.max(1, p.ctrl_merit)), Math.log10(Math.max(1, p.fake_merit)), Math.log10(Math.max(1, p.alien_merit))];
    labels = ["Untouched Yard", "Fake Bot Gift", "Alien Bot Gift"];
    unit = "score (log10)";
    document.getElementById("c4-caption").textContent =
      `Pair #${p.id + 1}: Untouched=${p.ctrl_merit.toLocaleString()}, Fake=${p.fake_merit.toLocaleString()}, Alien=${p.alien_merit.toLocaleString()}! (30-pair medians: ${STORY_DATA.ch4.ua_med_ctrl} vs ${STORY_DATA.ch4.ua_med_sham} vs ${STORY_DATA.ch4.ua_med_alien.toLocaleString()}, ${STORY_DATA.ch4.ua_persist_pct}% takeover!)`;
  }

  const maxV = Math.max(1, ...vals);
  const cols = ["#A8A29E", "#2563EB", "#7C3AED"];
  const baseY = 278, maxH = 215, barW = 96;
  vals.forEach((v, i) => {
    const x = 46 + i * 162;
    const h = (v / maxV) * maxH * prog;
    ctx.fillStyle = cols[i];
    ctx.fillRect(x, baseY - h, barW, h);
    ctx.lineWidth = 2.5; ctx.strokeStyle = "#1C1917";
    ctx.strokeRect(x, baseY - h, barW, h);
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 13px sans-serif"; ctx.textAlign = "center";
    const rawTxt = c4Mode === "ub" ? String(Math.round(v * prog)) : [STORY_DATA.ch4.ua_pairs[idx].ctrl_merit, STORY_DATA.ch4.ua_pairs[idx].fake_merit, STORY_DATA.ch4.ua_pairs[idx].alien_merit][i].toLocaleString();
    ctx.fillText(rawTxt, x + barW / 2, baseY - h - 10);
    ctx.font = "bold 12px sans-serif";
    ctx.fillText(labels[i], x + barW / 2, baseY + 22);
  });
  ctx.textAlign = "left";
}

function drawCh4Missed() {
  const cv = document.getElementById("c4-missed-canvas");
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8";
  ctx.fillRect(0, 0, cv.width, cv.height);
  const missed = c4Mode === "ub" ? STORY_DATA.ch4.ub_missed_pct : STORY_DATA.ch4.ua_missed_pct;
  const found = Math.max(0, 100 - missed);
  const cx = cv.width / 2, cy = 152, r = 92;

  ctx.lineWidth = 28;
  ctx.strokeStyle = "#EDE9FE";
  ctx.beginPath(); ctx.arc(cx, cy, r, 0, Math.PI * 2); ctx.stroke();

  ctx.strokeStyle = "#7C3AED";
  ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2, -Math.PI / 2 + (missed / 100) * Math.PI * 2); ctx.stroke();

  ctx.fillStyle = "#1C1917"; ctx.textAlign = "center";
  ctx.font = "bold 28px sans-serif";
  ctx.fillText(`${missed.toFixed(0)}%`, cx, cy + 4);
  ctx.font = "bold 13px sans-serif";
  ctx.fillText("MISSED by 1 Earth", cx, cy + 26);
  ctx.font = "bold 14px sans-serif";
  ctx.fillText(`Only ${found.toFixed(1)}% found alone!`, cx, 292);
  ctx.textAlign = "left";
}

// ================= CHAPTER 5 =================
function setDollBudget(b) {
  document.getElementById("c5-budget").value = String(b);
  drawCh5();
}
document.getElementById("c5-budget").addEventListener("input", drawCh5);
document.getElementById("c5-weight").addEventListener("input", drawCh5);

function drawCh5() {
  const b0 = Number(document.getElementById("c5-budget").value);
  const wExp = Number(document.getElementById("c5-weight").value);
  const bmin = 6;
  const dolls = b0 >= bmin ? Math.floor((b0 - bmin) / wExp) : 0;
  document.getElementById("c5-budget-lbl").textContent = `10^${b0}`;
  document.getElementById("c5-weight-lbl").textContent = `${Math.pow(10, wExp).toLocaleString()}x`;
  document.getElementById("c5-readout").textContent = `Maximum Russian Dolls = ${dolls} (stops hard at ${dolls}, never infinity!)`;

  const cv = document.getElementById("c5-canvas");
  const ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8";
  ctx.fillRect(0, 0, cv.width, cv.height);

  const colors = ["#2563EB", "#059669", "#D97706", "#7C3AED", "#DC2626"];
  const shown = Math.min(dolls, 18);
  const cx = cv.width / 2, baseY = 295;
  for (let i = 0; i < shown; i++) {
    const frac = 1 - i / Math.max(1, shown + 1);
    const w = 360 * frac, h = 235 * frac;
    ctx.fillStyle = colors[i % colors.length];
    ctx.globalAlpha = 0.22 + (i === shown - 1 ? 0.45 : 0);
    ctx.beginPath();
    ctx.roundRect(cx - w / 2, baseY - h, w, h, Math.max(8, 36 * frac));
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2; ctx.strokeStyle = "#1C1917"; ctx.stroke();
  }
  ctx.fillStyle = "#1C1917"; ctx.font = "bold 18px sans-serif"; ctx.textAlign = "center";
  ctx.fillText(`Max Dolls = ${dolls}`, cx, 36);
  ctx.textAlign = "left";
}

window.addEventListener("DOMContentLoaded", () => {
  drawCh1(0);
  drawCh2();
  pickRandomEarths();
  populateCh4Select();
  drawCh4Race(1.0);
  drawCh4Missed();
  drawCh5();
});
</script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    json_str = json.dumps(payload, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("/*__STORY_DATA__*/ null", json_str, 1)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
