#!/usr/bin/env python3
"""
Statistical analysis, 300-DPI figure generation, and offline HTML interactive visualizer for:
  Hearth-World (Pure-Thermodynamics Pyrophilia, Fire-Tending, and Zero-Lightning Fire-Making)

Outputs:
  - scratch/results/hw_summary_stats.json
  - fig_fire_emergence.png
  - hearth_world_live.html
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

BRAIN_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = BRAIN_DIR / "scratch" / "results"
OUT_STATS = RESULTS_DIR / "hw_summary_stats.json"
OUT_FIG = BRAIN_DIR / "fig_fire_emergence.png"
OUT_HTML = BRAIN_DIR / "hearth_world_live.html"

PALETTE = {
    "orange": "#EA580C",
    "amber": "#D97706",
    "blue": "#2563EB",
    "green": "#059669",
    "gray": "#6B7280",
    "slate": "#334155",
    "red": "#DC2626",
    "dark": "#1C1917",
}


def load_json(name: str) -> Any:
    with open(RESULTS_DIR / name, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_p(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def iqr_summary(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "n": 0, "median": None, "q25": None, "q75": None, "iqr": None,
            "mean": None, "std": None, "min": None, "max": None, "sum": 0.0,
        }
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "n": int(arr.size),
        "median": float(med),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "sum": float(np.sum(arr)),
    }


def mwu(a: list[float], b: list[float]) -> dict[str, float]:
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"u": float(res.statistic), "p": float(res.pvalue)}


def fisher_rate(c1: int, n1: int, c2: int, n2: int) -> dict[str, Any]:
    odds, p = stats.fisher_exact([[c1, n1 - c1], [c2, n2 - c2]], alternative="two-sided")
    return {
        "odds": None if math.isinf(odds) else float(odds),
        "p": float(p),
    }


def summarize_group(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(worlds)
    s1 = sum(1 for w in worlds if w["stages"]["stage1_pyrophilia"])
    s2 = sum(1 for w in worlds if w["stages"]["stage2_tending"])
    s3 = sum(1 for w in worlds if w["stages"]["stage3_firemaking"])

    winter_pops = []
    for w in worlds:
        tp = w.get("traj_pop", [])
        ta = w.get("traj_mean_t_amb", [])
        wp = [p for p, t in zip(tp, ta) if t < 0.7]
        winter_pops.append(float(np.mean(wp)) if wp else float(w["pop_end"]))

    metrics = {
        "pop_end": [w["pop_end"] for w in worlds],
        "winter_pop_mean": winter_pops,
        "mean_energy_end": [w["mean_energy_end"] for w in worlds],
        "total_u_eaten": [w["total_u_eaten"] for w in worlds],
        "total_f_eaten": [w["total_f_eaten"] for w in worlds],
        "total_bite_eaten": [w["total_bite_eaten"] for w in worlds],
        "winter_halo_occ": [w["winter_halo_occ"] for w in worlds],
        "halo_enrichment": [w["halo_enrichment"] for w in worlds],
        "burn_death_frac": [w["burn_death_frac"] for w in worlds],
        "hot_drops": [w["hot_drops"] for w in worlds],
        "cold_drops": [w["cold_drops"] for w in worlds],
        "fueling_enrichment": [w["fueling_enrichment"] for w in worlds],
        "mean_hotspot_dur": [w["mean_hotspot_dur"] for w in worlds],
        "max_hotspot_dur": [w["max_hotspot_dur"] for w in worlds],
        "env_ignitions_total": [w["env_ignitions_total"] for w in worlds],
        "creature_ignitions_sustained": [w["creature_ignitions_sustained"] for w in worlds],
        "zero_lightning_ignitions_all": [w["zero_lightning_ignitions_all"] for w in worlds],
        "zero_lightning_ignitions_sustained": [w["zero_lightning_ignitions_sustained"] for w in worlds],
    }
    return {
        "n": n,
        "stages": {
            "stage1_count": s1, "stage1_rate": s1 / n if n else 0.0,
            "stage2_count": s2, "stage2_rate": s2 / n if n else 0.0,
            "stage3_count": s3, "stage3_rate": s3 / n if n else 0.0,
        },
        "metrics": {k: iqr_summary(v) for k, v in metrics.items()},
        "_raw": metrics,
    }


def analyze_all() -> tuple[dict[str, Any], dict[str, Any]]:
    ens = load_json("hw_ensemble.json")
    emp = load_json("hw_control_empty.json")
    clu = load_json("hw_control_clueless.json")
    nox = load_json("hw_control_no_exothermic.json")

    groups = {
        "evolved": summarize_group(ens["worlds"]),
        "empty": summarize_group(emp["worlds"]),
        "clueless": summarize_group(clu["worlds"]),
        "no_exothermic": summarize_group(nox["worlds"]),
    }

    evo_raw = groups["evolved"]["_raw"]
    evo_s = groups["evolved"]["stages"]
    tests: dict[str, Any] = {}
    for cname in ["empty", "clueless", "no_exothermic"]:
        c_raw = groups[cname]["_raw"]
        c_s = groups[cname]["stages"]
        tests[f"evolved_vs_{cname}"] = {
            "stage1_fisher": fisher_rate(evo_s["stage1_count"], groups["evolved"]["n"], c_s["stage1_count"], groups[cname]["n"]),
            "stage2_fisher": fisher_rate(evo_s["stage2_count"], groups["evolved"]["n"], c_s["stage2_count"], groups[cname]["n"]),
            "stage3_fisher": fisher_rate(evo_s["stage3_count"], groups["evolved"]["n"], c_s["stage3_count"], groups[cname]["n"]),
            "halo_enrichment_mwu": mwu(evo_raw["halo_enrichment"], c_raw["halo_enrichment"]),
            "fueling_enrichment_mwu": mwu(evo_raw["fueling_enrichment"], c_raw["fueling_enrichment"]),
            "mean_hotspot_dur_mwu": mwu(evo_raw["mean_hotspot_dur"], c_raw["mean_hotspot_dur"]),
            "zl_sustained_mwu": mwu(evo_raw["zero_lightning_ignitions_sustained"], c_raw["zero_lightning_ignitions_sustained"]),
            "pop_end_mwu": mwu(evo_raw["pop_end"], c_raw["pop_end"]),
            "winter_pop_mean_mwu": mwu(evo_raw["winter_pop_mean"], c_raw["winter_pop_mean"]),
            "total_u_eaten_mwu": mwu(evo_raw["total_u_eaten"], c_raw["total_u_eaten"]),
        }

    clean_groups = {
        k: {"n": v["n"], "stages": v["stages"], "metrics": v["metrics"]}
        for k, v in groups.items()
    }
    stats_out = {
        "config": ens["config"],
        "groups": clean_groups,
        "tests": tests,
    }
    return stats_out, groups


def plot_fire_emergence(stats_out: dict[str, Any], raw_groups: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8))
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]
    rng = np.random.default_rng(17)

    g_keys = ["evolved", "clueless", "no_exothermic", "empty"]
    g_labels = ["Evolved\n(n=40)", "Clueless\n(n=20)", "No-Fire\n(n=20)", "Empty\n(n=20)"]
    g_cols = [PALETTE["orange"], PALETTE["blue"], PALETTE["gray"], PALETTE["slate"]]

    # Panel A: Stage 1 Halo Enrichment
    vals_a = [raw_groups[k]["_raw"]["halo_enrichment"] for k in g_keys[:3]]
    bp1 = ax1.boxplot(vals_a, patch_artist=True, widths=0.46, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, c in zip(bp1["boxes"], g_cols[:3]):
        p.set_facecolor(c); p.set_alpha(0.6)
    for i, arr in enumerate(vals_a, start=1):
        ax1.scatter(np.full(len(arr), i) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax1.axhline(1.0, color=PALETTE["gray"], ls=":", lw=1.2)
    ax1.set_xticks([1, 2, 3])
    ax1.set_xticklabels(g_labels[:3], fontsize=8.8)
    ax1.set_ylabel("Winter Warm-Halo Enrichment (ratio vs area)")
    ax1.set_title("A. Stage 1 (Pyrophilia): Winter Warmth Seeking")
    t_s1 = stats_out["tests"]["evolved_vs_clueless"]
    ax1.text(
        0.97, 0.96,
        f"Stage 1 Pass: Evo {stats_out['groups']['evolved']['stages']['stage1_rate']*100:.1f}%\n"
        f"Halo med: Evo {stats_out['groups']['evolved']['metrics']['halo_enrichment']['median']:.2f}x\n"
        f"vs Clueless {stats_out['groups']['clueless']['metrics']['halo_enrichment']['median']:.2f}x\n"
        f"MWU p = {fmt_p(t_s1['halo_enrichment_mwu']['p'])}",
        transform=ax1.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["orange"], alpha=0.94),
    )

    # Panel B: Stage 2 Hotspot Duration
    vals_b = [raw_groups[k]["_raw"]["mean_hotspot_dur"] for k in g_keys]
    bp2 = ax2.boxplot(vals_b, patch_artist=True, widths=0.46, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, c in zip(bp2["boxes"], g_cols):
        p.set_facecolor(c); p.set_alpha(0.6)
    for i, arr in enumerate(vals_b, start=1):
        ax2.scatter(np.full(len(arr), i) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax2.set_xticks([1, 2, 3, 4])
    ax2.set_xticklabels(g_labels, fontsize=8.5)
    ax2.set_ylabel("Mean Hotspot Duration (ticks)")
    ax2.set_title("B. Stage 2 (Fire-Tending): Extending Fire Lifespan")
    ax2.text(
        0.97, 0.96,
        f"Fueling enrich med: {stats_out['groups']['evolved']['metrics']['fueling_enrichment']['median']:.2f}x\n"
        f"Dur med: Evo {stats_out['groups']['evolved']['metrics']['mean_hotspot_dur']['median']:.1f}\n"
        f"vs Empty {stats_out['groups']['empty']['metrics']['mean_hotspot_dur']['median']:.1f} ticks\n"
        f"MWU p = {fmt_p(stats_out['tests']['evolved_vs_empty']['mean_hotspot_dur_mwu']['p'])}",
        transform=ax2.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["orange"], alpha=0.94),
    )

    # Panel C: Stage 3 Zero-Lightning Creature Ignitions
    vals_c = [raw_groups[k]["_raw"]["zero_lightning_ignitions_sustained"] for k in g_keys]
    bp3 = ax3.boxplot(vals_c, patch_artist=True, widths=0.46, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, c in zip(bp3["boxes"], g_cols):
        p.set_facecolor(c); p.set_alpha(0.6)
    for i, arr in enumerate(vals_c, start=1):
        ax3.scatter(np.full(len(arr), i) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax3.set_xticks([1, 2, 3, 4])
    ax3.set_xticklabels([
        f"Evolved\n({stats_out['groups']['evolved']['stages']['stage3_rate']*100:.0f}%)",
        f"Clueless\n({stats_out['groups']['clueless']['stages']['stage3_rate']*100:.0f}%)",
        f"No-Fire\n({stats_out['groups']['no_exothermic']['stages']['stage3_rate']*100:.0f}%)",
        f"Empty\n({stats_out['groups']['empty']['stages']['stage3_rate']*100:.0f}%)",
    ], fontsize=8.5)
    ax3.set_ylabel("Sustained Zero-Lightning Ignitions / World")
    ax3.set_title("C. Stage 3: Zero-Lightning Creature Fire-Making")
    ax3.text(
        0.97, 0.96,
        f"Total ZL Sustained Ignitions:\n"
        f"  Evolved: {int(stats_out['groups']['evolved']['metrics']['zero_lightning_ignitions_sustained']['sum'])} (med={stats_out['groups']['evolved']['metrics']['zero_lightning_ignitions_sustained']['median']:.1f})\n"
        f"  Clueless: {int(stats_out['groups']['clueless']['metrics']['zero_lightning_ignitions_sustained']['sum'])} (Fisher p={fmt_p(stats_out['tests']['evolved_vs_clueless']['stage3_fisher']['p'])})\n"
        f"  Empty: 0 (Fisher p={fmt_p(stats_out['tests']['evolved_vs_empty']['stage3_fisher']['p'])})",
        transform=ax3.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["red"], alpha=0.94),
    )

    # Panel D: Winter Survival & Softened Food Advantage
    vals_d = [raw_groups[k]["_raw"]["winter_pop_mean"] for k in g_keys[:3]]
    bp4 = ax4.boxplot(vals_d, patch_artist=True, widths=0.46, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, c in zip(bp4["boxes"], g_cols[:3]):
        p.set_facecolor(c); p.set_alpha(0.6)
    for i, arr in enumerate(vals_d, start=1):
        ax4.scatter(np.full(len(arr), i) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax4.set_xticks([1, 2, 3])
    ax4.set_xticklabels(g_labels[:3], fontsize=8.8)
    ax4.set_ylabel("Mean Winter Population (T_amb < 0.7)")
    ax4.set_title("D. Winter Survival Advantage With Exothermic Fire")
    t_nox = stats_out["tests"]["evolved_vs_no_exothermic"]
    ax4.text(
        0.97, 0.96,
        f"Winter Pop Median:\n"
        f"  Evolved: {stats_out['groups']['evolved']['metrics']['winter_pop_mean']['median']:.1f}\n"
        f"  No-Fire: {stats_out['groups']['no_exothermic']['metrics']['winter_pop_mean']['median']:.1f}\n"
        f"  MWU p = {fmt_p(t_nox['winter_pop_mean_mwu']['p'])}\n"
        f"Cooked U eaten p = {fmt_p(t_nox['total_u_eaten_mwu']['p'])}",
        transform=ax4.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["green"], alpha=0.94),
    )

    fig.suptitle("Hearth-World: Emergent Fire-Use, Tending & Zero-Lightning Fire-Making from Pure Thermodynamics", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def build_html(stats_out: dict[str, Any]) -> None:
    ens = load_json("hw_ensemble.json")
    rep = load_json("hw_replay_fire.json")
    # Compact champions list for Tab 2 "Drop Evolved Fire-Makers"
    champs = []
    if rep.get("champion_weights"):
        champs.append(rep["champion_weights"])
    for ch in ens.get("top_champions", []):
        if ch.get("weights"):
            champs.append(ch["weights"])

    payload = {
        "replay": rep,
        "champions": [[round(float(x), 4) for x in w] for w in champs[:6]],
        "scoreboard": {
            "evolved": {"n": stats_out["groups"]["evolved"]["n"], "stages": stats_out["groups"]["evolved"]["stages"], "metrics": stats_out["groups"]["evolved"]["metrics"]},
            "clueless": {"n": stats_out["groups"]["clueless"]["n"], "stages": stats_out["groups"]["clueless"]["stages"], "metrics": stats_out["groups"]["clueless"]["metrics"]},
            "no_exothermic": {"n": stats_out["groups"]["no_exothermic"]["n"], "stages": stats_out["groups"]["no_exothermic"]["stages"], "metrics": stats_out["groups"]["no_exothermic"]["metrics"]},
            "empty": {"n": stats_out["groups"]["empty"]["n"], "stages": stats_out["groups"]["empty"]["stages"], "metrics": stats_out["groups"]["empty"]["metrics"]},
        },
    }
    json_str = json.dumps(payload, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("/*__HW_DATA__*/ null", json_str, 1)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hearth-World Live — Watch Blobs Invent Fire!</title>
<style>
  :root {
    --cream: #FAF7F0;
    --white: #FFFFFF;
    --ink: #1C1917;
    --muted: #57534E;
    --thermal: #0D1117;
    --fire: #EA580C;
    --amber-soft: #FEF3C7;
    --green-dark: #047857;
    --blue: #2563EB;
    --purple: #7C3AED;
    --shadow: 4px 4px 0 #1C1917;
    --radius: 16px;
    --sans: ui-rounded, "Nunito", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  }
  * { box-sizing: border-box; }
  html, body {
    margin: 0; padding: 0;
    background: var(--cream); color: var(--ink);
    font-family: var(--sans); line-height: 1.45;
    overflow-x: hidden;
  }
  a:focus-visible, button:focus-visible, input:focus-visible, select:focus-visible {
    outline: 3px solid var(--purple); outline-offset: 3px;
  }
  .topbar {
    max-width: 1260px; margin: 0 auto; padding: 16px 20px 8px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }
  .brand h1 { margin: 0; font-size: clamp(1.3rem, 2.6vw, 1.9rem); letter-spacing: -0.02em; }
  .brand p { margin: 3px 0 0; color: var(--muted); font-size: 0.94rem; }
  .nav-links { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill-link {
    display: inline-flex; align-items: center; min-height: 44px; padding: 8px 14px;
    background: var(--white); color: var(--ink); text-decoration: none;
    font-weight: 700; font-size: 0.86rem;
    border: 2px solid var(--ink); border-radius: 999px; box-shadow: 3px 3px 0 var(--ink);
  }
  .tabs {
    max-width: 1260px; margin: 8px auto 0; padding: 0 20px;
    display: flex; flex-wrap: wrap; gap: 8px;
  }
  .tab-btn {
    min-height: 44px; padding: 8px 16px;
    background: var(--white); color: var(--ink);
    border: 2px solid var(--ink); border-radius: 999px;
    font-family: inherit; font-weight: 800; font-size: 0.9rem;
    cursor: pointer; box-shadow: 2px 2px 0 var(--ink);
  }
  .tab-btn.active { background: var(--ink); color: var(--cream); }
  .tab-btn:hover:not(.active) { background: var(--amber-soft); }

  main { max-width: 1260px; margin: 16px auto 40px; padding: 0 20px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--white); border: 2px solid var(--ink);
    border-radius: var(--radius); box-shadow: var(--shadow);
    padding: 18px; margin-bottom: 18px;
  }
  .grid-2 { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr); gap: 18px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; }
  @media (max-width: 920px) {
    .grid-2, .grid-4 { grid-template-columns: 1fr; }
    .topbar, .tabs, main { padding-left: 14px; padding-right: 14px; }
    .card { padding: 14px; }
  }
  .controls-bar {
    display: flex; flex-wrap: wrap; align-items: center; gap: 10px;
    margin-bottom: 14px; max-width: 100%;
  }
  .controls-bar > * { min-width: 0; }
  .scrubber-wrap {
    flex: 1 1 240px; min-width: 0; max-width: 100%;
    display: flex; align-items: center; gap: 10px;
    background: var(--cream); border: 2px solid var(--ink);
    border-radius: 12px; padding: 6px 12px; min-height: 44px;
  }
  @media (max-width: 640px) { .scrubber-wrap { flex: 1 1 100%; width: 100%; } }
  input[type="range"] {
    accent-color: var(--fire); cursor: pointer; height: 28px;
    min-width: 0; flex: 1 1 auto; width: 100%;
  }
  select {
    min-height: 44px; max-width: 100%; min-width: 0; padding: 6px 10px;
    border: 2px solid var(--ink); border-radius: 10px;
    background: var(--white); color: var(--ink);
    font-family: inherit; font-weight: 700; font-size: 0.9rem;
  }
  .btn {
    min-height: 44px; min-width: 44px; padding: 9px 14px;
    font-family: inherit; font-weight: 800; font-size: 0.88rem;
    border: 2px solid var(--ink); border-radius: 12px;
    cursor: pointer; box-shadow: 3px 3px 0 var(--ink);
    background: var(--white); color: var(--ink);
    display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  }
  .btn:hover:not(:disabled) { transform: translate(-1px, -1px); }
  .btn-fire { background: #C2410C; color: var(--white); }
  .btn-blue { background: var(--blue); color: var(--white); }
  .btn-green { background: var(--green-dark); color: var(--white); }
  .btn-purple { background: var(--purple); color: var(--white); }
  .btn-amber { background: var(--amber-soft); color: var(--ink); }

  canvas.thermal {
    display: block; width: 100%; height: auto;
    background: var(--thermal); border: 2px solid var(--ink);
    border-radius: 12px; touch-action: none;
  }
  canvas.chart {
    display: block; width: 100%; height: auto;
    background: #FFFDF8; border: 2px solid var(--ink); border-radius: 12px;
  }
  .banner {
    padding: 12px 14px; border: 2px solid var(--ink); border-radius: 12px;
    background: var(--amber-soft); font-weight: 800; margin-bottom: 14px;
  }
  .stat-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .badge {
    padding: 6px 11px; border-radius: 999px; border: 2px solid var(--ink);
    background: var(--cream); font-size: 0.84rem; font-weight: 800;
  }
  .legend { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 10px; font-size: 0.82rem; font-weight: 700; }
  .dot {
    display: inline-block; width: 11px; height: 11px; border-radius: 999px;
    border: 1.5px solid var(--ink); margin-right: 4px; vertical-align: middle;
  }
  .score-card {
    background: var(--cream); border: 2px solid var(--ink);
    border-radius: 14px; padding: 14px;
  }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>Hearth-World Live: Watch Blobs Invent Fire!</h1>
    <p>Cold winters, dry wood, golden cooked food, and self-sustaining fires — with zero hardcoded fire rules.</p>
  </div>
  <nav class="nav-links" aria-label="Companion Pages">
    <a class="pill-link" href="grid_earth_live.html">Grid-Earth Live</a>
    <a class="pill-link" href="story_mode_eli5.html">5-Year-Old Story Mode</a>
  </nav>
</header>

<nav class="tabs" role="tablist" aria-label="Hearth-World Tabs">
  <button class="tab-btn active" data-tab="t1">1. Watch Blobs Invent Fire!</button>
  <button class="tab-btn" data-tab="t2">2. Play God! Live Fire Sandbox</button>
  <button class="tab-btn" data-tab="t3">3. Did They Really Invent Fire?</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section id="t1" class="panel active">
    <div class="card">
      <div class="controls-bar">
        <button id="t1-play" class="btn btn-fire">&#9654; Play Fire Story</button>
        <button id="t1-reset" class="btn">&#8634; Restart</button>
        <label for="t1-speed" style="font-weight:800;font-size:0.88rem;">Speed:
          <select id="t1-speed">
            <option value="280">Slow</option>
            <option value="140" selected>Normal</option>
            <option value="65">Fast</option>
          </select>
        </label>
        <div class="scrubber-wrap">
          <label for="t1-scrub" style="font-weight:800;font-size:0.88rem;white-space:nowrap;">Time:</label>
          <input id="t1-scrub" type="range" min="0" max="139" value="0" aria-label="Hearth-World timeline scrubber">
          <span id="t1-frame-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1 / 140</span>
        </div>
      </div>

      <div id="t1-story" class="banner" aria-live="polite">Loading Hearth-World replay...</div>

      <div class="grid-2">
        <div>
          <canvas id="t1-canvas" class="thermal" width="576" height="576" role="img" aria-label="48 by 48 thermal map showing freezing blue winter, dry brown wood, golden softened food, glowing orange-white fires, and creatures"></canvas>
          <div class="legend">
            <span><span class="dot" style="background:#1D4ED8"></span>Freezing Winter</span>
            <span><span class="dot" style="background:#78350F"></span>Dry Fuel Wood</span>
            <span><span class="dot" style="background:#FACC15"></span>Warm Softened Food</span>
            <span><span class="dot" style="background:#FB923C"></span>Glowing Fire &amp; Comfort Halo</span>
            <span><span class="dot" style="background:#34D399"></span>Creatures (Dot = Carrying Wood)</span>
          </div>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Live Campfire &amp; Survival Pulse</h2>
          <div class="stat-row" id="t1-stats"></div>
          <div class="card" style="margin-top:14px;background:var(--cream);box-shadow:none;">
            <h3 style="margin:0 0 6px;font-size:1rem;">3 Stages of Fire Discovery</h3>
            <p style="margin:0;color:var(--muted);font-size:0.9rem;">
              <strong>Stage 1 (Halo Huddling):</strong> Blobs stay warm in the safe ring around a fire without walking into the flame.<br>
              <strong>Stage 2 (Log Tending):</strong> Blobs drop carried wood onto warm embers to keep fires burning longer.<br>
              <strong>Stage 3 (Zero-Lightning Fire-Making):</strong> After natural sparks turn OFF at tick 11,200, blobs rub dry wood until it catches fire!
            </p>
          </div>
          <div class="card" style="margin-top:12px;background:var(--cream);box-shadow:none;">
            <h3 style="margin:0 0 6px;font-size:1rem;">Fire Spark Log</h3>
            <div id="t1-log" style="font-family:var(--mono);font-size:0.8rem;max-height:150px;overflow-y:auto;"></div>
          </div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="t2" class="panel">
    <div class="card">
      <div class="controls-bar">
        <button id="t2-play" class="btn btn-fire">&#9654; Run Live</button>
        <button id="t2-ff-1" class="btn btn-blue">1x</button>
        <button id="t2-ff-5" class="btn">5x</button>
        <button id="t2-ff-20" class="btn">20x</button>
        <button id="t2-lightning" class="btn btn-amber">&#9889; Natural Lightning: ON</button>
        <button id="t2-reset" class="btn">&#127922; Reset Clueless Blobs</button>
      </div>
      <div class="controls-bar">
        <span style="font-weight:800;font-size:0.88rem;">Paint Tool:</span>
        <button class="btn btn-blue" data-tool="blizzard">&#10052;&#65039; Freezing Blizzard</button>
        <button class="btn btn-amber" data-tool="fuel">&#129717; Pile Dry Fuel</button>
        <button class="btn btn-fire" data-tool="spark">&#9889; Lightning Spark</button>
        <button class="btn btn-purple" data-tool="makers">&#128126; Drop Evolved Fire-Makers</button>
      </div>
      <div id="t2-status" class="banner" aria-live="polite">Turn Natural Lightning OFF and drop Evolved Fire-Makers onto dry fuel to watch them start campfires!</div>
      <div class="grid-2">
        <div>
          <canvas id="t2-canvas" class="thermal" width="576" height="576" role="img" aria-label="Interactive 48 by 48 live thermal physics sandbox"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Live Thermal Physics Counters</h2>
          <p style="margin:0 0 10px;color:var(--muted);font-size:0.9rem;">Running the exact same 48&times;48 heat diffusion, fuel burning, food softening, and 338-weight creature brains live in your browser.</p>
          <div class="stat-row" id="t2-stats"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="t3" class="panel">
    <div class="card">
      <div id="t3-banner" class="banner" aria-live="polite">Comparing 40 Evolved Worlds against Empty, Clueless, and No-Fire-Physics control worlds!</div>
      <div class="grid-2">
        <div>
          <h2 style="margin:0 0 8px;">Zero-Lightning Fire-Making &amp; Winter Survival</h2>
          <canvas id="t3-chart" class="chart" width="560" height="350" role="img" aria-label="Four-group scoreboard comparing Evolved worlds vs Clueless, No-Fire-Physics, and Empty worlds"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">4-Group Plain-English Scoreboard</h2>
          <div id="t3-cards" class="grid-4" style="grid-template-columns:repeat(2,minmax(0,1fr));"></div>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const HW_DATA = /*__HW_DATA__*/ null;

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "t3") drawTab3();
  });
});

function tempColor(t, f, u) {
  // Thermal palette: cold blue -> dark soil/wood -> warm gold food -> orange/white fire
  if (t >= 3.4) {
    const k = Math.min(1, (t - 3.4) / 4.5);
    return `rgb(${235 + Math.round(20*k)},${95 + Math.round(145*k)},${20 + Math.round(180*k)})`;
  }
  if (t >= 1.2) {
    const k = Math.min(1, (t - 1.2) / 2.2);
    return `rgb(${40 + Math.round(170*k)},${32 + Math.round(65*k)},${28 - Math.round(12*k)})`;
  }
  const cold = Math.max(0, 1.0 - t);
  const r = Math.round(16 + Math.min(85, f * 9) + Math.min(90, u * 18));
  const g = Math.round(22 + Math.min(40, f * 4) + Math.min(115, u * 22) + cold * 18);
  const b = Math.round(26 + cold * 75);
  return `rgb(${Math.min(255,r)},${Math.min(255,g)},${Math.min(255,b)})`;
}

// ================= TAB 1: REPLAY =================
let t1Idx = 0, t1Timer = null;
function drawTab1(idx) {
  if (!HW_DATA || !HW_DATA.replay) return;
  const rp = HW_DATA.replay, frames = rp.frames || [];
  t1Idx = Math.max(0, Math.min(frames.length - 1, idx));
  document.getElementById("t1-scrub").max = Math.max(0, frames.length - 1);
  document.getElementById("t1-scrub").value = t1Idx;
  document.getElementById("t1-frame-lbl").textContent = `${t1Idx + 1} / ${frames.length}`;
  const f = frames[t1Idx];

  const cv = document.getElementById("t1-canvas"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#0D1117"; ctx.fillRect(0, 0, cv.width, cv.height);
  const t24 = f.t_24 || [], f24 = f.f_24 || [], u24 = f.u_24 || [];
  const tw = cv.width / 24, th = cv.height / 24;
  for (let i = 0; i < t24.length; i++) {
    const r = Math.floor(i / 24), c = i % 24;
    ctx.fillStyle = tempColor(t24[i] || 0, f24[i] || 0, u24[i] || 0);
    ctx.fillRect(c * tw, r * th, tw + 0.6, th + 0.6);
  }

  // Recent ignitions flash ring
  const recentIgns = (rp.ignitions || []).filter(ig => ig.tick <= f.tick && ig.tick > f.tick - 220);
  const cw = cv.width / (rp.grid_w || 48), ch = cv.height / (rp.grid_h || 48);
  recentIgns.forEach(ig => {
    const ix = (ig.x + 0.5) * cw, iy = (ig.y + 0.5) * ch;
    ctx.strokeStyle = ig.zero_lightning ? "#C084FC" : "#FACC15";
    ctx.lineWidth = 2.2;
    ctx.beginPath(); ctx.arc(ix, iy, cw * 1.8, 0, Math.PI * 2); ctx.stroke();
  });

  // Creatures: [x, y, dir, energy, carried_f, t_here, role, ignitions]
  (f.creatures || []).forEach(cr => {
    const x = (cr[0] + 0.5) * cw, y = (cr[1] + 0.5) * ch;
    const ang = [-Math.PI/2, 0, Math.PI/2, Math.PI][(cr[2] || 0) & 3];
    const rad = Math.max(3.6, Math.min(7.5, 3.0 + Math.sqrt(Math.max(0, cr[3] || 6)) * 0.6));
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.25, 0); ctx.lineTo(-rad*0.85, -rad*0.8); ctx.lineTo(-rad*0.85, rad*0.8); ctx.closePath();
    ctx.fillStyle = (cr[7] || 0) > 0 ? "#C084FC" : ((cr[5] || 0) >= 1.0 && (cr[5] || 0) <= 3.5 ? "#FBBF24" : "#34D399");
    ctx.fill();
    if ((cr[4] || 0) > 0.25) {
      ctx.fillStyle = "#78350F"; ctx.beginPath(); ctx.arc(rad*0.4, 0, 2.3, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  });

  const seasonTxt = f.t_amb_mean < 0.45 ? "Freezing Winter" : (f.t_amb_mean > 0.75 ? "Warm Summer" : "Cool Breeze");
  const eraTxt = f.zero_lightning_era ? "ZERO-LIGHTNING ERA (Sparks OFF!)" : "Natural Lightning Window";
  document.getElementById("t1-story").textContent =
    `Tick ${f.tick} (${seasonTxt} | ${eraTxt}): ${f.pop} blobs alive, ${f.active_hotspots} active fire tiles, ${f.cum_zl_ign} verified Zero-Lightning fires started by creatures!`;
  document.getElementById("t1-stats").innerHTML = `
    <span class="badge">Alive: ${f.pop}</span>
    <span class="badge" style="background:#FFEDD5">Active Fire Tiles: ${f.active_hotspots}</span>
    <span class="badge" style="background:#FEF3C7">Wood-Drop Enrichment: ${(f.fueling_enrichment||0).toFixed(2)}x</span>
    <span class="badge" style="background:#EDE9FE">Zero-Lightning Fires: ${f.cum_zl_ign}</span>
  `;
  const logIgns = (rp.ignitions || []).filter(ig => ig.tick <= f.tick).slice(-7).reverse();
  document.getElementById("t1-log").innerHTML = logIgns.length
    ? logIgns.map(ig => `[t=${ig.tick}] ${ig.zero_lightning ? "★ ZERO-LIGHTNING" : (ig.origin === "creature_work" ? "Creature Rub" : "Lightning")} @ (${ig.x},${ig.y}) lasted ${ig.sustain_ticks}t`).join("<br>")
    : "Waiting for the first sparks...";
}

document.getElementById("t1-play").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Fire Story"; }
  else {
    const ms = Number(document.getElementById("t1-speed").value);
    document.getElementById("t1-play").innerHTML = "&#9208; Pause";
    t1Timer = setInterval(() => {
      const len = (HW_DATA && HW_DATA.replay && HW_DATA.replay.frames.length) || 1;
      drawTab1((t1Idx + 1) % len);
    }, ms);
  }
});
document.getElementById("t1-reset").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Fire Story"; }
  drawTab1(0);
});
document.getElementById("t1-scrub").addEventListener("input", e => drawTab1(Number(e.target.value)));

// ================= TAB 2: PLAY GOD! LIVE FIRE SANDBOX =================
const HW = {
  G: 48, tick: 0, running: false, speed: 1, tool: "makers", lightning: true, rafId: null,
  T: new Float32Array(48*48), Tn: new Float32Array(48*48),
  F: new Float32Array(48*48), U: new Float32Array(48*48), Tamb: new Float32Array(48*48),
  occ: new Int32Array(48*48), creatures: [], zlFires: 0,
};
const HN_IN = 14, HN_HID = 10, HN_OUT = 8;
const HW_COUNT = HN_IN*HN_HID + HN_HID*HN_HID + HN_HID + HN_HID*HN_OUT + HN_OUT; // 338
const HDX = [0, 1, 0, -1], HDY = [-1, 0, 1, 0];

function hwRandN() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random(); while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(6.283185307179586 * v);
}
function hwMakeCr(x, y, weights, energy) {
  const w = new Float32Array(HW_COUNT);
  if (weights && weights.length) for (let i = 0; i < Math.min(w.length, weights.length); i++) w[i] = weights[i];
  else for (let i = 0; i < w.length; i++) w[i] = hwRandN() * 0.35;
  return { x: (x+48)%48, y: (y+48)%48, dir: Math.floor(Math.random()*4), energy: energy ?? 12.0, carried: 0, lastDelta: 0, h: new Float32Array(HN_HID), w, alive: true, maker: !!(weights && weights.length) };
}
function hwReset() {
  HW.tick = 0; HW.zlFires = 0; HW.U.fill(0); HW.occ.fill(-1); HW.creatures = [];
  for (let y = 0; y < 48; y++) for (let x = 0; x < 48; x++) {
    const k = y*48+x; HW.T[k] = 0.9; HW.F[k] = 1.6 + Math.random()*0.4;
  }
  let att = 0;
  while (HW.creatures.length < 140 && att < 1500) {
    att++;
    const x = Math.floor(Math.random()*48), y = Math.floor(Math.random()*48), k = y*48+x;
    if (HW.occ[k] < 0) { HW.occ[k] = HW.creatures.length; HW.creatures.push(hwMakeCr(x, y, null, 12.0)); }
  }
  hwDraw();
}
function hwStepOne() {
  const G = 48, t = HW.tick;
  const season = 0.5 + 0.5 * Math.cos(6.283185307179586 * t / 1000.0);
  for (let y = 0; y < G; y++) {
    const band = 0.12 * Math.sin(6.283185307179586 * (y / G + 0.00015 * t));
    const val = Math.max(0.0, Math.min(1.15, 0.95 * season + band));
    for (let x = 0; x < G; x++) HW.Tamb[y*G+x] = val;
  }
  if (HW.lightning && Math.random() < 0.020) {
    const x = Math.floor(Math.random()*G), y = Math.floor(Math.random()*G), k = y*G+x;
    if (HW.F[k] >= 1.2 && HW.T[k] < 3.4) HW.T[k] = 4.2;
  }

  const babies = [], inp = new Float32Array(14), hn = new Float32Array(10);
  for (let ci = 0; ci < HW.creatures.length; ci++) {
    const cr = HW.creatures[ci]; if (!cr.alive) continue;
    const x = cr.x, y = cr.y, d = cr.dir, dl = (d+3)&3, dr = (d+1)&3;
    const fx = (x+HDX[d]+G)%G, fy = (y+HDY[d]+G)%G;
    const lx = (x+HDX[dl]+G)%G, ly = (y+HDY[dl]+G)%G;
    const rx = (x+HDX[dr]+G)%G, ry = (y+HDY[dr]+G)%G;
    const ch = y*G+x, cf = fy*G+fx, cl = ly*G+lx, cr_t = ry*G+rx;
    let ncnt = 0;
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      if ((dx||dy) && HW.occ[((y+dy+G)%G)*G+((x+dx+G)%G)] >= 0) ncnt++;
    }
    const th = HW.T[ch], tf = HW.T[cf], tamb = HW.Tamb[ch];
    inp[0]=cr.energy/24.0; inp[1]=cr.carried/3.0; inp[2]=th/5.0; inp[3]=tf/5.0;
    inp[4]=(HW.T[cl]-HW.T[cr_t])/3.0; inp[5]=HW.F[ch]/10.0; inp[6]=HW.F[cf]/10.0;
    inp[7]=HW.U[ch]/10.0; inp[8]=HW.U[cf]/10.0; inp[9]=HW.occ[cf]>=0?1.0:0.0;
    inp[10]=ncnt/8.0; inp[11]=tamb; inp[12]=Math.max(-1,Math.min(1,cr.lastDelta));
    inp[13]=th>4.5?1.0:(th<1.0?-(1.0-th):0.0);

    const w = cr.w;
    for (let j = 0; j < 10; j++) {
      let s = w[140+100+j];
      for (let i = 0; i < 14; i++) s += w[i*10+j]*inp[i];
      for (let k = 0; k < 10; k++) s += w[140+k*10+j]*cr.h[k];
      hn[j] = Math.tanh(s);
    }
    cr.h.set(hn);
    let act = 0, bestV = -1e18;
    for (let a = 0; a < 8; a++) {
      let s = w[250+80+a];
      for (let j = 0; j < 10; j++) s += w[250+j*8+a]*hn[j];
      if (s > bestV) { bestV = s; act = a; }
    }

    const eStart = cr.energy;
    let drain = 0.008;
    if (th < 1.0) drain += 0.032*(1.0-th); else if (th > 4.5) drain += 0.55*(th-4.5);
    cr.energy -= drain;

    if (act === 1) { cr.energy -= 0.03; if (HW.occ[cf] < 0) { HW.occ[ch]=-1; cr.x=fx; cr.y=fy; HW.occ[cf]=ci; } }
    else if (act === 2) { cr.energy -= 0.015; cr.dir = dl; }
    else if (act === 3) { cr.energy -= 0.015; cr.dir = dr; }
    else if (act === 4) {
      if (HW.U[ch] > 0.05) { const tk = Math.min(2.0, HW.U[ch]); HW.U[ch] -= tk; cr.energy += 0.90*tk; }
      else if (HW.F[ch] > 0.05) { const tk = Math.min(2.0, HW.F[ch]); HW.F[ch] -= tk; cr.energy += 0.22*tk; }
    } else if (act === 5) {
      cr.energy -= 0.015;
      if (HW.F[ch] > 0.05 && cr.carried < 3.0) { const tk = Math.min(1.0, HW.F[ch], 3.0-cr.carried); HW.F[ch]-=tk; cr.carried+=tk; }
    } else if (act === 6) {
      cr.energy -= 0.01;
      if (cr.carried > 0.05 && HW.F[cf] < 20.0) { const drp = Math.min(1.5, cr.carried, 20.0-HW.F[cf]); cr.carried-=drp; HW.F[cf]+=drp; }
    } else if (act === 7 && cr.energy >= 0.70) {
      cr.energy -= 0.70;
      const fci = HW.occ[cf];
      if (fci >= 0 && HW.creatures[fci].energy > 0) {
        const vic = HW.creatures[fci], st = Math.min(4.0, 0.45*vic.energy);
        vic.energy -= st; cr.energy += 0.90*st;
      } else if (HW.F[cf] >= 1.5) {
        const tb = HW.T[cf]; HW.T[cf] += 1.24;
        if (tb < 3.4 && HW.T[cf] >= 3.4 && !HW.lightning) HW.zlFires++;
      }
    }
    cr.lastDelta = cr.energy - eStart;
    if (cr.energy >= 24.0 && HW.creatures.length + babies.length < 700) {
      for (let k = 0; k < 4; k++) {
        const nx=(cr.x+HDX[k]+G)%G, ny=(cr.y+HDY[k]+G)%G, ni=ny*G+nx;
        if (HW.occ[ni] < 0) {
          const half = 0.5*(cr.energy - 0.5); cr.energy = half;
          const cw = new Float32Array(cr.w);
          for (let wi = 0; wi < cw.length; wi++) if (Math.random() < 0.12) cw[wi] += hwRandN()*0.12;
          babies.push({ cr: hwMakeCr(nx, ny, cw, half), ni }); break;
        }
      }
    }
  }

  for (let i = 0; i < HW.creatures.length; i++) {
    const cr = HW.creatures[i];
    if (cr.energy <= 0) { cr.alive = false; HW.F[cr.y*G+cr.x] = Math.min(20.0, HW.F[cr.y*G+cr.x] + cr.carried + 0.25); }
  }
  HW.creatures = HW.creatures.filter(c => c.alive);
  babies.forEach(b => HW.creatures.push(b.cr));
  HW.occ.fill(-1);
  HW.creatures.forEach((c, idx) => { HW.occ[c.y*G+c.x] = idx; });

  for (let i = 0; i < G*G; i++) {
    if (HW.F[i] > 0 && HW.T[i] >= 3.4) {
      const ramp = Math.max(0.55, Math.min(1.0, 0.55 + 0.45*((HW.T[i]-3.4)/1.5)));
      const rox = Math.min(HW.F[i], 0.11*Math.min(HW.F[i], 1.0)*ramp);
      HW.F[i] -= rox; HW.T[i] += 16.0*rox;
    }
    if (HW.T[i] >= 1.0 && HW.T[i] <= 5.5 && HW.F[i] > 0 && HW.U[i] < 20.0) {
      const du = Math.min(HW.F[i], 20.0-HW.U[i], 0.09*Math.exp(-1.5/HW.T[i])*HW.F[i]);
      HW.F[i] -= du; HW.U[i] += du;
    } else if (HW.T[i] > 5.5 && HW.U[i] > 0) HW.U[i] = Math.max(0, HW.U[i]-0.15);
    if (HW.Tamb[i] > 0.15 && HW.F[i] < 2.05) HW.F[i] = Math.min(2.05, HW.F[i] + 0.25*(HW.Tamb[i]-0.15)*(1.0-HW.F[i]/2.05));
  }
  for (let y = 0; y < G; y++) {
    const ym = y===0?G-1:y-1, yp = y===G-1?0:y+1;
    for (let x = 0; x < G; x++) {
      const xm = x===0?G-1:x-1, xp = x===G-1?0:x+1, i = y*G+x;
      const avg = (HW.T[ym*G+xm]+HW.T[ym*G+x]+HW.T[ym*G+xp]+HW.T[y*G+xm]+HW.T[y*G+xp]+HW.T[yp*G+xm]+HW.T[yp*G+x]+HW.T[yp*G+xp])*0.125;
      HW.Tn[i] = Math.max(0, HW.T[i] + 0.15*(avg - HW.T[i]) - 0.085*(HW.T[i] - HW.Tamb[i]));
    }
  }
  HW.T.set(HW.Tn);
  HW.tick++;
}

function hwDraw() {
  const cv = document.getElementById("t2-canvas"); if (!cv) return;
  const ctx = cv.getContext("2d"), G = 48, cw = cv.width/G, ch = cv.height/G;
  let hotTiles = 0;
  for (let i = 0; i < G*G; i++) {
    const r = Math.floor(i/G), c = i%G;
    if (HW.T[i] >= 3.4) hotTiles++;
    ctx.fillStyle = tempColor(HW.T[i], HW.F[i], HW.U[i]);
    ctx.fillRect(c*cw, r*ch, cw+0.5, ch+0.5);
  }
  HW.creatures.forEach(cr => {
    const x=(cr.x+0.5)*cw, y=(cr.y+0.5)*ch, ang=[-Math.PI/2,0,Math.PI/2,Math.PI][cr.dir&3];
    const rad = Math.max(3.6, Math.min(7.5, 3.0 + Math.sqrt(Math.max(0, cr.energy))*0.6));
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.25,0); ctx.lineTo(-rad*0.85,-rad*0.8); ctx.lineTo(-rad*0.85,rad*0.8); ctx.closePath();
    ctx.fillStyle = cr.maker ? "#C084FC" : "#34D399"; ctx.fill();
    if (cr.carried > 0.25) { ctx.fillStyle="#78350F"; ctx.beginPath(); ctx.arc(rad*0.4,0,2.3,0,Math.PI*2); ctx.fill(); }
    ctx.restore();
  });
  document.getElementById("t2-stats").innerHTML = `
    <span class="badge">Tick: ${HW.tick}</span>
    <span class="badge">Alive: ${HW.creatures.length}</span>
    <span class="badge" style="background:#FFEDD5">Active Fires: ${hotTiles}</span>
    <span class="badge" style="background:#EDE9FE">No-Lightning Fires: ${HW.zlFires}</span>
  `;
}

function hwPaint(clientX, clientY) {
  const cv = document.getElementById("t2-canvas"), rect = cv.getBoundingClientRect(), G = 48;
  const gx = Math.floor(((clientX - rect.left)/rect.width)*G), gy = Math.floor(((clientY - rect.top)/rect.height)*G);
  if (HW.tool === "makers") {
    const list = (HW_DATA && HW_DATA.champions) || [];
    const w = list.length ? list[Math.floor(Math.random()*list.length)] : null;
    for (let k = 0; k < 5; k++) {
      const ax = (gx + Math.floor(Math.random()*5-2) + G)%G, ay = (gy + Math.floor(Math.random()*5-2) + G)%G, ak = ay*G+ax;
      if (HW.occ[ak] < 0) { HW.occ[ak] = HW.creatures.length; HW.creatures.push(hwMakeCr(ax, ay, w, 16.0)); }
    }
    document.getElementById("t2-status").textContent = `Dropped 5 Evolved Fire-Makers at (${gx}, ${gy})!`;
  } else {
    for (let dy = -3; dy <= 3; dy++) for (let dx = -3; dx <= 3; dx++) {
      if (dx*dx + dy*dy > 10) continue;
      const k = ((gy+dy+G)%G)*G + ((gx+dx+G)%G);
      if (HW.tool === "blizzard") HW.T[k] = 0.0;
      else if (HW.tool === "fuel") HW.F[k] = Math.min(20.0, HW.F[k] + 3.0);
      else if (HW.tool === "spark" && dx*dx + dy*dy <= 1) { HW.F[k] = Math.max(HW.F[k], 2.5); HW.T[k] = 4.6; }
    }
    const msgs = { blizzard: "Freezing Blizzard!", fuel: "Piled Dry Fuel!", spark: "Lightning Spark!" };
    document.getElementById("t2-status").textContent = `${msgs[HW.tool]} at (${gx}, ${gy})`;
  }
  hwDraw();
}
function hwLoop() {
  if (!HW.running) return;
  for (let s = 0; s < HW.speed; s++) hwStepOne();
  hwDraw();
  HW.rafId = requestAnimationFrame(hwLoop);
}
document.getElementById("t2-play").addEventListener("click", () => {
  HW.running = !HW.running;
  document.getElementById("t2-play").innerHTML = HW.running ? "&#9208; Pause" : "&#9654; Run Live";
  if (HW.running) hwLoop();
});
[["t2-ff-1",1],["t2-ff-5",5],["t2-ff-20",20]].forEach(([id, sp]) => {
  document.getElementById(id).addEventListener("click", () => {
    HW.speed = sp;
    ["t2-ff-1","t2-ff-5","t2-ff-20"].forEach(k => document.getElementById(k).className = k === id ? "btn btn-blue" : "btn");
  });
});
document.getElementById("t2-lightning").addEventListener("click", e => {
  HW.lightning = !HW.lightning;
  e.currentTarget.innerHTML = HW.lightning ? "&#9889; Natural Lightning: ON" : "&#9889; Natural Lightning: OFF";
  e.currentTarget.className = HW.lightning ? "btn btn-amber" : "btn btn-purple";
});
document.getElementById("t2-reset").addEventListener("click", hwReset);
document.querySelectorAll("[data-tool]").forEach(b => b.addEventListener("click", () => { HW.tool = b.dataset.tool; }));
let hwPainting = false;
const t2cv = document.getElementById("t2-canvas");
t2cv.addEventListener("pointerdown", e => { hwPainting = true; hwPaint(e.clientX, e.clientY); });
t2cv.addEventListener("pointermove", e => { if (hwPainting && HW.tool !== "makers") hwPaint(e.clientX, e.clientY); });
window.addEventListener("pointerup", () => { hwPainting = false; });

// ================= TAB 3: 4-GROUP SCOREBOARD =================
function drawTab3() {
  if (!HW_DATA || !HW_DATA.scoreboard) return;
  const sb = HW_DATA.scoreboard;
  const gs = [
    ["Evolved (40)", sb.evolved, "#C2410C"],
    ["Clueless (20)", sb.clueless, "#2563EB"],
    ["No-Fire Physics (20)", sb.no_exothermic, "#6B7280"],
    ["Empty (20)", sb.empty, "#334155"],
  ];
  const cv = document.getElementById("t3-chart"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8"; ctx.fillRect(0, 0, cv.width, cv.height);
  const pad = { l: 50, r: 20, t: 30, b: 50 }, baseY = cv.height - pad.b, maxH = cv.height - pad.t - pad.b;
  ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(pad.l, pad.t); ctx.lineTo(pad.l, baseY); ctx.lineTo(cv.width - pad.r, baseY); ctx.stroke();

  gs.forEach(([lbl, g, col], i) => {
    const rate = (g.stages.stage3_rate || 0) * 100;
    const x = pad.l + 32 + i * 124, h = (rate / 100) * maxH;
    ctx.fillStyle = col; ctx.fillRect(x, baseY - h, 68, h); ctx.strokeRect(x, baseY - h, 68, h);
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(`${rate.toFixed(0)}%`, x + 34, baseY - h - 8);
    ctx.fillText(lbl.split(" ")[0], x + 34, baseY + 18);
  });
  ctx.textAlign = "left";
  ctx.fillText("% of Worlds Inventing Zero-Lightning Fire (Stage 3)", pad.l + 6, 20);

  document.getElementById("t3-cards").innerHTML = gs.map(([lbl, g]) => `
    <div class="score-card">
      <strong>${lbl}</strong>
      <div style="font-size:0.86rem;margin-top:6px;">
        Halo Huddling: <strong>${(g.stages.stage1_rate*100).toFixed(0)}%</strong><br>
        Log Tending: <strong>${(g.stages.stage2_rate*100).toFixed(0)}%</strong><br>
        No-Lightning Fire: <strong>${(g.stages.stage3_rate*100).toFixed(0)}%</strong><br>
        Total ZL Fires: <strong>${Math.round(g.metrics.zero_lightning_ignitions_sustained.sum)}</strong><br>
        Winter Pop Med: <strong>${g.metrics.winter_pop_mean.median.toFixed(0)}</strong>
      </div>
    </div>
  `).join("");
}

window.addEventListener("DOMContentLoaded", () => {
  hwReset();
  if (HW_DATA) { drawTab1(0); drawTab3(); }
});
</script>
</body>
</html>
"""


def main() -> None:
    stats_out, raw_groups = analyze_all()
    OUT_STATS.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_STATS, "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)
    print(f"Wrote {OUT_STATS}")

    plot_fire_emergence(stats_out, raw_groups)
    print(f"Generated {OUT_FIG}")

    build_html(stats_out)


if __name__ == "__main__":
    main()
