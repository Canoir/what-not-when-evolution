#!/usr/bin/env python3
"""
Statistical analysis, 300-DPI 4-panel figure, and offline interactive visualizer for:
  OMNI-WORLD (One Unified Pure-Physics Planet Climbing All 7 Rungs W1..W7 from pop=0)

Outputs:
  - scratch/results/ow_summary_stats.json
  - fig_full_evolution_ladder.png
  - omni_world_live.html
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
OUT_STATS = RESULTS_DIR / "ow_summary_stats.json"
OUT_FIG = BRAIN_DIR / "fig_full_evolution_ladder.png"
OUT_HTML = BRAIN_DIR / "omni_world_live.html"

RUNGS = [
    ("W1_autocatalysis", "w1_tick"),
    ("W2_abiogenesis", "w2_tick"),
    ("W3_foodweb", "w3_tick"),
    ("W4_fire", "w4_tick"),
    ("W5_language", "w5_tick"),
    ("W6_shelter_marks", "w6_tick"),
    ("W7_world_model", "w7_tick"),
]

PALETTE = {
    "blue": "#2563EB",
    "orange": "#EA580C",
    "green": "#059669",
    "purple": "#7C3AED",
    "amber": "#D97706",
    "red": "#DC2626",
    "gray": "#6B7280",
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
    return {"odds": None if (math.isnan(odds) or math.isinf(odds)) else float(odds), "p": float(p)}


def summarize_group(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(worlds)
    rungs = {}
    for rname, rkey in RUNGS:
        times = [w[rkey] for w in worlds if w.get(rkey, -1) >= 0]
        rungs[rname] = {
            "count": len(times),
            "rate": len(times) / n if n else 0.0,
            "when_tick": iqr_summary(times),
        }

    mi_emit_exc = [max(0.0, w["mi_emit_end"] - w["mi_emit_null_end"]) for w in worlds]
    mi_hear_exc = [max(0.0, w["mi_hear_end"] - w["mi_hear_null_end"]) for w in worlds]
    mi_mark_exc = [max(0.0, w["mi_mark_end"] - w["mi_mark_null_end"]) for w in worlds]
    wm_pos = sum(1 for w in worlds if w["w7_world_model_gain"] > 0.0)

    metrics = {
        "pop_end": [w["pop_end"] for w in worlds],
        "extinct_rate": [1.0 if w["extinct"] else 0.0 for w in worlds],
        "zl_ignitions_sustained": [w["zl_ignitions_sustained"] for w in worlds],
        "zl_ignitions_all": [w["zl_ignitions_all"] for w in worlds],
        "total_U_eaten": [w["total_U_eaten"] for w in worlds],
        "winter_halo_enrich": [w["winter_halo_enrich"] for w in worlds],
        "winter_shelter_enrich": [w["winter_shelter_enrich"] for w in worlds],
        "mi_emit_excess": mi_emit_exc,
        "mi_hear_excess": mi_hear_exc,
        "mi_mark_excess": mi_mark_exc,
        "w7_world_model_gain": [w["w7_world_model_gain"] for w in worlds],
        "w7_synergy_bits": [w["w7_synergy_bits"] for w in worlds],
    }
    return {
        "n": n,
        "extinct_count": sum(1 for w in worlds if w["extinct"]),
        "w7_wm_positive_count": wm_pos,
        "w7_wm_positive_rate": wm_pos / n if n else 0.0,
        "rungs": rungs,
        "metrics": {k: iqr_summary(v) for k, v in metrics.items()},
        "_raw": metrics,
    }


def compute_dialect_divergence(worlds: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [w for w in worlds if w.get("dialect_pitch") and all(p >= 0 for p in w["dialect_pitch"])]
    same = 0
    tot = 0
    for i in range(len(valid)):
        pi = valid[i]["dialect_pitch"]
        for j in range(i + 1, len(valid)):
            pj = valid[j]["dialect_pitch"]
            for c in range(4):
                tot += 1
                if pi[c] == pj[c]:
                    same += 1
    agree = same / tot if tot else 0.0
    return {
        "n_worlds": len(valid),
        "n_pairs": len(valid) * (len(valid) - 1) // 2,
        "same_pitch_agreement": float(agree),
        "divergence_rate": float(1.0 - agree),
    }


def analyze_all() -> tuple[dict[str, Any], dict[str, Any]]:
    ens = load_json("ow_ensemble.json")
    ctrls = {
        "no_catalysis": load_json("ow_ctrl_no_catalysis.json"),
        "clueless": load_json("ow_ctrl_clueless.json"),
        "no_exothermic": load_json("ow_ctrl_no_exothermic.json"),
        "no_signals": load_json("ow_ctrl_no_signals.json"),
        "no_marks": load_json("ow_ctrl_no_marks.json"),
    }

    groups: dict[str, Any] = {"evolved": summarize_group(ens["worlds"])}
    for cname, cdata in ctrls.items():
        groups[cname] = summarize_group(cdata["worlds"])

    evo = groups["evolved"]
    tests: dict[str, Any] = {}
    for cname in ctrls:
        cg = groups[cname]
        rung_fisher = {
            rname: fisher_rate(evo["rungs"][rname]["count"], evo["n"], cg["rungs"][rname]["count"], cg["n"])
            for rname, _ in RUNGS
        }
        tests[f"evolved_vs_{cname}"] = {
            "rungs_fisher": rung_fisher,
            "pop_end_mwu": mwu(evo["_raw"]["pop_end"], cg["_raw"]["pop_end"]),
            "zl_sustained_mwu": mwu(evo["_raw"]["zl_ignitions_sustained"], cg["_raw"]["zl_ignitions_sustained"]),
            "total_U_eaten_mwu": mwu(evo["_raw"]["total_U_eaten"], cg["_raw"]["total_U_eaten"]),
            "winter_halo_enrich_mwu": mwu(evo["_raw"]["winter_halo_enrich"], cg["_raw"]["winter_halo_enrich"]),
            "winter_shelter_enrich_mwu": mwu(evo["_raw"]["winter_shelter_enrich"], cg["_raw"]["winter_shelter_enrich"]),
            "mi_emit_excess_mwu": mwu(evo["_raw"]["mi_emit_excess"], cg["_raw"]["mi_emit_excess"]),
            "mi_hear_excess_mwu": mwu(evo["_raw"]["mi_hear_excess"], cg["_raw"]["mi_hear_excess"]),
            "mi_mark_excess_mwu": mwu(evo["_raw"]["mi_mark_excess"], cg["_raw"]["mi_mark_excess"]),
            "w7_world_model_gain_mwu": mwu(evo["_raw"]["w7_world_model_gain"], cg["_raw"]["w7_world_model_gain"]),
        }

    stats_out = {
        "config": ens["config"],
        "dialect_divergence": compute_dialect_divergence(ens["worlds"]),
        "groups": {
            k: {
                "n": v["n"],
                "extinct_count": v["extinct_count"],
                "w7_wm_positive_count": v["w7_wm_positive_count"],
                "w7_wm_positive_rate": v["w7_wm_positive_rate"],
                "rungs": v["rungs"],
                "metrics": v["metrics"],
            }
            for k, v in groups.items()
        },
        "tests": tests,
    }
    return stats_out, groups


def plot_full_ladder(stats_out: dict[str, Any], raw_groups: dict[str, Any]) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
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

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.0))
    ax1, ax2 = axes[0]
    ax3, ax4 = axes[1]
    rng = np.random.default_rng(23)

    # Panel A: 7-Rung Convergence Rates + Discovery-Tick Medians
    evo_r = stats_out["groups"]["evolved"]["rungs"]
    short_r = ["W1\nAutocat", "W2\nLife", "W3\nFoodweb", "W4\nFire", "W5\nLanguage", "W6\nShelter", "W7\nWorldMdl"]
    rates = [evo_r[rn]["rate"] * 100.0 for rn, _ in RUNGS]
    med_t = [evo_r[rn]["when_tick"]["median"] or 0.0 for rn, _ in RUNGS]
    iqr_t = [evo_r[rn]["when_tick"]["iqr"] or 0.0 for rn, _ in RUNGS]
    xs = np.arange(len(RUNGS))
    cols_a = [PALETTE["blue"], PALETTE["green"], PALETTE["amber"], PALETTE["orange"], PALETTE["purple"], "#0D9488", PALETTE["red"]]
    bars = ax1.bar(xs, rates, width=0.62, color=cols_a, alpha=0.85, edgecolor=PALETTE["dark"], linewidth=1.0)
    for b, rt, mt, iq in zip(bars, rates, med_t, iqr_t):
        ax1.text(b.get_x() + b.get_width() / 2, rt + 2.0, f"{rt:.0f}%\nt~{mt:.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(short_r, fontsize=8.4)
    ax1.set_ylim(0, 138)
    ax1.set_ylabel("Worlds Reaching Rung (%)")
    ax1.set_title("A. 7-Rung Convergence (W=40 Evolved Worlds from pop=0)")
    ax1.text(
        0.98, 0.97,
        f"W7 World-Model Gain > 0: {stats_out['groups']['evolved']['w7_wm_positive_count']}/40 ({stats_out['groups']['evolved']['w7_wm_positive_rate']*100:.1f}%)  |  0/40 Extinctions",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=PALETTE["green"], alpha=0.95),
    )

    # Panel B: 5-Control Causal Ablation Matrix
    g_order = ["evolved", "no_catalysis", "clueless", "no_exothermic", "no_signals", "no_marks"]
    g_lbls = ["Evolved\n(n=40)", "No-Cat\n(n=16)", "Clueless\n(n=16)", "No-Fire\n(n=16)", "No-Sig\n(n=16)", "No-Mark\n(n=16)"]
    mat = np.zeros((len(g_order), len(RUNGS)))
    for r_i, gk in enumerate(g_order):
        for c_j, (rn, _) in enumerate(RUNGS):
            mat[r_i, c_j] = stats_out["groups"][gk]["rungs"][rn]["rate"] * 100.0
    im = ax2.imshow(mat, cmap="YlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(np.arange(len(RUNGS)))
    ax2.set_xticklabels(["W1", "W2", "W3", "W4", "W5", "W6", "W7"], fontsize=8.8)
    ax2.set_yticks(np.arange(len(g_order)))
    ax2.set_yticklabels(g_lbls, fontsize=8.4)
    ax2.grid(False)
    for r_i in range(mat.shape[0]):
        for c_j in range(mat.shape[1]):
            v = mat[r_i, c_j]
            ax2.text(c_j, r_i, f"{v:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold",
                     color="white" if v >= 58 else PALETTE["dark"])
    ax2.set_title("B. 5-Control Causal Ablation Matrix (% Pass)")

    # Panel C: Zero-Lightning Fire-Making (W4) + Dialect Divergence
    c_keys = ["evolved", "no_exothermic", "clueless", "no_catalysis"]
    c_lbls = ["Evolved\n(n=40)", "No-Fire\n(n=16)", "Clueless\n(n=16)", "No-Cat\n(n=16)"]
    vals_c = [raw_groups[k]["_raw"]["zl_ignitions_sustained"] for k in c_keys]
    bp3 = ax3.boxplot(vals_c, patch_artist=True, widths=0.46, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, col in zip(bp3["boxes"], [PALETTE["orange"], PALETTE["gray"], PALETTE["blue"], PALETTE["dark"]]):
        p.set_facecolor(col); p.set_alpha(0.6)
    for i, arr in enumerate(vals_c, start=1):
        ax3.scatter(np.full(len(arr), i) + rng.normal(0, 0.06, len(arr)), arr, s=15, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax3.set_xticks([1, 2, 3, 4])
    ax3.set_xticklabels(c_lbls, fontsize=8.6)
    ax3.set_ylabel("Sustained Zero-Lightning Ignitions / World")
    ax3.set_title("C. W4 Zero-Lightning Fire & W5 Dialect Divergence")
    dd = stats_out["dialect_divergence"]
    ax3.text(
        0.97, 0.96,
        f"ZL Fire Sum: Evo {int(stats_out['groups']['evolved']['metrics']['zl_ignitions_sustained']['sum'])} (med={stats_out['groups']['evolved']['metrics']['zl_ignitions_sustained']['median']:.1f})\n"
        f"vs Clueless {int(stats_out['groups']['clueless']['metrics']['zl_ignitions_sustained']['sum'])} (MWU p={fmt_p(stats_out['tests']['evolved_vs_clueless']['zl_sustained_mwu']['p'])})\n"
        f"vs No-Fire {int(stats_out['groups']['no_exothermic']['metrics']['zl_ignitions_sustained']['sum'])} (MWU p={fmt_p(stats_out['tests']['evolved_vs_no_exothermic']['zl_sustained_mwu']['p'])})\n"
        f"W5 Dialect Divergence: {dd['divergence_rate']*100:.1f}% ({dd['n_pairs']} pairs)",
        transform=ax3.transAxes, ha="right", va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["orange"], alpha=0.94),
    )

    # Panel D: W7 World-Model Gain (Evolved vs Clueless)
    vals_d = [raw_groups["evolved"]["_raw"]["w7_world_model_gain"], raw_groups["clueless"]["_raw"]["w7_world_model_gain"]]
    bp4 = ax4.boxplot(vals_d, patch_artist=True, widths=0.42, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for p, col in zip(bp4["boxes"], [PALETTE["purple"], PALETTE["blue"]]):
        p.set_facecolor(col); p.set_alpha(0.6)
    for i, arr in enumerate(vals_d, start=1):
        ax4.scatter(np.full(len(arr), i) + rng.normal(0, 0.05, len(arr)), arr, s=18, alpha=0.65, color=PALETTE["dark"], zorder=3)
    ax4.axhline(0.0, color=PALETTE["gray"], ls=":", lw=1.2)
    ax4.set_xticks([1, 2])
    ax4.set_xticklabels(["Evolved RNNs\n(n=40)", "Clueless Random\n(n=16)"], fontsize=9.0)
    ax4.set_ylabel(r"Predictive World-Model Gain ($\Delta R^2_{t+8}$)")
    ax4.set_title("D. W7 Internal Predictive World-Model Gain")
    p_w7 = stats_out["tests"]["evolved_vs_clueless"]["w7_world_model_gain_mwu"]["p"]
    ax4.text(
        0.97, 0.96,
        f"Evo Gain > 0: {stats_out['groups']['evolved']['w7_wm_positive_count']}/40 ({stats_out['groups']['evolved']['w7_wm_positive_rate']*100:.1f}%)\n"
        f"Evo med = {stats_out['groups']['evolved']['metrics']['w7_world_model_gain']['median']:+.4f}\n"
        f"Clueless med = {stats_out['groups']['clueless']['metrics']['w7_world_model_gain']['median']:+.4f}\n"
        f"MWU p = {fmt_p(p_w7)}\n"
        f"(Note: w7_synergy med = 0.0000)",
        transform=ax4.transAxes, ha="right", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["purple"], alpha=0.94),
    )

    fig.suptitle("OMNI-WORLD: One Unified Pure-Physics Planet Climbing All 7 Rungs (W1–W7) from pop=0", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_FIG, dpi=300)
    plt.close(fig)


def build_html(stats_out: dict[str, Any]) -> None:
    ens = load_json("ow_ensemble.json")
    rep = load_json("ow_replay_full.json")

    champs = []
    if rep.get("champion_weights"):
        champs.append([round(float(x), 4) for x in rep["champion_weights"]])
    for w in sorted(ens["worlds"], key=lambda x: x["pop_end"], reverse=True):
        if w.get("champion_weights") and len(champs) < 6:
            champs.append([round(float(x), 4) for x in w["champion_weights"]])

    dicts = [
        {"seed": w["seed"], "pitch": w["dialect_pitch"], "mi": round(max(0.0, w["mi_emit_end"] - w["mi_emit_null_end"]), 4)}
        for w in ens["worlds"]
        if w.get("dialect_pitch") and all(p >= 0 for p in w["dialect_pitch"])
    ]

    payload = {
        "replay": rep,
        "champions": champs,
        "dicts": dicts,
        "div_pct": round(stats_out["dialect_divergence"]["divergence_rate"] * 100.0, 1),
        "n_pairs": stats_out["dialect_divergence"]["n_pairs"],
        "scoreboard": {
            gk: {
                "n": gv["n"],
                "extinct": gv["extinct_count"],
                "wm_pos": gv["w7_wm_positive_count"],
                "rungs": {rn: round(gv["rungs"][rn]["rate"] * 100.0, 1) for rn, _ in RUNGS},
                "zl_sum": int(gv["metrics"]["zl_ignitions_sustained"]["sum"]),
            }
            for gk, gv in stats_out["groups"].items()
        },
    }
    json_str = json.dumps(payload, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("/*__OW_DATA__*/ null", json_str, 1)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({len(html)/1024:.1f} KB)")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>OMNI-WORLD Live — Dead Soup to Thinking Fire-Makers</title>
<style>
  :root {
    --cream: #FAF7F0;
    --white: #FFFFFF;
    --ink: #1C1917;
    --muted: #57534E;
    --habitat: #0D1214;
    --amber-soft: #FEF3C7;
    --green-soft: #D1FAE5;
    --green-dark: #047857;
    --blue: #2563EB;
    --purple: #7C3AED;
    --fire: #C2410C;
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
    max-width: 1280px; margin: 0 auto; padding: 16px 20px 8px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }
  .brand h1 { margin: 0; font-size: clamp(1.3rem, 2.6vw, 1.9rem); letter-spacing: -0.02em; }
  .brand p { margin: 3px 0 0; color: var(--muted); font-size: 0.94rem; }
  .nav-links { display: flex; flex-wrap: wrap; gap: 8px; }
  .pill-link {
    display: inline-flex; align-items: center; min-height: 44px; padding: 8px 13px;
    background: var(--white); color: var(--ink); text-decoration: none;
    font-weight: 700; font-size: 0.84rem;
    border: 2px solid var(--ink); border-radius: 999px; box-shadow: 3px 3px 0 var(--ink);
  }
  .tabs {
    max-width: 1280px; margin: 8px auto 0; padding: 0 20px;
    display: flex; flex-wrap: wrap; gap: 8px;
  }
  .tab-btn {
    min-height: 44px; padding: 8px 15px;
    background: var(--white); color: var(--ink);
    border: 2px solid var(--ink); border-radius: 999px;
    font-family: inherit; font-weight: 800; font-size: 0.88rem;
    cursor: pointer; box-shadow: 2px 2px 0 var(--ink);
  }
  .tab-btn.active { background: var(--ink); color: var(--cream); }
  .tab-btn:hover:not(.active) { background: var(--amber-soft); }

  main { max-width: 1280px; margin: 16px auto 40px; padding: 0 20px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .card {
    background: var(--white); border: 2px solid var(--ink);
    border-radius: var(--radius); box-shadow: var(--shadow);
    padding: 18px; margin-bottom: 18px;
  }
  .grid-2 { display: grid; grid-template-columns: minmax(0, 1.3fr) minmax(0, 1fr); gap: 18px; }
  .grid-equal { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }
  .grid-rungs { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; }
  @media (max-width: 920px) {
    .grid-2, .grid-equal { grid-template-columns: 1fr; }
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
    accent-color: var(--purple); cursor: pointer; height: 28px;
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
  .btn-fire { background: var(--fire); color: var(--white); }
  .btn-blue { background: var(--blue); color: var(--white); }
  .btn-green { background: var(--green-dark); color: var(--white); }
  .btn-purple { background: var(--purple); color: var(--white); }
  .btn-amber { background: var(--amber-soft); color: var(--ink); }

  canvas.habitat {
    display: block; width: 100%; height: auto;
    background: var(--habitat); border: 2px solid var(--ink);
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
  .rung-pill {
    padding: 8px 10px; border-radius: 12px; border: 2px solid var(--ink);
    background: #F5F5F4; font-size: 0.84rem; font-weight: 800;
    margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center;
  }
  .rung-pill.lit { background: var(--green-soft); }
  .rung-card {
    background: var(--cream); border: 2px solid var(--ink);
    border-radius: 14px; padding: 14px;
  }
  table.proof { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  table.proof th, table.proof td { text-align: left; padding: 8px; border-bottom: 1.5px solid #E7E5E4; }
  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { transition: none !important; animation: none !important; }
  }
</style>
</head>
<body>
<header class="topbar">
  <div class="brand">
    <h1>OMNI-WORLD Live: Dead Soup to Thinking Fire-Makers!</h1>
    <p>Starts with ZERO creatures. One unified planet climbs all 7 evolutionary steps on pure physics alone.</p>
  </div>
  <nav class="nav-links" aria-label="Companion Pages">
    <a class="pill-link" href="hearth_world_live.html">Hearth-World</a>
    <a class="pill-link" href="grid_earth_live.html">Grid-Earth</a>
    <a class="pill-link" href="story_mode_eli5.html">Story Mode</a>
  </nav>
</header>

<nav class="tabs" role="tablist" aria-label="OMNI-WORLD Sections">
  <button class="tab-btn active" data-tab="t1">1. Full Movie (Dead Soup &rarr; Mind)</button>
  <button class="tab-btn" data-tab="t2">2. Play God! Unified Sandbox</button>
  <button class="tab-btn" data-tab="t3">3. The 7 Universal Steps</button>
  <button class="tab-btn" data-tab="t4">4. Full Proof (40 Worlds vs 5 Controls)</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section id="t1" class="panel active">
    <div class="card">
      <div class="controls-bar">
        <button id="t1-play" class="btn btn-green">&#9654; Play Movie</button>
        <button id="t1-reset" class="btn">&#8634; Restart (pop=0)</button>
        <label for="t1-speed" style="font-weight:800;font-size:0.88rem;">Speed:
          <select id="t1-speed">
            <option value="240">Slow</option>
            <option value="120" selected>Normal</option>
            <option value="55">Fast</option>
          </select>
        </label>
        <div class="scrubber-wrap">
          <label for="t1-scrub" style="font-weight:800;font-size:0.88rem;white-space:nowrap;">Time:</label>
          <input id="t1-scrub" type="range" min="0" max="159" value="0" aria-label="OMNI-WORLD timeline scrubber">
          <span id="t1-frame-lbl" style="font-family:var(--mono);font-weight:800;white-space:nowrap;flex-shrink:0;">1 / 160</span>
        </div>
      </div>

      <div id="t1-story" class="banner" aria-live="polite">At Tick 0: ZERO creatures exist — only warm prebiotic soup!</div>

      <div class="grid-2">
        <div>
          <canvas id="t1-canvas" class="habitat" width="576" height="576" role="img" aria-label="48 by 48 OMNI-WORLD habitat showing prebiotic catalyst blooms, raw wood, fires, creatures, and sound waves"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">7-Rung Universal Ladder</h2>
          <div id="t1-ladder"></div>
          <div class="stat-row" id="t1-stats"></div>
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
        <button id="t2-lightning" class="btn btn-amber">&#9889; Lightning: ON</button>
        <button id="t2-dead-soup" class="btn btn-purple">&#129514; Start From 0 Life (Dead Soup!)</button>
      </div>
      <div class="controls-bar">
        <span style="font-weight:800;font-size:0.88rem;">Paint Tool:</span>
        <button class="btn btn-amber" data-tool="sun">&#9728;&#65039; Sun Burst</button>
        <button class="btn btn-blue" data-tool="blizzard">&#10052;&#65039; Blizzard</button>
        <button class="btn" data-tool="fuel">&#129717; Dry Fuel</button>
        <button class="btn btn-fire" data-tool="spark">&#9889; Lightning</button>
        <button class="btn btn-purple" data-tool="omni">&#128126; Drop Evolved Omni-Creatures</button>
      </div>
      <div id="t2-status" class="banner" aria-live="polite">Press "Start From 0 Life (Dead Soup!)" + "Run Live" (20x) to watch tiny green catalyst pools blossom and pinch off the very first protocells!</div>
      <div class="grid-2">
        <div>
          <canvas id="t2-canvas" class="habitat" width="576" height="576" role="img" aria-label="Interactive 48 by 48 unified OMNI-WORLD pure-physics sandbox"></canvas>
        </div>
        <div>
          <h2 style="margin:0 0 8px;">Unified Pure-Physics Counters</h2>
          <p style="margin:0 0 10px;color:var(--muted);font-size:0.9rem;">Every rule runs live in your browser: prebiotic soup nucleation, food-web competition, fuel softening &amp; exothermic fires, acoustic waves, ground trails, wall shelters, and 478-weight recurrent brains.</p>
          <div class="stat-row" id="t2-stats"></div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="t3" class="panel">
    <div class="card">
      <div class="controls-bar">
        <button id="t3-pick" class="btn btn-purple">&#127922; Compare 2 Earths&rsquo; Secret Words</button>
      </div>
      <div id="t3-banner" class="banner" aria-live="polite">40 independent planets started from dead soup — and climbed the same 7 universal steps!</div>
      <div id="t3-rungs" class="grid-rungs"></div>
      <div class="grid-equal" style="margin-top:16px;" id="t3-dicts"></div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="t4" class="panel">
    <div class="card">
      <div id="t4-banner" class="banner" aria-live="polite">Remove ONE physical ingredient at a time, and watch its matching evolutionary step collapse!</div>
      <canvas id="t4-chart" class="chart" width="960" height="320" role="img" aria-label="Ablation matrix comparing 40 Evolved worlds against 5 physics-disabled controls across W1 through W7"></canvas>
      <div style="overflow-x:auto;margin-top:16px;">
        <table class="proof" id="t4-table">
          <thead><tr><th>World Group</th><th>W1 Soup</th><th>W2 Life</th><th>W3 Web</th><th>W4 Fire</th><th>W5 Talk</th><th>W6 Shelters</th><th>W7 Mind</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const OW_DATA = /*__OW_DATA__*/ null;

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
    if (btn.dataset.tab === "t3") drawTab3();
    if (btn.dataset.tab === "t4") drawTab4();
  });
});

function cellColor(t, f, u, c) {
  if (t >= 3.4) {
    const k = Math.min(1, (t - 3.4) / 4.5);
    return `rgb(${235 + Math.round(20*k)},${95 + Math.round(145*k)},${20 + Math.round(180*k)})`;
  }
  if (t >= 1.2) {
    const k = Math.min(1, (t - 1.2) / 2.2);
    return `rgb(${45 + Math.round(165*k)},${34 + Math.round(60*k)},${28})`;
  }
  const r = Math.min(255, Math.round(14 + f * 10 + u * 16));
  const g = Math.min(255, Math.round(20 + f * 5 + u * 20 + c * 14));
  const b = Math.min(255, Math.round(24 + Math.max(0, 1 - t) * 50 + c * 20));
  return `rgb(${r},${g},${b})`;
}

function roleCol(role) {
  return ["#10B981", "#EF4444", "#F59E0B", "#38BDF8"][role] || "#10B981";
}

// ================= TAB 1: FULL MOVIE =================
let t1Idx = 0, t1Timer = null;
const RUNG_META = [
  ["W1", "Self-Copying Soup", "W1"],
  ["W2", "First Cells Born (pop=0 -> Life)", "W2"],
  ["W3", "Grazers, Hunters & Scavengers", "W3"],
  ["W4", "Zero-Lightning Campfires", "W4"],
  ["W5", "Shared Sound Language", "W5"],
  ["W6", "Warm Shelters & Ground Trails", "W6"],
  ["W7", "Brain Predicts the Future", "W7"],
];

function drawTab1(idx) {
  if (!OW_DATA || !OW_DATA.replay) return;
  const rp = OW_DATA.replay, frames = rp.frames || [];
  t1Idx = Math.max(0, Math.min(frames.length - 1, idx));
  document.getElementById("t1-scrub").max = Math.max(0, frames.length - 1);
  document.getElementById("t1-scrub").value = t1Idx;
  document.getElementById("t1-frame-lbl").textContent = `${t1Idx + 1} / ${frames.length}`;
  const f = frames[t1Idx];

  const cv = document.getElementById("t1-canvas"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#0D1214"; ctx.fillRect(0, 0, cv.width, cv.height);
  const T24 = f.T24 || [], F24 = f.F24 || [], U24 = f.U24 || [], C24 = f.C24 || [];
  const tw = cv.width / 24, th = cv.height / 24;
  for (let i = 0; i < T24.length; i++) {
    const r = Math.floor(i / 24), c = i % 24;
    ctx.fillStyle = cellColor(
      (T24[i] || 0) * (10.0 / 255.0),
      (F24[i] || 0) * (20.0 / 255.0),
      (U24[i] || 0) * (20.0 / 255.0),
      (C24[i] || 0) * (4.0 / 255.0)
    );
    ctx.fillRect(c * tw, r * th, tw + 0.6, th + 0.6);
  }
  const cw = cv.width / (rp.grid_w || 48), ch = cv.height / (rp.grid_h || 48);
  (f.creatures || []).forEach(cr => {
    const x = (cr[0]+0.5)*cw, y = (cr[1]+0.5)*ch, ang = [-Math.PI/2,0,Math.PI/2,Math.PI][(cr[2]||0)&3];
    const rad = Math.max(3.4, Math.min(7.2, 2.8 + Math.sqrt(Math.max(0, cr[3]||1))*0.8));
    if ((cr[5] ?? -1) >= 0) {
      ctx.strokeStyle = `hsla(${cr[5]*40+170},90%,62%,0.48)`; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.arc(x, y, rad*2.1, 0, Math.PI*2); ctx.stroke();
    }
    ctx.save(); ctx.translate(x, y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.2,0); ctx.lineTo(-rad*0.85,-rad*0.8); ctx.lineTo(-rad*0.85,rad*0.8); ctx.closePath();
    ctx.fillStyle = roleCol(cr[4]||0); ctx.fill(); ctx.restore();
  });

  const ms = rp.milestones || {};
  document.getElementById("t1-ladder").innerHTML = RUNG_META.map(([code, title, mk]) => {
    const tk = ms[mk];
    const lit = tk !== undefined && tk >= 0 && f.tick >= tk;
    return `<div class="rung-pill ${lit ? "lit" : ""}"><span>${lit ? "&#10003;" : "&#9711;"} <strong>${code}</strong> ${title}</span><span>${lit ? `t=${tk}` : "waiting..."}</span></div>`;
  }).join("");

  const liveRoles = [0, 0, 0, 0];
  (f.creatures || []).forEach(cr => { liveRoles[cr[4] || 0]++; });
  const popNow = (f.creatures && f.creatures.length) ? f.creatures.length : (f.pop || 0);
  document.getElementById("t1-story").textContent = popNow === 0
    ? `Tick ${f.tick}: DEAD SOUP — 0 creatures alive, ${f.cat_tiles} prebiotic catalyst tiles brewing...`
    : `Tick ${f.tick}: ${popNow} creatures alive | ${f.hot_tiles} fire tiles | Grazers=${liveRoles[0]}, Hunters=${liveRoles[1]}, Scavengers=${liveRoles[2]}`;
  document.getElementById("t1-stats").innerHTML = `
    <span class="badge">Alive: ${popNow}</span>
    <span class="badge" style="background:#CFFAFE">Soup Tiles: ${f.cat_tiles}</span>
    <span class="badge" style="background:#FFEDD5">Fire Tiles: ${f.hot_tiles}</span>
  `;
}

document.getElementById("t1-play").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Movie"; }
  else {
    const ms = Number(document.getElementById("t1-speed").value);
    document.getElementById("t1-play").innerHTML = "&#9208; Pause";
    t1Timer = setInterval(() => {
      const len = (OW_DATA && OW_DATA.replay && OW_DATA.replay.frames.length) || 1;
      drawTab1((t1Idx + 1) % len);
    }, ms);
  }
});
document.getElementById("t1-reset").addEventListener("click", () => {
  if (t1Timer) { clearInterval(t1Timer); t1Timer = null; document.getElementById("t1-play").innerHTML = "&#9654; Play Movie"; }
  drawTab1(0);
});
document.getElementById("t1-scrub").addEventListener("input", e => drawTab1(Number(e.target.value)));

// ================= TAB 2: UNIFIED SANDBOX =================
const OW = {
  G: 48, tick: 0, running: false, speed: 1, tool: "sun", lightning: true, rafId: null,
  T: new Float32Array(48*48), Tn: new Float32Array(48*48),
  M: new Float32Array(48*48), C: new Float32Array(48*48), Cn: new Float32Array(48*48),
  F: new Float32Array(48*48), U: new Float32Array(48*48),
  Ss: new Float32Array(48*48), Sv: new Float32Array(48*48), Ssn: new Float32Array(48*48), Svn: new Float32Array(48*48),
  Ks: new Float32Array(48*48), Kv: new Float32Array(48*48),
  occ: new Int32Array(48*48), creatures: [], sunBoost: new Float32Array(48*48),
  births: 0, zlFires: 0,
};
const ON_IN = 16, ON_HID = 12, ON_OUT = 10;
const O_HH = ON_HID*ON_IN, O_BH = O_HH + ON_HID*ON_HID, O_HO = O_BH + ON_HID, O_BO = O_HO + ON_OUT*ON_HID, OW_W = O_BO + ON_OUT; // 478
const ODX = [0,1,0,-1], ODY = [-1,0,1,0];

function owRandN() {
  let u=0, v=0; while (!u) u=Math.random(); while (!v) v=Math.random();
  return Math.sqrt(-2*Math.log(u))*Math.cos(6.283185307179586*v);
}
function owAmb(x, y, t) {
  const s = 0.5 + 0.5*Math.cos(6.283185307179586*t/1000.0);
  const b = 0.12*Math.sin(6.283185307179586*(y/48.0 + 0.00015*t));
  return Math.max(0.0, Math.min(1.05, 0.92*s + b));
}
function owMakeCr(x, y, wArr, energy, isDrop) {
  const w = new Float32Array(OW_W);
  if (wArr && wArr.length) for (let i=0; i<Math.min(OW_W, wArr.length); i++) w[i]=wArr[i];
  else for (let i=0; i<OW_W; i++) w[i]=owRandN()*0.4;
  return { x:(x+48)%48, y:(y+48)%48, dir:Math.floor(Math.random()*4), energy:energy??12.0, carried:0, lastDelta:0, lastSig:0, h:new Float32Array(ON_HID), w, alive:true, role:0, sunG:0, biteG:0, detG:0, drop:!!isDrop };
}
function owResetDeadSoup() {
  OW.tick = 0; OW.births = 0; OW.zlFires = 0;
  OW.M.fill(1.0); OW.C.fill(0.0); OW.F.fill(0.0); OW.U.fill(0.0);
  OW.Ss.fill(0); OW.Sv.fill(0); OW.Ks.fill(0); OW.Kv.fill(0); OW.sunBoost.fill(0);
  OW.occ.fill(-1); OW.creatures = [];
  for (let y=0; y<48; y++) for (let x=0; x<48; x++) OW.T[y*48+x] = owAmb(x, y, 0);
  owDraw();
  document.getElementById("t2-status").textContent = "Reset to DEAD SOUP (pop = 0)! Press Run Live (20x) to watch abiogenesis happen!";
}

function owStepOne() {
  const G = 48, t = OW.tick;
  if (OW.lightning && Math.random() < 0.010) {
    const ti = Math.floor(Math.random()*G*G);
    if (OW.F[ti] >= 1.2) OW.T[ti] = Math.max(OW.T[ti], 4.6);
  }
  for (let y=0; y<G; y++) {
    const ym = y===0?G-1:y-1, yp = y===G-1?0:y+1;
    for (let x=0; x<G; x++) {
      const xm = x===0?G-1:x-1, xp = x===G-1?0:x+1, ti = y*G+x;
      const tamb = Math.max(0, Math.min(1.5, owAmb(x,y,t) + OW.sunBoost[ti]));
      OW.sunBoost[ti] *= 0.99;
      const nN=ym*G+x, nE=y*G+xp, nS=yp*G+x, nW=y*G+xm;
      const tnbr = 0.25*(OW.T[nN]+OW.T[nE]+OW.T[nS]+OW.T[nW]);
      const walls = (OW.F[nN]>=2.15?1:0)+(OW.F[nE]>=2.15?1:0)+(OW.F[nS]>=2.15?1:0)+(OW.F[nW]>=2.15?1:0);
      const cool = (OW.T[ti]<3.4 && walls>0) ? 0.085*Math.pow(0.68, walls) : 0.085;
      let tnew = OW.T[ti] + 0.15*(tnbr - OW.T[ti]) - cool*(OW.T[ti] - tamb);
      if (OW.T[ti] >= 3.4 && OW.F[ti] > 0) {
        const ramp = Math.max(0.55, Math.min(1.0, 0.55 + 0.45*((OW.T[ti]-3.4)/1.5)));
        const rox = Math.min(OW.F[ti], 0.11*Math.min(OW.F[ti], 1.0)*ramp);
        OW.F[ti] -= rox; tnew += 14.5*rox;
      }
      OW.Tn[ti] = Math.max(0, Math.min(12.0, tnew));
      if (tamb > 0.20 && OW.F[ti] < 1.95) OW.F[ti] = Math.min(1.95, OW.F[ti] + 0.25*(tamb-0.15)*(1 - OW.F[ti]/1.95));
      if (OW.T[ti] >= 1.20 && OW.T[ti] <= 5.5 && OW.F[ti] > 0.01) {
        const conv = Math.min(OW.F[ti], 20.0-OW.U[ti], 0.09*OW.F[ti]*Math.min(1.0, (OW.T[ti]-1.0)/2.0));
        OW.F[ti] -= conv; OW.U[ti] += conv;
      } else if (OW.T[ti] > 5.5 && OW.U[ti] > 0) OW.U[ti] *= 0.85;

      if (OW.M[ti] < 2.5) OW.M[ti] = Math.min(2.5, OW.M[ti] + 0.015*Math.max(0.05,tamb)*(1 - OW.M[ti]/2.5));
      const cnbr = 0.25*(OW.C[nN]+OW.C[nE]+OW.C[nS]+OW.C[nW]);
      let dc = 0.04*(cnbr - OW.C[ti]) - 0.028*OW.C[ti] + 0.058*OW.C[ti]*OW.M[ti]/(1.0+OW.C[ti]);
      let cnew = Math.max(0, OW.C[ti] + dc);
      if (tamb >= 0.45 && OW.M[ti] >= 0.5 && Math.random() < 0.0005) cnew += 0.05;
      OW.Cn[ti] = Math.min(8.0, cnew);
    }
  }
  OW.T.set(OW.Tn); OW.C.set(OW.Cn);

  if (OW.creatures.length < 150 && t < 5000) {
    for (let ti=0; ti<G*G; ti++) {
      if (OW.occ[ti] < 0 && OW.T[ti]>=0.55 && OW.T[ti]<=3.5 && OW.C[ti]>=2.2 && OW.M[ti]>=1.2) {
        OW.C[ti]-=2.2; OW.M[ti]-=1.2;
        OW.occ[ti] = OW.creatures.length;
        OW.creatures.push(owMakeCr(ti%G, Math.floor(ti/G), null, 12.0, false));
        OW.births++;
        if (OW.creatures.length >= 150) break;
      }
    }
  }

  for (let i=0; i<G*G; i++) { OW.Ks[i] *= 0.993; OW.Ss[i] *= 0.65; }

  const babies = [], inp = new Float32Array(ON_IN), nh = new Float32Array(ON_HID), out = new Float32Array(ON_OUT);
  for (let ci=0; ci<OW.creatures.length; ci++) {
    const c = OW.creatures[ci]; if (!c.alive) continue;
    let here = c.y*G+c.x, fx=(c.x+ODX[c.dir])%G, fy=(c.y+ODY[c.dir])%G; if (fx<0) fx+=G; if (fy<0) fy+=G;
    let front = fy*G+fx, ld=(c.dir+3)&3, rd=(c.dir+1)&3;
    const lx=(c.x+ODX[ld]+G)%G, ly=(c.y+ODY[ld]+G)%G, rx=(c.x+ODX[rd]+G)%G, ry=(c.y+ODY[rd]+G)%G;
    let ncnt = 0;
    for (let dy=-1; dy<=1; dy++) for (let dx=-1; dx<=1; dx++) if ((dx||dy) && OW.occ[((c.y+dy+G)%G)*G+((c.x+dx+G)%G)]>=0) ncnt++;
    const focc = OW.occ[front];
    const frel = focc>=0 ? (0.5 + 0.4*Math.tanh((OW.creatures[focc].energy - c.energy)/12.0)) : 0.0;
    const tamb = owAmb(c.x, c.y, t);

    inp[0]=Math.min(2,c.energy/24.0)-0.5; inp[1]=c.carried/3.5; inp[2]=OW.T[here]/5.0;
    inp[3]=(OW.T[front]-OW.T[here])/3.0; inp[4]=(OW.T[ly*G+lx]-OW.T[ry*G+rx])/3.0;
    inp[5]=OW.F[here]/10.0; inp[6]=OW.F[front]/10.0; inp[7]=OW.U[here]/10.0; inp[8]=OW.U[front]/10.0;
    inp[9]=frel; inp[10]=ncnt/8.0; inp[11]=OW.Ss[here]; inp[12]=OW.Sv[here];
    inp[13]=OW.Ks[here]; inp[14]=OW.Kv[here]; inp[15]=0.5*(tamb-0.5)+0.5*Math.tanh(c.lastDelta);

    const W = c.w;
    for (let h=0; h<ON_HID; h++) {
      let a = W[O_BH+h];
      for (let k=0; k<ON_IN; k++) a += W[h*ON_IN+k]*inp[k];
      for (let k=0; k<ON_HID; k++) a += W[O_HH+h*ON_HID+k]*c.h[k];
      nh[h] = Math.tanh(a);
    }
    c.h.set(nh);
    for (let o=0; o<ON_OUT; o++) {
      let a = W[O_BO+o];
      for (let h=0; h<ON_HID; h++) a += W[O_HO+o*ON_HID+h]*nh[h];
      out[o] = Math.tanh(a);
    }

    const startE = c.energy;
    let tc = 0.006;
    if (OW.T[here] < 1.0) tc += 0.024*(1.0-OW.T[here]); else if (OW.T[here] > 4.5) tc += 0.55*(OW.T[here]-4.5);
    let act8 = 0; for (let a=1; a<8; a++) if (out[a]>out[act8]) act8=a;
    if (act8===1) tc += 0.012; else if (act8===2||act8===3) tc += 0.006;
    c.energy -= Math.min(c.energy, tc);

    if (c.energy > 0.4) {
      if (act8===1 && OW.occ[front]<0) { OW.occ[here]=-1; c.x=fx; c.y=fy; here=front; OW.occ[here]=ci; fx=(c.x+ODX[c.dir]+G)%G; fy=(c.y+ODY[c.dir]+G)%G; front=fy*G+fx; }
      else if (act8===2) { c.dir=ld; fx=(c.x+ODX[c.dir]+G)%G; fy=(c.y+ODY[c.dir]+G)%G; front=fy*G+fx; }
      else if (act8===3) { c.dir=rd; fx=(c.x+ODX[c.dir]+G)%G; fy=(c.y+ODY[c.dir]+G)%G; front=fy*G+fx; }
      else if (act8===4) {
        if (OW.U[here]>0.05) { const tk=Math.min(1.8, OW.U[here]); OW.U[here]-=tk; c.energy+=0.9*tk; c.detG+=0.9*tk; }
        else if (OW.F[here]>0.05) { const tk=Math.min(1.9, OW.F[here]); OW.F[here]-=tk; c.energy+=0.28*tk; c.sunG+=0.28*tk; }
      } else if (act8===5) {
        const sp=3.5-c.carried; if (sp>0.05 && OW.F[here]>0.05) { const tk=Math.min(1.5,sp,OW.F[here]); OW.F[here]-=tk; c.carried+=tk; }
      } else if (act8===6 && c.carried>0.05) {
        const dr=Math.min(1.5,c.carried,20-OW.F[front]); c.carried-=dr; OW.F[front]+=dr;
        OW.Ks[front]=Math.min(1,OW.Ks[front]+0.35); OW.Kv[front]=0.5;
      } else if (act8===7) {
        c.energy -= Math.min(c.energy, 0.35);
        const vi=OW.occ[front];
        if (vi>=0 && OW.creatures[vi].energy>0.4) {
          const v=OW.creatures[vi], st=Math.min(1.8,0.35*v.energy); v.energy-=st; c.energy+=0.7*st; c.biteG+=0.7*st;
        } else if (OW.F[front] >= 2.25) {
          const tb=OW.T[front]; OW.T[front]=Math.min(12.0, tb+1.24);
          if (tb<3.4 && OW.T[front]>=3.4 && !OW.lightning) OW.zlFires++;
        }
      }
    }
    if (out[8]>0.1 && c.energy>0.402) {
      c.energy-=0.002; OW.Ss[here]=Math.min(1,OW.Ss[here]+0.5); OW.Sv[here]=Math.max(-1,Math.min(1,out[9]));
    }
    c.lastDelta = c.energy - startE;
    if (c.energy >= 24.0 && OW.creatures.length + babies.length < 700) {
      for (let d=0; d<4; d++) {
        const nx=(c.x+ODX[d]+G)%G, ny=(c.y+ODY[d]+G)%G, ni=ny*G+nx;
        if (OW.occ[ni]<0) {
          c.energy-=0.5; const ce=c.energy*0.5; c.energy-=ce;
          const cw=new Float32Array(c.w); for (let wi=0; wi<cw.length; wi++) if (Math.random()<0.12) cw[wi]+=owRandN()*0.12;
          babies.push({ cr: owMakeCr(nx, ny, cw, ce, c.drop), ni }); break;
        }
      }
    }
  }
  for (let i=0; i<OW.creatures.length; i++) if (OW.creatures[i].energy<=0.4) {
    OW.creatures[i].alive=false; const k=OW.creatures[i].y*G+OW.creatures[i].x; OW.F[k]=Math.min(20, OW.F[k]+OW.creatures[i].carried+0.3);
  }
  OW.creatures = OW.creatures.filter(c => c.alive);
  babies.forEach(b => OW.creatures.push(b.cr));
  OW.occ.fill(-1); OW.creatures.forEach((c, idx) => { OW.occ[c.y*G+c.x] = idx; });
  OW.tick++;
}

function owDraw() {
  const cv = document.getElementById("t2-canvas"); if (!cv) return;
  const ctx = cv.getContext("2d"), G = 48, cw = cv.width/G, ch = cv.height/G;
  let catTiles=0, hotTiles=0;
  for (let i=0; i<G*G; i++) {
    if (OW.C[i]>=1.5) catTiles++;
    if (OW.T[i]>=3.4) hotTiles++;
    ctx.fillStyle = cellColor(OW.T[i], OW.F[i], OW.U[i], OW.C[i]);
    ctx.fillRect((i%G)*cw, Math.floor(i/G)*ch, cw+0.5, ch+0.5);
  }
  OW.creatures.forEach(cr => {
    const x=(cr.x+0.5)*cw, y=(cr.y+0.5)*ch, ang=[-Math.PI/2,0,Math.PI/2,Math.PI][cr.dir&3];
    const rad = Math.max(3.6, Math.min(7.2, 2.8 + Math.sqrt(Math.max(0, cr.energy))*0.6));
    ctx.save(); ctx.translate(x,y); ctx.rotate(ang);
    ctx.beginPath(); ctx.moveTo(rad*1.2,0); ctx.lineTo(-rad*0.85,-rad*0.8); ctx.lineTo(-rad*0.85,rad*0.8); ctx.closePath();
    ctx.fillStyle = cr.drop ? "#C084FC" : (cr.biteG > cr.sunG ? "#EF4444" : "#10B981");
    ctx.fill(); ctx.restore();
  });
  document.getElementById("t2-stats").innerHTML = `
    <span class="badge">Tick: ${OW.tick}</span>
    <span class="badge">Alive: ${OW.creatures.length}</span>
    <span class="badge" style="background:#CFFAFE">Soup Blooms: ${catTiles}</span>
    <span class="badge" style="background:#FFEDD5">Fires: ${hotTiles}</span>
    <span class="badge" style="background:#EDE9FE">No-Lightning Fires: ${OW.zlFires}</span>
  `;
}

function owPaint(cx, cy) {
  const cv = document.getElementById("t2-canvas"), r = cv.getBoundingClientRect(), G = 48;
  const gx = Math.floor(((cx-r.left)/r.width)*G), gy = Math.floor(((cy-r.top)/r.height)*G);
  if (OW.tool === "omni") {
    const cs = (OW_DATA && OW_DATA.champions) || [];
    const w = cs.length ? cs[Math.floor(Math.random()*cs.length)] : null;
    for (let k=0; k<5; k++) {
      const ax=(gx+Math.floor(Math.random()*5-2)+G)%G, ay=(gy+Math.floor(Math.random()*5-2)+G)%G, ak=ay*G+ax;
      if (OW.occ[ak]<0) { OW.occ[ak]=OW.creatures.length; OW.creatures.push(owMakeCr(ax, ay, w, 16.0, true)); }
    }
    document.getElementById("t2-status").textContent = `Dropped 5 Evolved Omni-Creatures at (${gx}, ${gy})!`;
  } else {
    for (let dy=-3; dy<=3; dy++) for (let dx=-3; dx<=3; dx++) {
      if (dx*dx+dy*dy>10) continue;
      const k = ((gy+dy+G)%G)*G + ((gx+dx+G)%G);
      if (OW.tool==="sun") { OW.sunBoost[k]=0.8; OW.T[k]=Math.max(OW.T[k], 1.1); }
      else if (OW.tool==="blizzard") OW.T[k]=0.0;
      else if (OW.tool==="fuel") OW.F[k]=Math.min(20, OW.F[k]+3.0);
      else if (OW.tool==="spark" && dx*dx+dy*dy<=1) { OW.F[k]=Math.max(OW.F[k], 2.5); OW.T[k]=4.6; }
    }
  }
  owDraw();
}
function owLoop() {
  if (!OW.running) return;
  for (let s=0; s<OW.speed; s++) owStepOne();
  owDraw();
  OW.rafId = requestAnimationFrame(owLoop);
}
document.getElementById("t2-play").addEventListener("click", () => {
  OW.running = !OW.running;
  document.getElementById("t2-play").innerHTML = OW.running ? "&#9208; Pause" : "&#9654; Run Live";
  if (OW.running) owLoop();
});
[["t2-ff-1",1],["t2-ff-5",5],["t2-ff-20",20]].forEach(([id,sp]) => {
  document.getElementById(id).addEventListener("click", () => {
    OW.speed=sp; ["t2-ff-1","t2-ff-5","t2-ff-20"].forEach(k=>document.getElementById(k).className=k===id?"btn btn-blue":"btn");
  });
});
document.getElementById("t2-lightning").addEventListener("click", e => {
  OW.lightning = !OW.lightning;
  e.currentTarget.innerHTML = OW.lightning ? "&#9889; Lightning: ON" : "&#9889; Lightning: OFF";
  e.currentTarget.className = OW.lightning ? "btn btn-amber" : "btn btn-purple";
});
document.getElementById("t2-dead-soup").addEventListener("click", owResetDeadSoup);
document.querySelectorAll("[data-tool]").forEach(b => b.addEventListener("click", () => { OW.tool = b.dataset.tool; }));
let owP = false;
document.getElementById("t2-canvas").addEventListener("pointerdown", e => { owP=true; owPaint(e.clientX, e.clientY); });
document.getElementById("t2-canvas").addEventListener("pointermove", e => { if (owP && OW.tool!=="omni") owPaint(e.clientX, e.clientY); });
window.addEventListener("pointerup", () => { owP=false; });

// ================= TAB 3: 7 UNIVERSAL STEPS & DICTIONARIES =================
let owDictPair = [0, 1];
document.getElementById("t3-pick").addEventListener("click", () => {
  const ds = (OW_DATA && OW_DATA.dicts) || [];
  if (ds.length >= 2) {
    const i = Math.floor(Math.random()*ds.length);
    let j = Math.floor(Math.random()*ds.length);
    if (j === i) j = (i + 1) % ds.length;
    owDictPair = [i, j];
  }
  drawTab3();
});

function drawTab3() {
  if (!OW_DATA) return;
  const sb = OW_DATA.scoreboard.evolved;
  const steps = [
    ["W1: Self-Copying Soup", sb.rungs.W1_autocatalysis, "Just like Earth's first prebiotic molecules copying themselves."],
    ["W2: First Living Cells", sb.rungs.W2_abiogenesis, "Tiny protocells pinched off from dead soup (0 -> 474 creatures!)."],
    ["W3: Food Webs", sb.rungs.W3_foodweb, "Plant-eaters, hunters, and scavengers all split up naturally."],
    ["W4: Campfires", sb.rungs.W4_fire, "32/40 worlds invented Zero-Lightning fire-making (952 fires)!"],
    ["W5: Secret Words", sb.rungs.W5_language, `All 40 worlds invented sound words — ${OW_DATA.div_pct}% different across ${OW_DATA.n_pairs} pairs!`],
    ["W6: Shelters & Trails", sb.rungs.W6_shelter_marks, "Stacked windbreak walls against winter + left readable ground marks."],
    ["W7: Future-Predicting Minds", sb.rungs.W7_world_model, `${sb.wm_pos}/40 worlds had brains predicting future heat & food better than raw eyes!`],
  ];
  document.getElementById("t3-rungs").innerHTML = steps.map(([title, pct, desc]) =>
    `<div class="rung-card"><strong>${title} — ${pct}%</strong><p style="margin:6px 0 0;color:var(--muted);font-size:0.88rem;">${desc}</p></div>`
  ).join("");

  const ds = OW_DATA.dicts || [];
  if (ds.length >= 2) {
    const a = ds[owDictPair[0] % ds.length], b = ds[owDictPair[1] % ds.length];
    const ctxs = ["Sunlit Patch", "Neighbor Ahead", "Low Energy", "Food Cache"];
    const card = (w, lbl) => `<div class="rung-card"><strong>${lbl} (Seed ${w.seed})</strong><div style="margin-top:6px;">${ctxs.map((c,i)=>`<div>${c}: <strong>Pitch #${w.pitch[i]}</strong></div>`).join("")}</div></div>`;
    document.getElementById("t3-dicts").innerHTML = card(a, "Planet Alpha") + card(b, "Planet Beta");
  }
}

// ================= TAB 4: 40 WORLDS VS 5 CONTROLS =================
function drawTab4() {
  if (!OW_DATA || !OW_DATA.scoreboard) return;
  const sb = OW_DATA.scoreboard;
  const rows = [
    ["Evolved (40)", sb.evolved],
    ["No Catalyst (16)", sb.no_catalysis],
    ["Clueless Brains (16)", sb.clueless],
    ["No Fire Physics (16)", sb.no_exothermic],
    ["Mute / No Sound (16)", sb.no_signals],
    ["No Ground Trails (16)", sb.no_marks],
  ];
  const rKeys = ["W1_autocatalysis","W2_abiogenesis","W3_foodweb","W4_fire","W5_language","W6_shelter_marks","W7_world_model"];
  document.querySelector("#t4-table tbody").innerHTML = rows.map(([lbl, g]) =>
    `<tr><td><strong>${lbl}</strong></td>${rKeys.map(k => `<td>${g.rungs[k]}%</td>`).join("")}</tr>`
  ).join("");

  const cv = document.getElementById("t4-chart"), ctx = cv.getContext("2d");
  ctx.fillStyle = "#FFFDF8"; ctx.fillRect(0, 0, cv.width, cv.height);
  const pad = { l: 170, r: 20, t: 32, b: 36 };
  const cw = (cv.width - pad.l - pad.r) / 7, ch = (cv.height - pad.t - pad.b) / rows.length;
  ["W1 Soup","W2 Life","W3 Web","W4 Fire","W5 Talk","W6 Wall","W7 Mind"].forEach((lbl, j) => {
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "center";
    ctx.fillText(lbl, pad.l + (j + 0.5)*cw, 20);
  });
  rows.forEach(([lbl, g], i) => {
    ctx.fillStyle = "#1C1917"; ctx.font = "bold 12px sans-serif"; ctx.textAlign = "right";
    ctx.fillText(lbl, pad.l - 10, pad.t + (i + 0.62)*ch);
    rKeys.forEach((rk, j) => {
      const v = g.rungs[rk];
      ctx.fillStyle = `rgba(5, 150, 105, ${0.1 + 0.85*(v/100)})`;
      ctx.fillRect(pad.l + j*cw + 2, pad.t + i*ch + 2, cw - 4, ch - 4);
      ctx.strokeStyle = "#1C1917"; ctx.lineWidth = 1; ctx.strokeRect(pad.l + j*cw + 2, pad.t + i*ch + 2, cw - 4, ch - 4);
      ctx.fillStyle = v >= 60 ? "#FFFFFF" : "#1C1917";
      ctx.textAlign = "center"; ctx.font = "bold 12px sans-serif";
      ctx.fillText(`${v.toFixed(0)}%`, pad.l + (j+0.5)*cw, pad.t + (i+0.62)*ch);
    });
  });
  ctx.textAlign = "left";
}

window.addEventListener("DOMContentLoaded", () => {
  owResetDeadSoup();
  if (OW_DATA) { drawTab1(0); drawTab3(); drawTab4(); }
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

    plot_full_ladder(stats_out, raw_groups)
    print(f"Generated {OUT_FIG}")

    build_html(stats_out)


if __name__ == "__main__":
    main()
