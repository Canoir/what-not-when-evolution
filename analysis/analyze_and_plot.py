#!/usr/bin/env python3
"""
Statistical analysis, 300-DPI figure generation, and offline HTML bundle builder for:
  "What, Not When: Minimal Laws, Path-Dependent Discovery, and Finite Nested Worlds"

Outputs:
  - scratch/results/summary_stats.json
  - fig1_edge_of_chaos.png
  - fig2_what_not_when_convergence.png
  - fig3_acceleration_ratchet.png
  - fig4_what_earth_missed_transplant.png
  - fig5_nested_worlds_bound.png
  - evolution_visualizer.html (with embedded offline JSON)
"""

from __future__ import annotations

import argparse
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
SUMMARY_PATH = RESULTS_DIR / "summary_stats.json"
HTML_PATH = BRAIN_DIR / "evolution_visualizer.html"

PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "amber": "#E69F00",
    "dark": "#1F2937",
    "gray": "#6B7280",
    "lightgray": "#E5E7EB",
    "red": "#B91C1C",
}


def setup_mpl() -> None:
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
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#D1D5DB",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.16,
    })


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_p(p: float | None) -> str:
    if p is None or math.isnan(p):
        return "n/a"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def d_max_bound(b0: float, bmin: float, gamma: float) -> int:
    if b0 < bmin or gamma <= 1.0:
        return 0
    return int(math.floor(math.log10(b0 / bmin) / math.log10(gamma)))


def normalized_levenshtein(a: str, b: str) -> float:
    if a == b:
        return 1.0
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]
        dp[0] = i
        ca = a[i - 1]
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if ca == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return 1.0 - dp[lb] / max(la, lb)


def jaccard_sim(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 1.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0


def iqr_summary(vals: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return {
            "n": 0, "median": None, "q25": None, "q75": None, "iqr": None,
            "mean": None, "std": None, "min": None, "max": None,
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
    }


def hypergeom_coverage_curve(item_world_sets: list[set[int]], total_worlds: int) -> list[dict[str, float]]:
    """Exact leave-one-out / W-world expected coverage curve for W = 1..total_worlds."""
    n_items = len(item_world_sets)
    if n_items == 0 or total_worlds == 0:
        return [{"w": w, "expected_coverage": 0.0, "expected_missed": 0.0} for w in range(1, total_worlds + 1)]
    counts = [len(s) for s in item_world_sets]
    curve = []
    for w in range(1, total_worlds + 1):
        # P(item covered by a random sample of size w without replacement) = 1 - C(N-k, w) / C(N, w)
        covered_sum = 0.0
        for k in counts:
            if k <= 0:
                continue
            if w > total_worlds - k:
                covered_sum += 1.0
            else:
                # log-ratio C(N-k, w)/C(N, w) = prod_{i=0}^{w-1} (N-k-i)/(N-i)
                p_miss = 1.0
                for i in range(w):
                    p_miss *= (total_worlds - k - i) / (total_worlds - i)
                covered_sum += (1.0 - p_miss)
        cov = covered_sum / n_items
        curve.append({
            "w": w,
            "expected_coverage": float(cov),
            "expected_missed": float(1.0 - cov),
        })
    return curve


def paired_and_unpaired_tests(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Return Wilcoxon signed-rank (paired) and Mann-Whitney U (independent) p-values."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    diff = x - y
    if np.all(diff == 0):
        w_stat, w_p = 0.0, 1.0
    else:
        res_w = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(res_w.statistic), float(res_w.pvalue)
    res_u = stats.mannwhitneyu(x, y, alternative="two-sided")
    return {
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
        "mannwhitney_u": float(res_u.statistic),
        "mannwhitney_p": float(res_u.pvalue),
    }


# ---------------------------------------------------------------------------
# Universe A Analysis
# ---------------------------------------------------------------------------

def analyze_universe_a() -> tuple[dict[str, Any], dict[str, Any]]:
    ens = load_json(RESULTS_DIR / "ua_ensemble.json")
    abl = load_json(RESULTS_DIR / "ua_ablation_no_stepping.json")
    sweep = load_json(RESULTS_DIR / "ua_phase_sweep.json")
    trans_path = RESULTS_DIR / "ua_transplants.json"
    trans = load_json(trans_path) if trans_path.exists() else {"pairs": [], "_pending": True}

    worlds = ens["worlds"]
    n_w = len(worlds)
    task_names: list[str] = ens["task_names"]
    task_tiers: list[int] = ens["task_tiers"]
    tier_map = dict(zip(task_names, task_tiers))

    # 1. Discovery rates & timing ("when") per task and per tier
    task_stats: dict[str, Any] = {}
    task_world_sets: list[set[int]] = []
    for t in task_names:
        times = [w["first_discovery_update"][t] for w in worlds if w["first_discovery_update"].get(t, -1) >= 0]
        end_pos = sum(1 for w in worlds if w["end_task_counts"].get(t, 0) > 0)
        discoverers = {i for i, w in enumerate(worlds) if w["first_discovery_update"].get(t, -1) >= 0}
        if discoverers:
            task_world_sets.append(discoverers)
        task_stats[t] = {
            "tier": tier_map[t],
            "discovered_count": len(times),
            "discovery_rate": len(times) / n_w if n_w else 0.0,
            "end_survival_count": end_pos,
            "end_survival_rate": end_pos / n_w if n_w else 0.0,
            "when_update": iqr_summary(times),
        }

    tier_stats: dict[str, Any] = {}
    for tier in [1, 2, 3, 4]:
        t_in_tier = [t for t, tr in tier_map.items() if tr == tier]
        first_times = []
        end_any = 0
        for w in worlds:
            ts = [w["first_discovery_update"][t] for t in t_in_tier if w["first_discovery_update"].get(t, -1) >= 0]
            if ts:
                first_times.append(min(ts))
            if any(w["end_task_counts"].get(t, 0) > 0 for t in t_in_tier):
                end_any += 1
        tier_stats[f"tier_{tier}"] = {
            "tasks": t_in_tier,
            "discovered_worlds": len(first_times),
            "discovery_rate": len(first_times) / n_w if n_w else 0.0,
            "end_survival_worlds": end_any,
            "when_first_in_tier": iqr_summary(first_times),
        }

    t3plus_worlds = [w for w in worlds if any(w["first_discovery_update"].get(t, -1) >= 0 for t, tr in tier_map.items() if tr >= 3)]
    t4_worlds = [w for w in worlds if any(w["first_discovery_update"].get(t, -1) >= 0 for t, tr in tier_map.items() if tr == 4)]

    # 2. Pairwise normalized Levenshtein similarity among Tier 3/4 champions vs functional convergence
    t34_champs = [
        w for w in worlds
        if (w.get("tier3plus_count_end", 0) > 0 or any(w["end_task_counts"].get(t, 0) > 0 for t, tr in tier_map.items() if tr >= 3))
        and w.get("champion_genome")
    ]
    lev_all = []
    lev_shared_task = []
    func_jacc_all = []
    for i in range(len(t34_champs)):
        wi = t34_champs[i]
        si = {t for t, tr in tier_map.items() if tr >= 3 and wi["end_task_counts"].get(t, 0) > 0}
        if not si:
            si = {t for t in task_names if wi["first_discovery_update"].get(t, -1) >= 0 and tier_map[t] >= 3}
        for j in range(i + 1, len(t34_champs)):
            wj = t34_champs[j]
            sj = {t for t, tr in tier_map.items() if tr >= 3 and wj["end_task_counts"].get(t, 0) > 0}
            if not sj:
                sj = {t for t in task_names if wj["first_discovery_update"].get(t, -1) >= 0 and tier_map[t] >= 3}
            sim = normalized_levenshtein(wi["champion_genome"], wj["champion_genome"])
            fj = jaccard_sim(si, sj)
            lev_all.append(sim)
            func_jacc_all.append(fj)
            if si & sj:
                lev_shared_task.append(sim)

    # 3. Stepping-stone vs No-stepping-stone ablation (Fisher's exact)
    abl_worlds = abl["worlds"]
    n_abl = len(abl_worlds)
    ens_t3plus_n = len(t3plus_worlds)
    abl_t3plus_n = sum(
        1 for w in abl_worlds
        if any(w["first_discovery_update"].get(t, -1) >= 0 for t, tr in tier_map.items() if tr >= 3)
        or w.get("tier3plus_count_end", 0) > 0
    )
    ens_t4_n = len(t4_worlds)
    abl_t4_n = sum(
        1 for w in abl_worlds
        if any(w["first_discovery_update"].get(t, -1) >= 0 for t, tr in tier_map.items() if tr == 4)
        or w.get("tier4_count_end", 0) > 0
    )
    odds_t3, p_fisher_t3 = stats.fisher_exact([[ens_t3plus_n, n_w - ens_t3plus_n], [abl_t3plus_n, n_abl - abl_t3plus_n]])
    odds_t4, p_fisher_t4 = stats.fisher_exact([[ens_t4_n, n_w - ens_t4_n], [abl_t4_n, n_abl - abl_t4_n]])

    # 4. Acceleration ratchet: pre-threshold vs post-threshold task discovery rate (per 10k updates)
    # Threshold = first Tier 1/2 stepping stone discovery (first task discovered).
    # Pre-threshold rate = 1 / t_first (per 10k updates) vs post-threshold rate = (total_disc - 1) / (T_max - t_first) (per 10k updates)
    # Also compute second-half vs first-half or post-Tier2 vs pre-Tier2 across worlds that discover >= 2 tasks.
    pre_rates = []
    post_rates = []
    speedups = []
    total_updates = float(ens["config"]["updates"])
    for w in worlds:
        disc_times = sorted(v for v in w["first_discovery_update"].values() if v >= 0)
        if len(disc_times) >= 2:
            t_thresh = max(1.0, float(disc_times[0]))
            rem_time = max(1.0, total_updates - t_thresh)
            r_pre = (1.0 / t_thresh) * 10000.0
            r_post = ((len(disc_times) - 1.0) / rem_time) * 10000.0
            pre_rates.append(r_pre)
            post_rates.append(r_post)
            speedups.append(r_post / r_pre if r_pre > 0 else np.nan)
    if len(pre_rates) >= 2 and not np.allclose(pre_rates, post_rates):
        res_acc = stats.wilcoxon(post_rates, pre_rates, alternative="two-sided")
        acc_p = float(res_acc.pvalue)
        acc_stat = float(res_acc.statistic)
    else:
        acc_p, acc_stat = 1.0, 0.0

    # 5. Edge-of-Chaos phase sweep
    sweep_summary = []
    for sp in sweep["sweeps"]:
        sw = sp["worlds"]
        t3_rate = sum(
            1 for w in sw
            if any(w["first_discovery_update"].get(t, -1) >= 0 for t, tr in tier_map.items() if tr >= 3)
        ) / max(1, len(sw))
        surv_rate = sum(1 for w in sw if not w["extinct"]) / max(1, len(sw))
        sweep_summary.append({
            "mut_rate": sp["mut_rate"],
            "n_worlds": len(sw),
            "survival_rate": surv_rate,
            "tier3plus_discovery_rate": t3_rate,
            "distinct_tasks_end": iqr_summary([w["distinct_tasks_end"] for w in sw]),
            "mean_merit_end": iqr_summary([w["mean_merit_end"] for w in sw]),
        })
    peak_row = max(sweep_summary, key=lambda r: (r["distinct_tasks_end"]["mean"] or 0.0, r["tier3plus_discovery_rate"]))

    # 6. Leave-one-out missed-task & better-efficiency coverage curve (W=1..100)
    discoverable_tasks = [t for t in task_names if any(w["first_discovery_update"].get(t, -1) >= 0 for w in worlds)]
    cov_curve = hypergeom_coverage_curve(task_world_sets, n_w)
    earth_missed_counts = []
    for i, w in enumerate(worlds):
        w_disc = {t for t in discoverable_tasks if w["first_discovery_update"].get(t, -1) >= 0}
        earth_missed_counts.append(len(discoverable_tasks) - len(w_disc))

    # Better-efficiency curve: for each world i, fraction of discoverable tasks where another world achieved strictly higher merit
    # Track per-task best-efficiency (merit) world sets: for each task t, worlds achieving >= 75% of ensemble max merit among task-t worlds
    eff_world_sets = []
    for t in discoverable_tasks:
        merits_t = [(i, w["max_merit_end"]) for i, w in enumerate(worlds) if w["end_task_counts"].get(t, 0) > 0]
        if merits_t:
            top_m = max(m for _, m in merits_t)
            eff_world_sets.append({i for i, m in merits_t if m >= 0.5 * top_m})
    eff_cov_curve = hypergeom_coverage_curve(eff_world_sets, n_w)

    # 7. Controlled Transplants
    pairs = trans.get("pairs", [])
    u_merit = np.array([p["ctrl_unmodified"]["max_merit_end"] for p in pairs], dtype=float)
    s_merit = np.array([p["ctrl_sham"]["max_merit_end"] for p in pairs], dtype=float)
    a_merit = np.array([p["treat_alien"]["max_merit_end"] for p in pairs], dtype=float)

    u_tasks = np.array([p["ctrl_unmodified"]["distinct_tasks_end"] for p in pairs], dtype=float)
    s_tasks = np.array([p["ctrl_sham"]["distinct_tasks_end"] for p in pairs], dtype=float)
    a_tasks = np.array([p["treat_alien"]["distinct_tasks_end"] for p in pairs], dtype=float)

    persist = np.array([p.get("alien_missed_alive_end", 0) for p in pairs], dtype=float)

    stats_dict = {
        "n_ensemble": n_w,
        "n_ablation": n_abl,
        "n_transplants": len(pairs),
        "config": ens["config"],
        "discoverable_tasks_count": len(discoverable_tasks),
        "discoverable_tasks": discoverable_tasks,
        "task_stats": task_stats,
        "tier_stats": tier_stats,
        "tier3plus_world_rate": ens_t3plus_n / n_w if n_w else 0.0,
        "tier4_world_rate": ens_t4_n / n_w if n_w else 0.0,
        "convergence": {
            "n_t34_champions": len(t34_champs),
            "n_pairs_all": len(lev_all),
            "n_pairs_shared_task": len(lev_shared_task),
            "levenshtein_all_t34": iqr_summary(lev_all),
            "levenshtein_shared_task": iqr_summary(lev_shared_task),
            "functional_jaccard_t34": iqr_summary(func_jacc_all),
        },
        "ablation_no_stepping": {
            "standard_t3plus_count": ens_t3plus_n,
            "standard_t3plus_rate": ens_t3plus_n / n_w if n_w else 0.0,
            "ablation_t3plus_count": abl_t3plus_n,
            "ablation_t3plus_rate": abl_t3plus_n / n_abl if n_abl else 0.0,
            "fisher_t3plus_odds": float(odds_t3) if not math.isinf(odds_t3) else None,
            "fisher_t3plus_p": float(p_fisher_t3),
            "standard_t4_count": ens_t4_n,
            "standard_t4_rate": ens_t4_n / n_w if n_w else 0.0,
            "ablation_t4_count": abl_t4_n,
            "ablation_t4_rate": abl_t4_n / n_abl if n_abl else 0.0,
            "fisher_t4_odds": float(odds_t4) if not math.isinf(odds_t4) else None,
            "fisher_t4_p": float(p_fisher_t4),
        },
        "acceleration": {
            "n_multi_discovery_worlds": len(pre_rates),
            "pre_threshold_rate_per_10k": iqr_summary(pre_rates),
            "post_threshold_rate_per_10k": iqr_summary(post_rates),
            "speedup_ratio": iqr_summary(speedups),
            "wilcoxon_stat": acc_stat,
            "wilcoxon_p": acc_p,
        },
        "phase_sweep": {
            "peak_mut_rate": peak_row["mut_rate"],
            "points": sweep_summary,
        },
        "what_earth_missed": {
            "earth_missed_task_count": iqr_summary(earth_missed_counts),
            "w1_missed_fraction": cov_curve[0]["expected_missed"] if cov_curve else None,
            "w10_coverage": cov_curve[min(9, len(cov_curve) - 1)]["expected_coverage"] if cov_curve else None,
            "coverage_curve": cov_curve,
            "efficiency_coverage_curve": eff_cov_curve,
        },
        "transplants": {"pending": True} if trans.get("_pending") else {
            "persistence_rate": float(np.mean(persist > 0)) if len(persist) else 0.0,
            "alien_missed_alive_end": iqr_summary(persist),
            "max_merit": {
                "unmodified": iqr_summary(u_merit),
                "sham": iqr_summary(s_merit),
                "alien": iqr_summary(a_merit),
                "alien_vs_unmod": paired_and_unpaired_tests(a_merit, u_merit),
                "alien_vs_sham": paired_and_unpaired_tests(a_merit, s_merit),
                "sham_vs_unmod": paired_and_unpaired_tests(s_merit, u_merit),
            },
            "distinct_tasks": {
                "unmodified": iqr_summary(u_tasks),
                "sham": iqr_summary(s_tasks),
                "alien": iqr_summary(a_tasks),
                "alien_vs_unmod": paired_and_unpaired_tests(a_tasks, u_tasks),
                "alien_vs_sham": paired_and_unpaired_tests(a_tasks, s_tasks),
                "sham_vs_unmod": paired_and_unpaired_tests(s_tasks, u_tasks),
            },
        },
    }

    raw_cache = {
        "ens": ens,
        "abl": abl,
        "sweep": sweep,
        "trans": trans,
        "lev_all": lev_all,
        "lev_shared": lev_shared_task,
        "func_jacc": func_jacc_all,
        "pre_rates": pre_rates,
        "post_rates": post_rates,
        "u_merit": u_merit.tolist(),
        "s_merit": s_merit.tolist(),
        "a_merit": a_merit.tolist(),
        "u_tasks": u_tasks.tolist(),
        "s_tasks": s_tasks.tolist(),
        "a_tasks": a_tasks.tolist(),
    }
    return stats_dict, raw_cache


# ---------------------------------------------------------------------------
# Universe B Analysis
# ---------------------------------------------------------------------------

def analyze_universe_b() -> tuple[dict[str, Any], dict[str, Any]]:
    ens = load_json(RESULTS_DIR / "ub_ensemble.json")
    nocat = load_json(RESULTS_DIR / "ub_control_nocat.json")
    sweep = load_json(RESULTS_DIR / "ub_phase_sweep.json")
    trans = load_json(RESULTS_DIR / "ub_transplants.json")

    worlds = ens["worlds"]
    n_w = len(worlds)
    m_keys = ["M1_polymer", "M2_catalysis", "M3_raf", "M4_explosion", "M5_hierarchy"]

    # 1. Milestone rates & timing distributions
    milestone_stats = {}
    for mk in m_keys:
        times = [w["milestones"][mk] for w in worlds if w["milestones"].get(mk, -1) >= 0]
        milestone_stats[mk] = {
            "count": len(times),
            "rate": len(times) / n_w if n_w else 0.0,
            "when_step": iqr_summary(times),
        }

    # 2. --no-catalysis negative control
    nc_worlds = nocat["worlds"]
    n_nc = len(nc_worlds)
    nc_milestones = {}
    for mk in m_keys:
        times = [w["milestones"][mk] for w in nc_worlds if w["milestones"].get(mk, -1) >= 0]
        nc_milestones[mk] = {
            "count": len(times),
            "rate": len(times) / n_nc if n_nc else 0.0,
        }
    _, p_m3_nocat = stats.fisher_exact([
        [milestone_stats["M3_raf"]["count"], n_w - milestone_stats["M3_raf"]["count"]],
        [nc_milestones["M3_raf"]["count"], n_nc - nc_milestones["M3_raf"]["count"]],
    ])
    _, p_m5_nocat = stats.fisher_exact([
        [milestone_stats["M5_hierarchy"]["count"], n_w - milestone_stats["M5_hierarchy"]["count"]],
        [nc_milestones["M5_hierarchy"]["count"], n_nc - nc_milestones["M5_hierarchy"]["count"]],
    ])

    # 3. Pairwise RAF molecule Jaccard overlap vs milestone convergence
    raf_worlds = [w for w in worlds if w.get("raf_molecules_end")]
    raf_jacc_all = []
    milestone_jacc_all = []
    for i in range(len(raf_worlds)):
        mi = set(raf_worlds[i]["raf_molecules_end"])
        si = {mk for mk in m_keys if raf_worlds[i]["milestones"].get(mk, -1) >= 0}
        for j in range(i + 1, len(raf_worlds)):
            mj = set(raf_worlds[j]["raf_molecules_end"])
            sj = {mk for mk in m_keys if raf_worlds[j]["milestones"].get(mk, -1) >= 0}
            raf_jacc_all.append(jaccard_sim(mi, mj))
            milestone_jacc_all.append(jaccard_sim(si, sj))

    # 4. Pre-RAF vs post-RAF discovery rate speedup
    raf_ignited = [w for w in worlds if w["milestones"].get("M3_raf", -1) >= 0]
    pre_r = [w["pre_raf_disc_rate"] for w in raf_ignited]
    post_r = [w["post_raf_disc_rate"] for w in raf_ignited]
    sp_r = [w["speedup_ratio"] for w in raf_ignited]
    if len(pre_r) >= 2 and not np.allclose(pre_r, post_r):
        res_b_acc = stats.wilcoxon(post_r, pre_r, alternative="two-sided")
        acc_p = float(res_b_acc.pvalue)
        acc_stat = float(res_b_acc.statistic)
    else:
        acc_p, acc_stat = 1.0, 0.0

    # 5. Edge-of-Chaos temperature sweep
    sweep_summary = []
    for sp in sweep["sweeps"]:
        sw = sp["worlds"]
        m3_r = sum(1 for w in sw if w["milestones"].get("M3_raf", -1) >= 0) / max(1, len(sw))
        m4_r = sum(1 for w in sw if w["milestones"].get("M4_explosion", -1) >= 0) / max(1, len(sw))
        m5_r = sum(1 for w in sw if w["milestones"].get("M5_hierarchy", -1) >= 0) / max(1, len(sw))
        sweep_summary.append({
            "temp": sp["temp"],
            "n_worlds": len(sw),
            "m3_raf_rate": m3_r,
            "m4_explosion_rate": m4_r,
            "m5_hierarchy_rate": m5_r,
            "raf_size_end": iqr_summary([w["raf_size_end"] for w in sw]),
            "max_poly_len_end": iqr_summary([w["max_poly_len_end"] for w in sw]),
            "cat_flux_frac_end": iqr_summary([w["cat_flux_frac_end"] for w in sw]),
        })
    peak_row = max(sweep_summary, key=lambda r: (r["m3_raf_rate"], r["m5_hierarchy_rate"], r["raf_size_end"]["mean"] or 0.0))

    # 6. Leave-one-out coverage curve (W=1..100) for missed high-specificity catalysts & long polymers
    cat_world_map: dict[str, set[int]] = {}
    poly10_world_map: dict[str, set[int]] = {}
    for i, w in enumerate(worlds):
        for c in w.get("high_cat_motifs_end", []):
            cat_world_map.setdefault(c, set()).add(i)
        for p in w.get("poly10_end", []):
            poly10_world_map.setdefault(p, set()).add(i)
    cat_cov_curve = hypergeom_coverage_curve(list(cat_world_map.values()), n_w)
    poly10_cov_curve = hypergeom_coverage_curve(list(poly10_world_map.values()), n_w)
    earth_missed_cats = [
        len(cat_world_map) - len(set(w.get("high_cat_motifs_end", [])))
        for w in worlds
    ]

    # 7. Controlled Transplants
    pairs = trans.get("pairs", [])
    u_p6 = np.array([p["new_poly6_ctrl"] for p in pairs], dtype=float)
    s_p6 = np.array([p["new_poly6_sham"] for p in pairs], dtype=float)
    a_p6 = np.array([p["new_poly6_alien"] for p in pairs], dtype=float)

    u_raf = np.array([p["ctrl_unmodified"]["raf_size_end"] for p in pairs], dtype=float)
    s_raf = np.array([p["ctrl_sham"]["raf_size_end"] for p in pairs], dtype=float)
    a_raf = np.array([p["treat_alien"]["raf_size_end"] for p in pairs], dtype=float)

    u_flux = np.array([p["ctrl_unmodified"]["cat_flux_frac_end"] for p in pairs], dtype=float)
    s_flux = np.array([p["ctrl_sham"]["cat_flux_frac_end"] for p in pairs], dtype=float)
    a_flux = np.array([p["treat_alien"]["cat_flux_frac_end"] for p in pairs], dtype=float)

    u_len = np.array([p["ctrl_unmodified"]["max_poly_len_end"] for p in pairs], dtype=float)
    s_len = np.array([p["ctrl_sham"]["max_poly_len_end"] for p in pairs], dtype=float)
    a_len = np.array([p["treat_alien"]["max_poly_len_end"] for p in pairs], dtype=float)

    stats_dict = {
        "n_ensemble": n_w,
        "n_nocat": n_nc,
        "n_transplants": len(pairs),
        "config": ens["config"],
        "milestones": milestone_stats,
        "nocat_control": {
            "milestones": nc_milestones,
            "fisher_m3_p": float(p_m3_nocat),
            "fisher_m5_p": float(p_m5_nocat),
        },
        "convergence": {
            "n_raf_worlds": len(raf_worlds),
            "raf_mol_jaccard": iqr_summary(raf_jacc_all),
            "milestone_jaccard": iqr_summary(milestone_jacc_all),
        },
        "acceleration": {
            "n_raf_ignited": len(raf_ignited),
            "pre_raf_disc_rate": iqr_summary(pre_r),
            "post_raf_disc_rate": iqr_summary(post_r),
            "speedup_ratio": iqr_summary(sp_r),
            "wilcoxon_stat": acc_stat,
            "wilcoxon_p": acc_p,
        },
        "phase_sweep": {
            "peak_temp": peak_row["temp"],
            "points": sweep_summary,
        },
        "what_earth_missed": {
            "unique_high_cat_motifs": len(cat_world_map),
            "unique_poly10": len(poly10_world_map),
            "earth_missed_cat_count": iqr_summary(earth_missed_cats),
            "w1_cat_missed_fraction": cat_cov_curve[0]["expected_missed"] if cat_cov_curve else None,
            "cat_coverage_curve": cat_cov_curve,
            "poly10_coverage_curve": poly10_cov_curve,
        },
        "transplants": {
            "new_poly6": {
                "unmodified": iqr_summary(u_p6),
                "sham": iqr_summary(s_p6),
                "alien": iqr_summary(a_p6),
                "alien_vs_unmod": paired_and_unpaired_tests(a_p6, u_p6),
                "alien_vs_sham": paired_and_unpaired_tests(a_p6, s_p6),
                "sham_vs_unmod": paired_and_unpaired_tests(s_p6, u_p6),
            },
            "raf_size_end": {
                "unmodified": iqr_summary(u_raf),
                "sham": iqr_summary(s_raf),
                "alien": iqr_summary(a_raf),
                "alien_vs_unmod": paired_and_unpaired_tests(a_raf, u_raf),
                "alien_vs_sham": paired_and_unpaired_tests(a_raf, s_raf),
            },
            "cat_flux_frac_end": {
                "unmodified": iqr_summary(u_flux),
                "sham": iqr_summary(s_flux),
                "alien": iqr_summary(a_flux),
                "alien_vs_unmod": paired_and_unpaired_tests(a_flux, u_flux),
                "alien_vs_sham": paired_and_unpaired_tests(a_flux, s_flux),
            },
            "max_poly_len_end": {
                "unmodified": iqr_summary(u_len),
                "sham": iqr_summary(s_len),
                "alien": iqr_summary(a_len),
                "alien_vs_unmod": paired_and_unpaired_tests(a_len, u_len),
                "alien_vs_sham": paired_and_unpaired_tests(a_len, s_len),
            },
        },
    }

    raw_cache = {
        "ens": ens,
        "nocat": nocat,
        "sweep": sweep,
        "trans": trans,
        "raf_jacc": raf_jacc_all,
        "milestone_jacc": milestone_jacc_all,
        "pre_r": pre_r,
        "post_r": post_r,
        "u_p6": u_p6.tolist(),
        "s_p6": s_p6.tolist(),
        "a_p6": a_p6.tolist(),
        "u_raf": u_raf.tolist(),
        "s_raf": s_raf.tolist(),
        "a_raf": a_raf.tolist(),
        "u_flux": u_flux.tolist(),
        "s_flux": s_flux.tolist(),
        "a_flux": a_flux.tolist(),
    }
    return stats_dict, raw_cache


# ---------------------------------------------------------------------------
# Figures 1-5
# ---------------------------------------------------------------------------

def plot_fig1_edge_of_chaos(ua_stats: dict, ub_stats: dict) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # --- Panel A: Universe A Mutation Rate Sweep ---
    pts_a = ua_stats["phase_sweep"]["points"]
    # Plot index-spaced categorical x-axis so mu=0 sits cleanly alongside log-spaced rates
    x_idx = np.arange(len(pts_a))
    mus = [p["mut_rate"] for p in pts_a]
    t3_rates = [p["tier3plus_discovery_rate"] * 100.0 for p in pts_a]
    mean_tasks = [p["distinct_tasks_end"]["mean"] or 0.0 for p in pts_a]
    surv_rates = [p["survival_rate"] * 100.0 for p in pts_a]

    # Shade regions
    ax1.axvspan(-0.4, 1.5, color="#DBEAFE", alpha=0.55, zorder=1)
    peak_i = int(np.argmax([p["distinct_tasks_end"]["mean"] or 0.0 for p in pts_a]))
    ax1.axvspan(max(1.5, peak_i - 1.5), min(len(pts_a) - 1.5, peak_i + 1.5), color="#D1FAE5", alpha=0.55, zorder=1)
    ax1.axvspan(len(pts_a) - 3.5, len(pts_a) - 0.5, color="#FEE2E2", alpha=0.55, zorder=1)

    l1, = ax1.plot(x_idx, t3_rates, "o-", color=PALETTE["blue"], lw=2.2, label="Tier 3+ Discovery Rate (%)")
    l2, = ax1.plot(x_idx, surv_rates, "s--", color=PALETTE["gray"], lw=1.6, alpha=0.85, label="World Survival Rate (%)")
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l3, = ax1_r.plot(x_idx, mean_tasks, "^-", color=PALETTE["orange"], lw=2.0, label="Mean Distinct Tasks / World")

    ax1.set_xticks(x_idx)
    ax1.set_xticklabels([f"{m:g}" for m in mus], rotation=38, ha="right", fontsize=8.2)
    ax1.set_xlabel(r"Per-Instruction Copy Mutation Rate $\mu$")
    ax1.set_ylabel("Discovery / Survival Rate (%)", color=PALETTE["blue"])
    ax1_r.set_ylabel("Mean Distinct Tasks at End", color=PALETTE["orange"])
    ax1.set_ylim(-4, 124)
    ax1_r.set_ylim(0, max(1.0, max(mean_tasks) * 1.25))
    ax1.set_title("A. Universe A: Frozen Clonality vs. Eigen Meltdown")

    ax1.annotate(
        f"Goldilocks Peak ($\\mu^* = {mus[peak_i]:g}$)",
        xy=(peak_i, t3_rates[peak_i]),
        xytext=(peak_i - 1.1, 114),
        fontsize=8.2, fontweight="bold", color=PALETTE["green"],
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["green"], alpha=0.95),
    )
    ax1.text(0.4, 114, "Frozen", fontsize=8.2, color=PALETTE["blue"], ha="center", va="center", fontweight="bold")
    ax1.text(len(pts_a) - 1.5, 114, "Meltdown", fontsize=8.2, color=PALETTE["red"], ha="center", va="center", fontweight="bold")

    lines_a = [l1, l2, l3]
    ax1.legend(lines_a, [l.get_label() for l in lines_a], loc="center left", fontsize=8.0)

    # --- Panel B: Universe B Temperature Sweep ---
    pts_b = ub_stats["phase_sweep"]["points"]
    xb_idx = np.arange(len(pts_b))
    temps = [p["temp"] for p in pts_b]
    m3_rates = [p["m3_raf_rate"] * 100.0 for p in pts_b]
    m5_rates = [p["m5_hierarchy_rate"] * 100.0 for p in pts_b]
    mean_raf = [p["raf_size_end"]["mean"] or 0.0 for p in pts_b]

    peak_b = max(range(len(pts_b)), key=lambda i: (pts_b[i]["m3_raf_rate"], pts_b[i]["m5_hierarchy_rate"], pts_b[i]["raf_size_end"]["mean"] or 0.0))
    ax2.axvspan(-0.4, 1.5, color="#DBEAFE", alpha=0.55, zorder=1)
    ax2.axvspan(max(1.5, peak_b - 1.5), min(len(pts_b) - 1.5, peak_b + 1.5), color="#D1FAE5", alpha=0.55, zorder=1)
    ax2.axvspan(len(pts_b) - 3.5, len(pts_b) - 0.5, color="#FEE2E2", alpha=0.55, zorder=1)

    r1, = ax2.plot(xb_idx, m3_rates, "o-", color=PALETTE["blue"], lw=2.2, label="M3 RAF Ignition Rate (%)")
    r2, = ax2.plot(xb_idx, m5_rates, "s--", color=PALETTE["purple"], lw=1.8, label="M5 Hierarchy Rate (%)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    r3, = ax2_r.plot(xb_idx, mean_raf, "^-", color=PALETTE["orange"], lw=2.0, label="Mean Active RAF Size")

    ax2.set_xticks(xb_idx)
    ax2.set_xticklabels([f"{t:.2f}" for t in temps], rotation=38, ha="right", fontsize=8.2)
    ax2.set_xlabel("Arrhenius Temperature $T$ (dimensionless)")
    ax2.set_ylabel("Milestone Rate (%)", color=PALETTE["blue"])
    ax2_r.set_ylabel("Mean RAF Size (reactions)", color=PALETTE["orange"])
    ax2.set_ylim(-4, 124)
    ax2_r.set_ylim(0, max(1.0, max(mean_raf) * 1.25))
    ax2.set_title("B. Universe B: Kinetic Freeze vs. Thermal Dissociation")

    ax2.annotate(
        f"Goldilocks Peak ($T^* = {temps[peak_b]:.2f}$)",
        xy=(peak_b, m3_rates[peak_b]),
        xytext=(peak_b, 114),
        fontsize=8.2, fontweight="bold", color=PALETTE["green"],
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=PALETTE["green"], lw=1.2),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["green"], alpha=0.95),
    )
    ax2.text(0.4, 114, "Ice", fontsize=8.2, color=PALETTE["blue"], ha="center", va="center", fontweight="bold")
    ax2.text(len(pts_b) - 1.8, 114, "Thermal Melt", fontsize=8.2, color=PALETTE["red"], ha="center", va="center", fontweight="bold")

    lines_b = [r1, r2, r3]
    ax2.legend(lines_b, [l.get_label() for l in lines_b], loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.8)

    fig.suptitle("Edge-of-Chaos Phase Transitions in Both Minimal Universes (N=16 worlds per parameter)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(BRAIN_DIR / "fig1_edge_of_chaos.png", dpi=300)
    plt.close(fig)


def plot_fig2_what_not_when(ua_stats: dict, ua_raw: dict, ub_stats: dict, ub_raw: dict) -> None:
    setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
    ax_a1, ax_a2 = axes[0]
    ax_b1, ax_b2 = axes[1]

    # --- Panel A1: Universe A Discovery Timing ("When") across Tiers 1-4 ---
    ens_a = ua_raw["ens"]
    tier_labels = []
    tier_timings = []
    tier_colors = [PALETTE["sky"], PALETTE["green"], PALETTE["amber"], PALETTE["orange"]]
    for tr in [1, 2, 3, 4]:
        ts = ua_stats["tier_stats"][f"tier_{tr}"]
        t_names = ts["tasks"]
        times = []
        for w in ens_a["worlds"]:
            vals = [w["first_discovery_update"][t] for t in t_names if w["first_discovery_update"].get(t, -1) >= 0]
            if vals:
                times.append(min(vals))
        tier_timings.append(times)
        tier_labels.append(f"Tier {tr}\n({ts['discovered_worlds']}/{ua_stats['n_ensemble']} worlds)")

    bp_a = ax_a1.boxplot(
        [t if len(t) else [np.nan] for t in tier_timings],
        orientation="horizontal", patch_artist=True, widths=0.52, showfliers=False,
        medianprops=dict(color=PALETTE["dark"], lw=2.0),
    )
    for patch, col in zip(bp_a["boxes"], tier_colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    rng = np.random.default_rng(42)
    for idx, (times, col) in enumerate(zip(tier_timings, tier_colors), start=1):
        if times:
            jit = rng.normal(0, 0.08, size=len(times))
            ax_a1.scatter(times, np.full(len(times), idx) + jit, s=14, alpha=0.65, color=col, edgecolor="none", zorder=3)
    ax_a1.set_yticks([1, 2, 3, 4])
    ax_a1.set_yticklabels(tier_labels, fontsize=8.8)
    ax_a1.set_xlabel("First Discovery Time (updates)")
    ax_a1.set_title("A1. Universe A: Wide \"When\" Variance Across Ordered Tiers")

    # --- Panel A2: Universe A Convergent Function ("What") vs Divergent Genomes ---
    lev_all = ua_raw["lev_all"]
    lev_shared = ua_raw["lev_shared"]
    func_j = ua_raw["func_jacc"]
    box_data_a = [
        lev_all if lev_all else [0.0],
        lev_shared if lev_shared else [0.0],
        func_j if func_j else [0.0],
    ]
    bp_a2 = ax_a2.boxplot(
        box_data_a, patch_artist=True, widths=0.48, showfliers=False,
        medianprops=dict(color=PALETTE["dark"], lw=2.0),
    )
    for patch, col in zip(bp_a2["boxes"], [PALETTE["gray"], PALETTE["blue"], PALETTE["green"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    ax_a2.set_xticks([1, 2, 3])
    ax_a2.set_xticklabels([
        f"Genome Sim.\n(All T3+ Pairs\nn={len(lev_all)})",
        f"Genome Sim.\n(Shared Task\nn={len(lev_shared)})",
        f"Functional\nTask Jaccard\n(n={len(func_j)})",
    ], fontsize=8.5)
    ax_a2.set_ylim(-0.05, 1.08)
    ax_a2.set_ylabel("Pairwise Similarity (0 to 1)")
    ax_a2.set_title("A2. Universe A: Divergent Genomes, Convergent \"What\"")
    abl = ua_stats["ablation_no_stepping"]
    ax_a2.text(
        0.97, 0.96,
        f"Stepping-Stone Ablation:\n"
        f"Std T3+: {abl['standard_t3plus_count']}/{ua_stats['n_ensemble']} ({abl['standard_t3plus_rate']*100:.0f}%)\n"
        f"No-Step T3+: {abl['ablation_t3plus_count']}/{ua_stats['n_ablation']} ({abl['ablation_t3plus_rate']*100:.0f}%)\n"
        f"Fisher p = {fmt_p(abl['fisher_t3plus_p'])}",
        transform=ax_a2.transAxes, ha="right", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=PALETTE["blue"], alpha=0.92),
    )

    # --- Panel B1: Universe B Milestone Timing ("When") ---
    ens_b = ub_raw["ens"]
    m_keys = ["M1_polymer", "M2_catalysis", "M3_raf", "M4_explosion", "M5_hierarchy"]
    m_short = ["M1 Polymer", "M2 Catalysis", "M3 RAF", "M4 Explosion", "M5 Hierarchy"]
    m_cols = [PALETTE["sky"], PALETTE["blue"], PALETTE["green"], PALETTE["amber"], PALETTE["orange"]]
    m_timings = []
    m_labels = []
    for mk, ms in zip(m_keys, m_short):
        st = ub_stats["milestones"][mk]
        ts = [w["milestones"][mk] for w in ens_b["worlds"] if w["milestones"].get(mk, -1) >= 0]
        m_timings.append(ts)
        m_labels.append(f"{ms}\n({st['count']}/{ub_stats['n_ensemble']})")

    bp_b = ax_b1.boxplot(
        [t if len(t) else [np.nan] for t in m_timings],
        orientation="horizontal", patch_artist=True, widths=0.52, showfliers=False,
        medianprops=dict(color=PALETTE["dark"], lw=2.0),
    )
    for patch, col in zip(bp_b["boxes"], m_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.55)
    for idx, (times, col) in enumerate(zip(m_timings, m_cols), start=1):
        if times:
            jit = rng.normal(0, 0.08, size=len(times))
            ax_b1.scatter(times, np.full(len(times), idx) + jit, s=14, alpha=0.65, color=col, edgecolor="none", zorder=3)
    ax_b1.set_yticks([1, 2, 3, 4, 5])
    ax_b1.set_yticklabels(m_labels, fontsize=8.5)
    ax_b1.set_xlabel("Milestone First Achievement (reaction steps)")
    ax_b1.set_title("B1. Universe B: Stochastic \"When\" Across M1–M5 Ladder")

    # --- Panel B2: Universe B RAF Molecule Overlap vs Milestone Convergence ---
    rj = ub_raw["raf_jacc"]
    mj = ub_raw["milestone_jacc"]
    bp_b2 = ax_b2.boxplot(
        [rj if rj else [0.0], mj if mj else [0.0]],
        patch_artist=True, widths=0.45, showfliers=False,
        medianprops=dict(color=PALETTE["dark"], lw=2.0),
    )
    for patch, col in zip(bp_b2["boxes"], [PALETTE["orange"], PALETTE["green"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    ax_b2.set_xticks([1, 2])
    ax_b2.set_xticklabels([
        f"RAF Molecule Jaccard\n(n={len(rj)} pairs)",
        f"Milestone \"What\" Jaccard\n(n={len(mj)} pairs)",
    ], fontsize=8.8)
    ax_b2.set_ylim(-0.05, 1.08)
    ax_b2.set_ylabel("Pairwise Jaccard Similarity (0 to 1)")
    ax_b2.set_title("B2. Universe B: Distinct Chemistries, Convergent RAFs")

    nc = ub_stats["nocat_control"]
    ax_b2.text(
        0.04, 0.96,
        f"No-Catalysis Control (n={ub_stats['n_nocat']}):\n"
        f"Std M3 RAF: {ub_stats['milestones']['M3_raf']['count']}/{ub_stats['n_ensemble']} ({ub_stats['milestones']['M3_raf']['rate']*100:.0f}%)\n"
        f"No-Cat M3: {nc['milestones']['M3_raf']['count']}/{ub_stats['n_nocat']} ({nc['milestones']['M3_raf']['rate']*100:.0f}%)\n"
        f"Fisher p = {fmt_p(nc['fisher_m3_p'])}",
        transform=ax_b2.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=PALETTE["orange"], alpha=0.92),
    )

    fig.suptitle("Theorem 2: Unpredictable \"When\" vs. Convergent Functional \"What\" Across 100 Independent Worlds", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(BRAIN_DIR / "fig2_what_not_when_convergence.png", dpi=300)
    plt.close(fig)


def plot_fig3_acceleration_ratchet(ua_stats: dict, ua_raw: dict, ub_stats: dict, ub_raw: dict) -> None:
    setup_mpl()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2))

    # --- Panel A: Universe A Cumulative Discoveries + No-Stepping Ablation ---
    ens_a = ua_raw["ens"]
    abl_a = ua_raw["abl"]
    u_grid = np.asarray(ens_a["worlds"][0]["traj_updates"], dtype=float)
    std_mat = np.asarray([w["traj_cum_discoveries"] for w in ens_a["worlds"]], dtype=float)
    abl_mat = np.asarray([w["traj_cum_discoveries"] for w in abl_a["worlds"]], dtype=float)

    for row in std_mat[:40]:
        ax1.plot(u_grid / 1000.0, row, color=PALETTE["sky"], alpha=0.18, lw=0.8)
    q25, q50, q75 = np.percentile(std_mat, [25, 50, 75], axis=0)
    ax1.fill_between(u_grid / 1000.0, q25, q75, color=PALETTE["blue"], alpha=0.22, label="Standard IQR (n=100)")
    ax1.plot(u_grid / 1000.0, q50, color=PALETTE["blue"], lw=2.5, label="Standard Median")
    ax1.plot(u_grid / 1000.0, np.mean(std_mat, axis=0), color=PALETTE["blue"], ls=":", lw=1.8, label="Standard Mean")

    abl_q50 = np.median(abl_mat, axis=0)
    abl_mean = np.mean(abl_mat, axis=0)
    ax1.plot(u_grid / 1000.0, abl_mean, color=PALETTE["orange"], lw=2.2, ls="--", label=f"No-Stepping Ablation Mean (n={len(abl_mat)})")

    acc_a = ua_stats["acceleration"]
    ax1.text(
        0.04, 0.96,
        f"Pre- vs Post-Threshold Rate (/10k upd):\n"
        f"Pre med: {acc_a['pre_threshold_rate_per_10k']['median']:.2f}\n"
        f"Post med: {acc_a['post_threshold_rate_per_10k']['median']:.2f}\n"
        f"Speedup med: {acc_a['speedup_ratio']['median']:.2f}x\n"
        f"Wilcoxon p = {fmt_p(acc_a['wilcoxon_p'])}",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=PALETTE["blue"], alpha=0.93),
    )
    ax1.set_ylim(-0.4, 11.4)
    ax1.set_xlabel("Evolutionary Time (thousands of updates)")
    ax1.set_ylabel("Cumulative Distinct Tasks Discovered")
    ax1.set_title("A. Universe A: Cumulative Memory Ratchet")
    ax1.legend(loc="upper right", fontsize=8.0)

    # --- Panel B: Universe B Cumulative Novel Polymers + No-Catalysis Control ---
    ens_b = ub_raw["ens"]
    nc_b = ub_raw["nocat"]
    s_grid = np.asarray(ens_b["worlds"][0]["traj_steps"], dtype=float)
    b_mat = np.asarray([w["traj_cum_poly6"] for w in ens_b["worlds"]], dtype=float)
    nc_mat = np.asarray([w["traj_cum_poly6"] for w in nc_b["worlds"]], dtype=float)

    for w in ens_b["worlds"][:45]:
        col = PALETTE["green"] if w["milestones"].get("M3_raf", -1) >= 0 else PALETTE["gray"]
        ax2.plot(s_grid / 1000.0, w["traj_cum_poly6"], color=col, alpha=0.16, lw=0.8)
    bq25, bq50, bq75 = np.percentile(b_mat, [25, 50, 75], axis=0)
    ax2.fill_between(s_grid / 1000.0, bq25, bq75, color=PALETTE["green"], alpha=0.22, label="Catalytic IQR (n=100)")
    ax2.plot(s_grid / 1000.0, bq50, color=PALETTE["green"], lw=2.5, label="Catalytic Median")
    ax2.plot(s_grid / 1000.0, np.mean(nc_mat, axis=0), color=PALETTE["red"], lw=2.2, ls="--", label=f"No-Catalysis Control Mean (n={len(nc_mat)})")

    acc_b = ub_stats["acceleration"]
    ax2.text(
        0.04, 0.96,
        f"RAF-Ignited Worlds (n={acc_b['n_raf_ignited']}):\n"
        f"Pre-RAF rate med: {acc_b['pre_raf_disc_rate']['median']:.4f}\n"
        f"Post-RAF rate med: {acc_b['post_raf_disc_rate']['median']:.4f}\n"
        f"Speedup med: {acc_b['speedup_ratio']['median']:.2f}x\n"
        f"Wilcoxon p = {fmt_p(acc_b['wilcoxon_p'])}",
        transform=ax2.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec=PALETTE["green"], alpha=0.93),
    )
    ax2.set_xlabel("Reaction Time (thousands of steps)")
    ax2.set_ylabel("Cumulative Novel Length-6+ Polymers")
    ax2.set_title("B. Universe B: RAF Autocatalytic Ignition Ratchet")
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.suptitle("Theorem 3: Combinatorial Acceleration Ratchet & Negative Controls", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(BRAIN_DIR / "fig3_acceleration_ratchet.png", dpi=300)
    plt.close(fig)


def plot_fig4_missed_and_transplant(ua_stats: dict, ua_raw: dict, ub_stats: dict, ub_raw: dict) -> None:
    setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.8))
    ax_a1, ax_b1 = axes[0]
    ax_a2, ax_b2 = axes[1]

    # --- Top-Left: Universe A Coverage Curve W=1..100 ---
    cov_a = ua_stats["what_earth_missed"]["coverage_curve"]
    eff_a = ua_stats["what_earth_missed"]["efficiency_coverage_curve"]
    ws_a = [c["w"] for c in cov_a]
    ax_a1.plot(ws_a, [c["expected_coverage"] * 100 for c in cov_a], color=PALETTE["blue"], lw=2.4, label="Task Discovery Coverage (%)")
    ax_a1.plot(ws_a, [c["expected_coverage"] * 100 for c in eff_a], color=PALETTE["green"], lw=2.0, ls="--", label="High-Efficiency Solution Coverage (%)")
    w1_a = cov_a[0]["expected_coverage"] * 100
    w10_a = cov_a[min(9, len(cov_a) - 1)]["expected_coverage"] * 100
    ax_a1.scatter([1, 10], [w1_a, w10_a], color=PALETTE["orange"], s=45, zorder=5)
    ax_a1.annotate(
        f"W=1 (Earth alone):\n{w1_a:.1f}% covered\n({100-w1_a:.1f}% missed)",
        xy=(1, w1_a), xytext=(14, max(12, w1_a - 18)),
        fontsize=8.2, arrowprops=dict(arrowstyle="->", color=PALETTE["orange"]),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["orange"], alpha=0.92),
    )
    ax_a1.set_xlabel("Number of Parallel Worlds Sampled (W)")
    ax_a1.set_ylabel("Expected Multiverse Coverage (%)")
    ax_a1.set_ylim(0, 105)
    ax_a1.set_title("A1. Universe A: \"What Earth Missed\" Recovery Curve")
    ax_a1.legend(loc="lower right", fontsize=8.2)

    # --- Top-Right: Universe B Coverage Curve W=1..100 ---
    cov_b = ub_stats["what_earth_missed"]["cat_coverage_curve"]
    p10_b = ub_stats["what_earth_missed"]["poly10_coverage_curve"]
    ws_b = [c["w"] for c in cov_b]
    ax_b1.plot(ws_b, [c["expected_coverage"] * 100 for c in cov_b], color=PALETTE["orange"], lw=2.4, label=f"High-Specificity Catalysts (n={ub_stats['what_earth_missed']['unique_high_cat_motifs']})")
    if p10_b and ub_stats["what_earth_missed"]["unique_poly10"] > 0:
        ax_b1.plot(ws_b, [c["expected_coverage"] * 100 for c in p10_b], color=PALETTE["purple"], lw=2.0, ls="--", label=f"Length-10+ Polymers (n={ub_stats['what_earth_missed']['unique_poly10']})")
    w1_b = cov_b[0]["expected_coverage"] * 100 if cov_b else 0.0
    ax_b1.scatter([1], [w1_b], color=PALETTE["red"], s=45, zorder=5)
    ax_b1.annotate(
        f"W=1 (Earth alone):\n{w1_b:.1f}% covered\n({100-w1_b:.1f}% missed)",
        xy=(1, w1_b), xytext=(16, min(75, w1_b + 18)),
        fontsize=8.2, arrowprops=dict(arrowstyle="->", color=PALETTE["red"]),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=PALETTE["red"], alpha=0.92),
    )
    ax_b1.set_xlabel("Number of Parallel Worlds Sampled (W)")
    ax_b1.set_ylabel("Expected Multiverse Coverage (%)")
    ax_b1.set_ylim(0, 105)
    ax_b1.set_title("B1. Universe B: Missed Catalytic Motifs Recovery Curve")
    ax_b1.legend(loc="lower right", fontsize=8.2)

    # --- Bottom-Left: Universe A Controlled Transplants ---
    tr_a = ua_stats["transplants"]
    u_m = np.log10(np.maximum(1.0, np.asarray(ua_raw["u_merit"])))
    s_m = np.log10(np.maximum(1.0, np.asarray(ua_raw["s_merit"])))
    a_m = np.log10(np.maximum(1.0, np.asarray(ua_raw["a_merit"])))
    bp_ta = ax_a2.boxplot([u_m, s_m, a_m], patch_artist=True, widths=0.48, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for patch, col in zip(bp_ta["boxes"], [PALETTE["gray"], PALETTE["sky"], PALETTE["green"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    rng = np.random.default_rng(7)
    for idx, arr in enumerate([u_m, s_m, a_m], start=1):
        ax_a2.scatter(np.full(len(arr), idx) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.6, color=PALETTE["dark"], zorder=3)
    ax_a2.set_xticks([1, 2, 3])
    ax_a2.set_xticklabels([
        f"Unmodified\n(med={tr_a['max_merit']['unmodified']['median']:.0f})",
        f"Sham Control\n(med={tr_a['max_merit']['sham']['median']:.0f})",
        f"Alien Transplant\n(med={tr_a['max_merit']['alien']['median']:.0f})",
    ], fontsize=8.5)
    ax_a2.set_ylabel(r"$\log_{10}(\mathrm{Max\ Merit\ at\ End})$")
    ax_a2.set_title(f"A2. Universe A Transplant Lab (n={ua_stats['n_transplants']} pairs)")
    ax_a2.text(
        0.97, 0.04,
        f"Persistence: {tr_a['persistence_rate']*100:.0f}% pairs\n"
        f"Merit Wilcoxon p:\n"
        f"  Alien vs Unmod: {fmt_p(tr_a['max_merit']['alien_vs_unmod']['wilcoxon_p'])}\n"
        f"  Alien vs Sham: {fmt_p(tr_a['max_merit']['alien_vs_sham']['wilcoxon_p'])}\n"
        f"Tasks Wilcoxon p:\n"
        f"  Alien vs Sham: {fmt_p(tr_a['distinct_tasks']['alien_vs_sham']['wilcoxon_p'])}",
        transform=ax_a2.transAxes, ha="right", va="bottom", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["green"], alpha=0.95),
    )

    # --- Bottom-Right: Universe B Controlled Transplants ---
    tr_b = ub_stats["transplants"]
    u_p6 = np.asarray(ub_raw["u_p6"])
    s_p6 = np.asarray(ub_raw["s_p6"])
    a_p6 = np.asarray(ub_raw["a_p6"])
    bp_tb = ax_b2.boxplot([u_p6, s_p6, a_p6], patch_artist=True, widths=0.48, showfliers=False, medianprops=dict(color=PALETTE["dark"], lw=2.0))
    for patch, col in zip(bp_tb["boxes"], [PALETTE["gray"], PALETTE["sky"], PALETTE["orange"]]):
        patch.set_facecolor(col)
        patch.set_alpha(0.6)
    for idx, arr in enumerate([u_p6, s_p6, a_p6], start=1):
        ax_b2.scatter(np.full(len(arr), idx) + rng.normal(0, 0.06, len(arr)), arr, s=16, alpha=0.6, color=PALETTE["dark"], zorder=3)
    ax_b2.set_xticks([1, 2, 3])
    ax_b2.set_xticklabels([
        f"Unmodified\n(med={tr_b['new_poly6']['unmodified']['median']:.0f})",
        f"Sham Control\n(med={tr_b['new_poly6']['sham']['median']:.0f})",
        f"Alien Catalyst\n(med={tr_b['new_poly6']['alien']['median']:.0f})",
    ], fontsize=8.5)
    ax_b2.set_ylabel("Post-Split Novel Length-6+ Polymers")
    ax_b2.set_title(f"B2. Universe B Transplant Lab (n={ub_stats['n_transplants']} pairs)")
    ax_b2.text(
        0.04, 0.96,
        f"New Poly6 Wilcoxon p:\n"
        f"  Alien vs Unmod: {fmt_p(tr_b['new_poly6']['alien_vs_unmod']['wilcoxon_p'])}\n"
        f"  Alien vs Sham: {fmt_p(tr_b['new_poly6']['alien_vs_sham']['wilcoxon_p'])}\n"
        f"RAF Size Alien vs Sham p:\n"
        f"  {fmt_p(tr_b['raf_size_end']['alien_vs_sham']['wilcoxon_p'])}",
        transform=ax_b2.transAxes, ha="left", va="top", fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=PALETTE["orange"], alpha=0.93),
    )

    fig.suptitle("Theorem 4: Path-Dependent Missed Discoveries & Controlled Cross-World Transplants", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(BRAIN_DIR / "fig4_what_earth_missed_transplant.png", dpi=300)
    plt.close(fig)


def plot_fig5_nested_worlds(out_path: Path | None = None) -> dict[str, Any]:
    """Generate Figure 5: Theorem 5 Thermodynamic & Information-Theoretic Finite Ceiling."""
    setup_mpl()
    if out_path is None:
        out_path = BRAIN_DIR / "fig5_nested_worlds_bound.png"

    bmin_exp = 6.0
    bmin = 10.0 ** bmin_exp
    gammas = [
        (10.0, r"$\gamma = 10^1$ (near-reversible / sparse)", PALETTE["blue"], "-"),
        (100.0, r"$\gamma = 10^2$ (optimistic VM overhead)", PALETTE["green"], "-"),
        (1000.0, r"$\gamma = 10^3$ (typical digital interpreter)", PALETTE["amber"], "-"),
        (1e6, r"$\gamma = 10^6$ (full physics / chemistry emulator)", PALETTE["orange"], "-"),
    ]

    exps = np.linspace(6.0, 124.0, 1181)
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    d_min_overhead = np.floor(np.maximum(0.0, exps - bmin_exp) / 1.0)
    ax.fill_between(exps, d_min_overhead, 128, color="#F3F4F6", alpha=0.85, zorder=1)
    ax.axvspan(120.0, 124.0, color="#FEE2E2", alpha=0.55, zorder=1)

    for gamma, label, color, ls in gammas:
        log_g = math.log10(gamma)
        d_vals = np.floor(np.maximum(0.0, exps - bmin_exp) / log_g)
        ax.step(exps, d_vals, where="post", label=label, color=color, lw=2.3, ls=ls, zorder=3)
        d120 = d_max_bound(1e120, bmin, gamma)
        ax.scatter([120.0], [d120], color=color, s=42, zorder=5, edgecolor="white", linewidth=0.8)
        ax.annotate(
            f"$D_{{\\max}}={d120}$",
            xy=(120.0, d120),
            xytext=(113.5, d120 + 3.5),
            fontsize=8.5,
            fontweight="bold",
            color=color,
            ha="right",
            va="bottom",
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.7),
            zorder=6,
        )

    budgets = [
        (24.0, "Classical\nSupercomputer\n(~$10^{24}$ ops)", 74, PALETTE["gray"], "center"),
        (42.0, "Planetary\nBudget\n(~$10^{42}$ ops)", 80, PALETTE["gray"], "center"),
        (58.0, "Dyson-Sphere /\nStellar\n(~$10^{58}$ ops)", 86, PALETTE["gray"], "center"),
        (120.0, "Observable-Universe\nLloyd / Bekenstein Ceiling\n(~$10^{120}$ ops)", 82, PALETTE["red"], "right"),
    ]
    for bx, btitle, by, bcol, ha_align in budgets:
        ax.axvline(bx, color=bcol, ls="--", lw=1.4, alpha=0.85, zorder=2)
        x_txt = bx - 1.4 if ha_align == "right" else bx
        ax.text(
            x_txt, by, btitle,
            ha=ha_align, va="center",
            fontsize=8.5,
            fontweight="bold" if bx >= 115 else "normal",
            color=bcol,
            bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=bcol, alpha=0.95, lw=0.9),
            zorder=6,
        )

    table_lines = [
        r"Exact $D_{\max}$ ($B_{\min}=10^6$ ops):",
        f"  {'Budget':<14} {'γ=10':>4} {'10²':>4} {'10³':>4} {'10⁶':>4}",
        f"  {'Supercomp 10²⁴':<14} {d_max_bound(1e24,bmin,10):>4} {d_max_bound(1e24,bmin,100):>4} {d_max_bound(1e24,bmin,1000):>4} {d_max_bound(1e24,bmin,1e6):>4}",
        f"  {'Planetary 10⁴²':<14} {d_max_bound(1e42,bmin,10):>4} {d_max_bound(1e42,bmin,100):>4} {d_max_bound(1e42,bmin,1000):>4} {d_max_bound(1e42,bmin,1e6):>4}",
        f"  {'Stellar 10⁵⁸':<14} {d_max_bound(1e58,bmin,10):>4} {d_max_bound(1e58,bmin,100):>4} {d_max_bound(1e58,bmin,1000):>4} {d_max_bound(1e58,bmin,1e6):>4}",
        f"  {'Universe 10¹²⁰':<14} {d_max_bound(1e120,bmin,10):>4} {d_max_bound(1e120,bmin,100):>4} {d_max_bound(1e120,bmin,1000):>4} {d_max_bound(1e120,bmin,1e6):>4}",
    ]
    ax.text(
        8.5, 57.0, "\n".join(table_lines),
        fontfamily="DejaVu Sans Mono",
        fontsize=7.8,
        color=PALETTE["dark"],
        va="top",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#CBD5E1", alpha=0.95, lw=1.0),
        zorder=6,
    )

    ax.set_xlim(6, 124)
    ax.set_ylim(0, 125)
    ax.set_xticks([10, 24, 42, 58, 80, 100, 120])
    ax.set_xticklabels([r"$10^{10}$", r"$10^{24}$", r"$10^{42}$", r"$10^{58}$", r"$10^{80}$", r"$10^{100}$", r"$10^{120}$"])
    ax.set_xlabel(r"Host Operational Budget $B_0$ (elementary irreversible operations, log scale)")
    ax.set_ylabel(r"Maximum Nesting Depth $D_{\max}$ (simulation levels)")
    ax.set_title(
        r"Theorem 5: Finite Thermodynamic Ceiling on Nested Simulated Worlds" "\n"
        r"$D_{\max} = \lfloor \log(B_0 / B_{\min}) / \log(\gamma) \rfloor < \infty$  ($B_{\min} = 10^6$ ops; Landauer + Lloyd/Bekenstein Bound)",
        pad=10,
    )
    ax.legend(loc="upper left", fontsize=8.6, title="Per-level simulation overhead $\\gamma$", title_fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)

    return {
        "bmin_ops": bmin,
        "budgets_ops": {"supercomputer": 1e24, "planetary": 1e42, "stellar": 1e58, "universe_lloyd": 1e120},
        "d_max_table": {
            str(int(g)): {
                bname: d_max_bound(bval, bmin, g)
                for bname, bval in [("supercomputer", 1e24), ("planetary", 1e42), ("stellar", 1e58), ("universe_lloyd", 1e120)]
            }
            for g in [10, 100, 1000, 1000000]
        },
    }


def embed_into_html(summary_stats: dict[str, Any], ua_raw: dict[str, Any], ub_raw: dict[str, Any]) -> None:
    if not HTML_PATH.exists():
        raise FileNotFoundError(f"Missing HTML template at {HTML_PATH}")

    ua_replay = load_json(RESULTS_DIR / "ua_replay_world.json")
    ub_replay = load_json(RESULTS_DIR / "ub_replay_world.json")

    # Compact trajectories so HTML remains fast & crisp (< ~2-3 MB)
    ua_traj = {
        "updates": ua_raw["ens"]["worlds"][0]["traj_updates"],
        "std_cum": [w["traj_cum_discoveries"] for w in ua_raw["ens"]["worlds"]],
        "abl_cum": [w["traj_cum_discoveries"] for w in ua_raw["abl"]["worlds"]],
        "first_disc_by_tier": {
            str(tr): [
                min([w["first_discovery_update"][t] for t in summary_stats["universe_a"]["tier_stats"][f"tier_{tr}"]["tasks"] if w["first_discovery_update"].get(t, -1) >= 0], default=-1)
                for w in ua_raw["ens"]["worlds"]
            ]
            for tr in [1, 2, 3, 4]
        },
    }
    ub_traj = {
        "steps": ub_raw["ens"]["worlds"][0]["traj_steps"],
        "std_poly6": [w["traj_cum_poly6"] for w in ub_raw["ens"]["worlds"]],
        "nocat_poly6": [w["traj_cum_poly6"] for w in ub_raw["nocat"]["worlds"]],
        "milestones_by_world": [w["milestones"] for w in ub_raw["ens"]["worlds"]],
    }
    transplant_raw = {
        "ua": {
            "u_merit": ua_raw["u_merit"], "s_merit": ua_raw["s_merit"], "a_merit": ua_raw["a_merit"],
            "u_tasks": ua_raw["u_tasks"], "s_tasks": ua_raw["s_tasks"], "a_tasks": ua_raw["a_tasks"],
        },
        "ub": {
            "u_p6": ub_raw["u_p6"], "s_p6": ub_raw["s_p6"], "a_p6": ub_raw["a_p6"],
            "u_raf": ub_raw["u_raf"], "s_raf": ub_raw["s_raf"], "a_raf": ub_raw["a_raf"],
        },
    }

    payload = {
        "summary": summary_stats,
        "ua_replay": ua_replay,
        "ub_replay": ub_replay,
        "ua_traj": ua_traj,
        "ub_traj": ub_traj,
        "transplants": transplant_raw,
    }
    json_str = json.dumps(payload, separators=(",", ":"))

    html = HTML_PATH.read_text(encoding="utf-8")
    marker = "const EMBEDDED_DATA = /*__EMBEDDED_DATA__*/ null;"
    if marker in html:
        html = html.replace(marker, f"const EMBEDDED_DATA = {json_str};", 1)
    else:
        # Idempotent re-injection if re-run
        import re
        html, n_sub = re.subn(
            r"const EMBEDDED_DATA = .*?;\n",
            f"const EMBEDDED_DATA = {json_str};\n",
            html,
            count=1,
            flags=re.DOTALL,
        )
        if n_sub == 0:
            raise RuntimeError("Could not locate EMBEDDED_DATA slot in evolution_visualizer.html")

    HTML_PATH.write_text(html, encoding="utf-8")
    print(f"Embedded offline bundle into {HTML_PATH} ({len(html)/1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig5-only", action="store_true", help="Only render Figure 5 (Theorem 5)")
    args = parser.parse_args()

    t5_summary = plot_fig5_nested_worlds()
    print("Generated fig5_nested_worlds_bound.png")
    if args.fig5_only:
        return

    ua_stats, ua_raw = analyze_universe_a()
    ub_stats, ub_raw = analyze_universe_b()

    summary = {
        "theorem5": t5_summary,
        "universe_a": ua_stats,
        "universe_b": ub_stats,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Wrote {SUMMARY_PATH}")

    plot_fig1_edge_of_chaos(ua_stats, ub_stats)
    print("Generated fig1_edge_of_chaos.png")
    plot_fig2_what_not_when(ua_stats, ua_raw, ub_stats, ub_raw)
    print("Generated fig2_what_not_when_convergence.png")
    plot_fig3_acceleration_ratchet(ua_stats, ua_raw, ub_stats, ub_raw)
    print("Generated fig3_acceleration_ratchet.png")
    if not ua_stats["transplants"].get("pending"):
        plot_fig4_missed_and_transplant(ua_stats, ua_raw, ub_stats, ub_raw)
        print("Generated fig4_what_earth_missed_transplant.png")
    else:
        print("Skipped fig4_what_earth_missed_transplant.png (ua_transplants.json pending)")

    embed_into_html(summary, ua_raw, ub_raw)


if __name__ == "__main__":
    main()
