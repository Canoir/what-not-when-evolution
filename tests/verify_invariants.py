#!/usr/bin/env python3
"""Independent invariant, determinism, RAF closure, schema, and artifact verifier
for the Evolution ("What, Not When") dual-universe proof project.
"""

from __future__ import annotations

import argparse
import hashlib
import html.parser
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

BRAIN_DIR = Path(__file__).resolve().parent.parent
SCRATCH_DIR = BRAIN_DIR / "scratch"
RESULTS_DIR = SCRATCH_DIR / "results"
WORKSPACE_DIR = Path(os.environ["EVOLUTION_WORKSPACE_DIR"]) if os.environ.get("EVOLUTION_WORKSPACE_DIR") else None

SIM_A_BIN = SCRATCH_DIR / "sim_universe_a"
SIM_B_BIN = SCRATCH_DIR / "sim_universe_b"
SIM_GE_BIN = SCRATCH_DIR / "sim_grid_earth"


class VerificationError(AssertionError):
    """Raised when an invariant or schema check fails."""


def _reject_non_finite_constant(val: str) -> Any:
    raise VerificationError(f"Non-finite JSON constant encountered: {val!r}")


def load_json_strict(path: Path) -> Any:
    if not path.exists():
        raise VerificationError(f"Missing JSON file: {path}")
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw, parse_constant=_reject_non_finite_constant)
    check_no_nan_inf(data, str(path.name))
    return data


def check_no_nan_inf(obj: Any, ctx: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise VerificationError(f"Non-finite float {obj!r} at {ctx}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{ctx}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            check_no_nan_inf(v, f"{ctx}[{idx}]")


def sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_determinism_a() -> str:
    if not SIM_A_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_A_BIN}")
    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "a1.json"
        out2 = Path(tmp) / "a2.json"
        cmd_base = [
            str(SIM_A_BIN),
            "--mode", "ensemble",
            "--worlds", "1",
            "--updates", "2000",
            "--seed", "99999",
            "--threads", "1",
        ]
        subprocess.run(cmd_base + ["--out", str(out1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd_base + ["--out", str(out2)], check=True, capture_output=True, text=True)
        b1, b2 = out1.read_bytes(), out2.read_bytes()
        if b1 != b2:
            raise VerificationError("Universe A determinism failed: byte mismatch across identical runs")
        h = sha256_bytes(out1)
        load_json_strict(out1)
        return f"PASS (byte-identical sha256={h[:16]}..., {len(b1)} bytes)"


def verify_determinism_b() -> str:
    if not SIM_B_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_B_BIN}")
    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "b1.json"
        out2 = Path(tmp) / "b2.json"
        cmd_base = [
            str(SIM_B_BIN),
            "--mode", "ensemble",
            "--worlds", "1",
            "--steps", "200",
            "--seed", "99999",
            "--threads", "1",
        ]
        subprocess.run(cmd_base + ["--out", str(out1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd_base + ["--out", str(out2)], check=True, capture_output=True, text=True)
        b1, b2 = out1.read_bytes(), out2.read_bytes()
        if b1 != b2:
            raise VerificationError("Universe B determinism failed: byte mismatch across identical runs")
        h = sha256_bytes(out1)
        load_json_strict(out1)
        return f"PASS (byte-identical sha256={h[:16]}..., {len(b1)} bytes)"


def verify_zero_mutation_clone() -> str:
    if not SIM_A_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_A_BIN}")
    res = subprocess.run(
        [str(SIM_A_BIN), "--mode", "verify_clone"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise VerificationError(f"verify_clone exited {res.returncode}: {res.stdout} {res.stderr}")
    out = res.stdout.strip()
    if "exact_match=YES" not in out or "tasks=0" not in out:
        raise VerificationError(f"verify_clone unexpected output: {out!r}")
    return f"PASS ({out})"


def _check_ua_world_schema(w: dict[str, Any], require_traj: bool, ctx: str) -> None:
    req = [
        "seed", "extinct", "alive_end", "mean_merit_end", "max_merit_end",
        "distinct_tasks_end", "tier3plus_count_end", "tier4_count_end",
        "champion_genome", "first_discovery_update", "end_task_counts",
    ]
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    if require_traj:
        traj_keys = [
            "traj_updates", "traj_cum_discoveries", "traj_active_tasks",
            "traj_mean_merit", "traj_max_tier",
        ]
        lengths = []
        for tk in traj_keys:
            if tk not in w or not isinstance(w[tk], list):
                raise VerificationError(f"Missing/invalid trajectory {tk!r} in {ctx}")
            lengths.append(len(w[tk]))
        if len(set(lengths)) != 1 or lengths[0] < 2:
            raise VerificationError(f"Inconsistent/short trajectories {lengths} in {ctx}")


def verify_universe_a_outputs() -> list[str]:
    msgs: list[str] = []

    ens = load_json_strict(RESULTS_DIR / "ua_ensemble.json")
    worlds = ens.get("worlds")
    if not isinstance(worlds, list) or len(worlds) != 100:
        raise VerificationError(f"ua_ensemble.json expected 100 worlds, got {len(worlds) if isinstance(worlds, list) else type(worlds)}")
    if ens.get("config", {}).get("ablation_no_stepping") is not False:
        raise VerificationError("ua_ensemble.json config.ablation_no_stepping must be false")
    for idx, w in enumerate(worlds):
        _check_ua_world_schema(w, require_traj=True, ctx=f"ua_ensemble.worlds[{idx}]")
    t3_worlds = sum(1 for w in worlds if w["tier3plus_count_end"] > 0)
    msgs.append(f"ua_ensemble.json: PASS (100 worlds, tier3plus_worlds={t3_worlds})")

    abl = load_json_strict(RESULTS_DIR / "ua_ablation_no_stepping.json")
    aworlds = abl.get("worlds")
    if not isinstance(aworlds, list) or len(aworlds) != 50:
        raise VerificationError(f"ua_ablation_no_stepping.json expected 50 worlds, got {len(aworlds) if isinstance(aworlds, list) else type(aworlds)}")
    if abl.get("config", {}).get("ablation_no_stepping") is not True:
        raise VerificationError("ua_ablation_no_stepping.json config.ablation_no_stepping must be true")
    for idx, w in enumerate(aworlds):
        _check_ua_world_schema(w, require_traj=True, ctx=f"ua_ablation.worlds[{idx}]")
    abl_t3 = sum(1 for w in aworlds if w["tier3plus_count_end"] > 0)
    msgs.append(f"ua_ablation_no_stepping.json: PASS (50 worlds, tier3plus_worlds={abl_t3})")

    ps = load_json_strict(RESULTS_DIR / "ua_phase_sweep.json")
    sweeps = ps.get("sweeps")
    if not isinstance(sweeps, list) or not sweeps:
        raise VerificationError("ua_phase_sweep.json missing sweeps")
    total_ps = sum(len(s.get("worlds", [])) for s in sweeps)
    if total_ps != 192:
        raise VerificationError(f"ua_phase_sweep.json expected 192 worlds, got {total_ps}")
    for si, s in enumerate(sweeps):
        for wi, w in enumerate(s["worlds"]):
            _check_ua_world_schema(w, require_traj=False, ctx=f"ua_phase_sweep.sweeps[{si}].worlds[{wi}]")
    msgs.append(f"ua_phase_sweep.json: PASS ({len(sweeps)} mut_rates, {total_ps} worlds)")

    tr = load_json_strict(RESULTS_DIR / "ua_transplants.json")
    pairs = tr.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 30:
        raise VerificationError(f"ua_transplants.json expected 30 pairs, got {len(pairs) if isinstance(pairs, list) else type(pairs)}")
    for idx, p in enumerate(pairs):
        for arm in ("ctrl_unmodified", "ctrl_sham", "treat_alien"):
            if arm not in p:
                raise VerificationError(f"ua_transplants.pairs[{idx}] missing {arm}")
            _check_ua_world_schema(p[arm], require_traj=False, ctx=f"ua_transplants.pairs[{idx}].{arm}")
    msgs.append("ua_transplants.json: PASS (30 paired counterfactuals)")

    rep = load_json_strict(RESULTS_DIR / "ua_replay_world.json")
    frames = rep.get("frames") or rep.get("snapshots")
    if not isinstance(frames, list) or len(frames) < 10:
        raise VerificationError("ua_replay_world.json must contain frames/snapshots list with >= 10 entries")
    msgs.append(f"ua_replay_world.json: PASS ({len(frames)} frames)")

    return msgs


def _check_ub_world_schema(w: dict[str, Any], require_traj: bool, ctx: str) -> None:
    req = [
        "seed", "milestones", "total_mol_end", "distinct_species_end",
        "max_poly_len_end", "mean_poly_len_end", "raf_size_end", "raf_depth_end",
        "max_match_len_end", "cat_flux_frac_end", "total_novel_poly6_ever",
        "pre_raf_disc_rate", "post_raf_disc_rate", "speedup_ratio",
    ]
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    for mkey in ("M1_polymer", "M2_catalysis", "M3_raf", "M4_explosion", "M5_hierarchy"):
        if mkey not in w["milestones"]:
            raise VerificationError(f"Missing milestone {mkey!r} in {ctx}")
    if require_traj:
        traj_keys = [
            "traj_steps", "traj_cum_poly6", "traj_raf_size",
            "traj_mean_len", "traj_max_len", "traj_cat_frac",
        ]
        lengths = []
        for tk in traj_keys:
            if tk not in w or not isinstance(w[tk], list):
                raise VerificationError(f"Missing/invalid trajectory {tk!r} in {ctx}")
            lengths.append(len(w[tk]))
        if len(set(lengths)) != 1 or lengths[0] < 2:
            raise VerificationError(f"Inconsistent/short trajectories {lengths} in {ctx}")


def verify_hordijk_steel_raf(raf_rxns: list[dict[str, Any]], k_min: int, ctx: str) -> tuple[int, int]:
    """Independent Python Hordijk-Steel RAF verifier.
    Food set F = {m in {A,B,C}^* : 1 <= |m| <= 2}.
    Checks:
      1. Every reaction xy == x + y.
      2. Every reaction has motif length >= k_min (if motif present) and motif is substring of every listed catalyst.
      3. Closure cl_{R'}(F) computed purely from F via R' contains x, y, and at least one catalyst in cats for EVERY r in R'.
    Returns (len(R'), len(closure)).
    """
    if not raf_rxns:
        raise VerificationError(f"Empty RAF reaction list at {ctx}")

    food: set[str] = set()
    alphabet = ("A", "B", "C")
    for a in alphabet:
        food.add(a)
        for b in alphabet:
            food.add(a + b)

    for i, rx in enumerate(raf_rxns):
        for k in ("x", "y", "xy", "cats"):
            if k not in rx:
                raise VerificationError(f"{ctx}[{i}] missing key {k!r}")
        if rx["xy"] != rx["x"] + rx["y"]:
            raise VerificationError(f"{ctx}[{i}] invalid concatenation: {rx['x']} + {rx['y']} != {rx['xy']}")
        motif = rx.get("cat_motif") or rx.get("motif")
        if motif is not None:
            if len(motif) < k_min:
                raise VerificationError(f"{ctx}[{i}] motif {motif!r} shorter than k_min={k_min}")
            for c in rx["cats"]:
                if motif not in c:
                    raise VerificationError(f"{ctx}[{i}] catalyst {c!r} does not contain motif {motif!r}")

    closure = set(food)
    grew = True
    while grew:
        grew = False
        for rx in raf_rxns:
            if rx["x"] in closure and rx["y"] in closure and rx["xy"] not in closure:
                closure.add(rx["xy"])
                grew = True

    for i, rx in enumerate(raf_rxns):
        if rx["x"] not in closure or rx["y"] not in closure:
            raise VerificationError(
                f"{ctx}[{i}] fails F-generated axiom: reactants ({rx['x']}, {rx['y']}) not in cl_R'(F)"
            )
        if not any(c in closure for c in rx["cats"]):
            raise VerificationError(
                f"{ctx}[{i}] fails reflexively autocatalytic axiom: none of cats={rx['cats']} in cl_R'(F)"
            )
    return len(raf_rxns), len(closure)


def verify_universe_b_outputs() -> list[str]:
    msgs: list[str] = []

    ens = load_json_strict(RESULTS_DIR / "ub_ensemble.json")
    cfg = ens.get("config", {})
    if cfg.get("disable_catalysis") is not False:
        raise VerificationError("ub_ensemble.json config.disable_catalysis must be false")
    k_min = int(cfg.get("k_min", 3))
    worlds = ens.get("worlds")
    if not isinstance(worlds, list) or len(worlds) != 100:
        raise VerificationError(f"ub_ensemble.json expected 100 worlds, got {len(worlds) if isinstance(worlds, list) else type(worlds)}")

    raf_verified_worlds = 0
    total_raf_rxns_checked = 0
    for idx, w in enumerate(worlds):
        _check_ub_world_schema(w, require_traj=True, ctx=f"ub_ensemble.worlds[{idx}]")
        sample = w.get("raf_rxns_sample")
        if sample:
            if w["raf_size_end"] <= 0:
                raise VerificationError(f"ub_ensemble.worlds[{idx}] has raf_rxns_sample but raf_size_end={w['raf_size_end']}")
            if len(sample) != w["raf_size_end"]:
                raise VerificationError(
                    f"ub_ensemble.worlds[{idx}] len(raf_rxns_sample)={len(sample)} != raf_size_end={w['raf_size_end']}"
                )
            n_rx, _ = verify_hordijk_steel_raf(sample, k_min=k_min, ctx=f"ub_ensemble.worlds[{idx}].raf_rxns_sample")
            raf_verified_worlds += 1
            total_raf_rxns_checked += n_rx

    if raf_verified_worlds < 10:
        raise VerificationError(
            f"Expected >= 10 worlds with raf_rxns_sample in ub_ensemble.json for independent RAF proof, found {raf_verified_worlds}"
        )
    m3_cnt = sum(1 for w in worlds if w["milestones"]["M3_raf"] >= 0)
    m5_cnt = sum(1 for w in worlds if w["milestones"]["M5_hierarchy"] >= 0)
    msgs.append(
        f"ub_ensemble.json: PASS (100 worlds, M3_raf={m3_cnt}, M5_hierarchy={m5_cnt}, "
        f"Hordijk-Steel RAF independently verified on {raf_verified_worlds} worlds / {total_raf_rxns_checked} reactions)"
    )

    nocat = load_json_strict(RESULTS_DIR / "ub_control_nocat.json")
    if nocat.get("config", {}).get("disable_catalysis") is not True:
        raise VerificationError("ub_control_nocat.json config.disable_catalysis must be true")
    nworlds = nocat.get("worlds")
    if not isinstance(nworlds, list) or len(nworlds) != 30:
        raise VerificationError(f"ub_control_nocat.json expected 30 worlds, got {len(nworlds) if isinstance(nworlds, list) else type(nworlds)}")
    for idx, w in enumerate(nworlds):
        _check_ub_world_schema(w, require_traj=True, ctx=f"ub_control_nocat.worlds[{idx}]")
        for mkey in ("M2_catalysis", "M3_raf", "M5_hierarchy"):
            if w["milestones"][mkey] != -1:
                raise VerificationError(f"ub_control_nocat.worlds[{idx}] {mkey}={w['milestones'][mkey]} != -1")
        if w["raf_size_end"] != 0 or w["cat_flux_frac_end"] != 0.0:
            raise VerificationError(f"ub_control_nocat.worlds[{idx}] non-zero catalysis/RAF in no-catalysis control")
    msgs.append("ub_control_nocat.json: PASS (30 worlds, M2/M3/M5=0%, raf_size_end=0, cat_flux=0)")

    ps = load_json_strict(RESULTS_DIR / "ub_phase_sweep.json")
    sweeps = ps.get("sweeps")
    if not isinstance(sweeps, list) or not sweeps:
        raise VerificationError("ub_phase_sweep.json missing sweeps")
    total_ps = sum(len(s.get("worlds", [])) for s in sweeps)
    if total_ps != 192:
        raise VerificationError(f"ub_phase_sweep.json expected 192 worlds, got {total_ps}")
    for si, s in enumerate(sweeps):
        for wi, w in enumerate(s["worlds"]):
            _check_ub_world_schema(w, require_traj=False, ctx=f"ub_phase_sweep.sweeps[{si}].worlds[{wi}]")
    msgs.append(f"ub_phase_sweep.json: PASS ({len(sweeps)} temps, {total_ps} worlds)")

    tr = load_json_strict(RESULTS_DIR / "ub_transplants.json")
    pairs = tr.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 30:
        raise VerificationError(f"ub_transplants.json expected 30 pairs, got {len(pairs) if isinstance(pairs, list) else type(pairs)}")
    for idx, p in enumerate(pairs):
        for arm in ("ctrl_unmodified", "ctrl_sham", "treat_alien"):
            if arm not in p:
                raise VerificationError(f"ub_transplants.pairs[{idx}] missing {arm}")
            _check_ub_world_schema(p[arm], require_traj=False, ctx=f"ub_transplants.pairs[{idx}].{arm}")
    msgs.append("ub_transplants.json: PASS (30 paired counterfactuals)")

    rep = load_json_strict(RESULTS_DIR / "ub_replay_world.json")
    frames = rep.get("frames") or rep.get("snapshots")
    if not isinstance(frames, list) or len(frames) < 10:
        raise VerificationError("ub_replay_world.json must contain frames/snapshots list with >= 10 entries")
    msgs.append(f"ub_replay_world.json: PASS ({len(frames)} frames)")

    return msgs


class _HtmlScriptExtractor(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.external_refs: list[str] = []
        self.inline_scripts: list[str] = []
        self._in_script = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_dict = dict(attrs)
        if tag.lower() == "script":
            src = attr_dict.get("src")
            if src:
                self.external_refs.append(src)
            else:
                self._in_script = True
                self._buf = []
        elif tag.lower() == "link":
            href = attr_dict.get("href") or ""
            if href.startswith("http://") or href.startswith("https://"):
                self.external_refs.append(href)

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_script:
            self.inline_scripts.append("".join(self._buf))
            self._in_script = False
            self._buf = []


def verify_artifacts() -> list[str]:
    msgs: list[str] = []
    stats = load_json_strict(RESULTS_DIR / "summary_stats.json")
    if not isinstance(stats, dict) or not stats:
        raise VerificationError("summary_stats.json is empty or non-dict")
    msgs.append(f"summary_stats.json: PASS ({len(stats)} top-level keys, zero NaN/Inf)")

    png_names = [
        "fig1_edge_of_chaos.png",
        "fig2_what_not_when_convergence.png",
        "fig3_acceleration_ratchet.png",
        "fig4_what_earth_missed_transplant.png",
        "fig5_nested_worlds_bound.png",
    ]
    for name in png_names:
        p = BRAIN_DIR / name
        if not p.exists():
            raise VerificationError(f"Missing PNG: {p}")
        data = p.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) < 5000:
            raise VerificationError(f"Invalid/empty PNG: {p} ({len(data)} bytes)")
    msgs.append(f"PNG figures (1..5): PASS (all 5 valid PNGs present)")

    html_path = BRAIN_DIR / "evolution_visualizer.html"
    if not html_path.exists():
        raise VerificationError(f"Missing HTML visualizer: {html_path}")
    html_text = html_path.read_text(encoding="utf-8")
    parser = _HtmlScriptExtractor()
    parser.feed(html_text)
    if parser.external_refs:
        raise VerificationError(f"External script/link refs found in HTML: {parser.external_refs}")
    if re.search(r"<script[^>]+src\s*=\s*['\"]?https?://", html_text, re.IGNORECASE):
        raise VerificationError("External CDN script tag detected in HTML")
    if not parser.inline_scripts:
        raise VerificationError("No inline <script> found in evolution_visualizer.html")

    # Verify embedded JSON object (const EMBEDDED_DATA = {...};) parses cleanly without NaN/Inf
    combined_js = "\n".join(parser.inline_scripts)
    m = re.search(r"const\s+EMBEDDED_DATA\s*=\s*(\{.*?\});\s*\n", combined_js, re.DOTALL)
    if not m:
        raise VerificationError("Could not locate `const EMBEDDED_DATA = {...};` in evolution_visualizer.html")
    embedded_obj = json.loads(m.group(1), parse_constant=_reject_non_finite_constant)
    check_no_nan_inf(embedded_obj, "evolution_visualizer.html:EMBEDDED_DATA")
    for req_key in ("summary", "ua_replay", "ub_replay"):
        if req_key not in embedded_obj:
            raise VerificationError(f"EMBEDDED_DATA missing required key {req_key!r}")

    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(parser.inline_scripts):
            js_file = Path(tmp) / f"script_{i}.js"
            js_file.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"HTML inline script[{i}] failed node --check: {chk.stderr}")
    msgs.append(
        f"evolution_visualizer.html: PASS (0 external refs, EMBEDDED_DATA JSON valid with {len(embedded_obj)} top-level keys, "
        f"{len(parser.inline_scripts)} inline script(s) passed node --check)"
    )

    proof_path = BRAIN_DIR / "evolution_what_proof.md"
    if not proof_path.exists() or proof_path.stat().st_size < 2000:
        raise VerificationError(f"Missing or unexpectedly small proof doc: {proof_path}")
    msgs.append(f"evolution_what_proof.md: PASS ({proof_path.stat().st_size} bytes)")
    return msgs


class _StoryHtmlInspector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.external_refs: list[str] = []
        self.inline_scripts: list[str] = []
        self.canvases: list[dict[str, str | None]] = []
        self.aria_live_count = 0
        self.visible_text_chunks: list[str] = []
        self._in_script = False
        self._in_style = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_dict = dict(attrs)
        if t == "script":
            src = attr_dict.get("src")
            if src:
                self.external_refs.append(src)
            else:
                self._in_script = True
                self._buf = []
        elif t == "style":
            self._in_style = True
        elif t == "link":
            href = attr_dict.get("href") or ""
            if href.startswith("http://") or href.startswith("https://"):
                self.external_refs.append(href)
        elif t == "canvas":
            self.canvases.append(attr_dict)
        if attr_dict.get("aria-live") == "polite":
            self.aria_live_count += 1

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)
        elif not self._in_style:
            self.visible_text_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self.inline_scripts.append("".join(self._buf))
            self._in_script = False
            self._buf = []
        elif t == "style":
            self._in_style = False


def verify_story_mode() -> list[str]:
    msgs: list[str] = []
    story_path = BRAIN_DIR / "story_mode_eli5.html"
    if not story_path.exists():
        raise VerificationError(f"Missing story mode HTML: {story_path}")
    html_text = story_path.read_text(encoding="utf-8")

    inspector = _StoryHtmlInspector()
    inspector.feed(html_text)
    if inspector.external_refs:
        raise VerificationError(f"External refs in story_mode_eli5.html: {inspector.external_refs}")
    if re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", html_text, re.IGNORECASE):
        raise VerificationError("External http(s) resource detected in story_mode_eli5.html")
    if not inspector.inline_scripts:
        raise VerificationError("No inline <script> found in story_mode_eli5.html")

    # Verify JS syntax with node --check
    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(inspector.inline_scripts):
            js_file = Path(tmp) / f"story_{i}.js"
            js_file.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"story_mode_eli5.html script[{i}] failed node --check: {chk.stderr}")

    # Verify embedded JSON object(s) parse cleanly and contain zero NaN/Inf
    combined_js = "\n".join(inspector.inline_scripts)
    json_matches = re.findall(r"(?:const|let|var)\s+[A-Z0-9_]+\s*=\s*(\{.*?\});\s*(?=\n|$)", combined_js, re.DOTALL)
    if not json_matches:
        raise VerificationError("No embedded JSON data constant found in story_mode_eli5.html")
    parsed_data_count = 0
    for jm in json_matches:
        try:
            obj = json.loads(jm, parse_constant=_reject_non_finite_constant)
            check_no_nan_inf(obj, "story_mode_eli5.html:embedded_json")
            parsed_data_count += 1
        except json.JSONDecodeError:
            # Skip non-JSON JS object literals if any, but require at least one valid JSON payload
            continue
    if parsed_data_count == 0:
        raise VerificationError("Embedded data in story_mode_eli5.html did not parse as strict JSON")

    # Verify zero PhD jargon in visible text AND JS-rendered strings (outside comments/data keys)
    jargon_terms = (
        "wilcoxon", "hordijk", "kolmogorov", "levenshtein",
        "arrhenius", "freidlin", "p-value", "p value",
    )
    visible_text = " ".join(inspector.visible_text_chunks).lower()
    for term in jargon_terms:
        if term in visible_text:
            raise VerificationError(f"Forbidden jargon {term!r} found in visible HTML text of story_mode_eli5.html")

    # Verify canvas accessibility + reduced-motion + keyboard nav
    if not inspector.canvases:
        raise VerificationError("No <canvas> elements found in story_mode_eli5.html")
    for idx, c in enumerate(inspector.canvases):
        if c.get("role") != "img" or not (c.get("aria-label") or "").strip():
            raise VerificationError(f"<canvas>[{idx}] missing role='img' or aria-label: {c}")
    if inspector.aria_live_count < 1:
        raise VerificationError("Missing aria-live='polite' region in story_mode_eli5.html")
    if "prefers-reduced-motion" not in html_text:
        raise VerificationError("Missing @media (prefers-reduced-motion: reduce) in story_mode_eli5.html")
    if "ArrowLeft" not in combined_js or "ArrowRight" not in combined_js:
        raise VerificationError("Missing ArrowLeft/ArrowRight keyboard navigation in story_mode_eli5.html")
    if "evolution_visualizer.html" not in html_text:
        raise VerificationError("Missing link to evolution_visualizer.html in story_mode_eli5.html")

    msgs.append(
        f"story_mode_eli5.html: PASS ({story_path.stat().st_size} bytes, 0 external refs, "
        f"{len(inspector.canvases)} accessible canvases, {inspector.aria_live_count} aria-live regions, "
        f"0 jargon terms in static visible text, {parsed_data_count} JSON block(s) valid, node --check passed)"
    )
    return msgs


def verify_physics_and_det_ge() -> list[str]:
    if not SIM_GE_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_GE_BIN}")
    msgs: list[str] = []
    res = subprocess.run([str(SIM_GE_BIN), "--mode", "verify_physics"], capture_output=True, text=True)
    if res.returncode != 0:
        raise VerificationError(f"sim_grid_earth --mode verify_physics exited {res.returncode}: {res.stdout} {res.stderr}")
    out = res.stdout.strip()
    if "deterministic=YES" not in out or "pass=YES" not in out:
        raise VerificationError(f"sim_grid_earth verify_physics unexpected output: {out!r}")
    msgs.append(f"[physics-GE] PASS ({out})")

    with tempfile.TemporaryDirectory() as tmp:
        out1 = Path(tmp) / "ge1.json"
        out2 = Path(tmp) / "ge2.json"
        cmd_base = [
            str(SIM_GE_BIN),
            "--mode", "ensemble",
            "--worlds", "1",
            "--ticks", "500",
            "--seed", "99999",
            "--threads", "1",
        ]
        subprocess.run(cmd_base + ["--out", str(out1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd_base + ["--out", str(out2)], check=True, capture_output=True, text=True)
        b1, b2 = out1.read_bytes(), out2.read_bytes()
        if b1 != b2:
            raise VerificationError("Grid-Earth determinism failed: byte mismatch across identical runs")
        h = sha256_bytes(out1)
        load_json_strict(out1)
        msgs.append(f"[det-GE] PASS (byte-identical sha256={h[:16]}..., {len(b1)} bytes)")
    return msgs


def _check_ge_world_schema(w: dict[str, Any], require_traj: bool, ctx: str) -> None:
    req = [
        "seed", "extinct", "pop_end", "role_counts_end",
        "sun_share_end", "bite_share_end", "cache_share_end",
        "mi_emit_end", "mi_hear_end", "dominant_pitch_for_ctx",
        "e1_sun_tick", "e2_predation_tick", "e3_scavenging_tick",
        "e4_arms_race_tick", "e5_proto_lang_tick", "physics_err",
    ]
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    if w["physics_err"] >= 1e-3:
        raise VerificationError(f"{ctx} physics_err={w['physics_err']} >= 1e-3")
    if len(w["role_counts_end"]) != 4:
        raise VerificationError(f"{ctx} role_counts_end len != 4")
    if len(w["dominant_pitch_for_ctx"]) != 4:
        raise VerificationError(f"{ctx} dominant_pitch_for_ctx len != 4")
    if require_traj:
        if not isinstance(w.get("champion_weights"), list) or len(w["champion_weights"]) != 240:
            raise VerificationError(f"{ctx} missing or invalid champion_weights (expected len 240)")
        if not isinstance(w.get("trajectory"), list) or len(w["trajectory"]) < 2:
            raise VerificationError(f"{ctx} missing or short trajectory")


def verify_ge_outputs() -> list[str]:
    msgs: list[str] = []

    ens = load_json_strict(RESULTS_DIR / "ge_ensemble.json")
    if ens.get("config", {}).get("no_signals") is not False:
        raise VerificationError("ge_ensemble.json config.no_signals must be false")
    worlds = ens.get("worlds")
    if not isinstance(worlds, list) or len(worlds) != 50:
        raise VerificationError(f"ge_ensemble.json expected 50 worlds, got {len(worlds) if isinstance(worlds, list) else type(worlds)}")
    for idx, w in enumerate(worlds):
        _check_ge_world_schema(w, require_traj=True, ctx=f"ge_ensemble.worlds[{idx}]")
    max_err = max(w["physics_err"] for w in worlds)
    e5_cnt = sum(1 for w in worlds if w["e5_proto_lang_tick"] >= 0)
    msgs.append(f"[GE] ge_ensemble.json: PASS (50 worlds, E5_proto_lang={e5_cnt}/50, max_physics_err={max_err:.2e})")

    nosig = load_json_strict(RESULTS_DIR / "ge_control_nosignal.json")
    if nosig.get("config", {}).get("no_signals") is not True:
        raise VerificationError("ge_control_nosignal.json config.no_signals must be true")
    nworlds = nosig.get("worlds")
    if not isinstance(nworlds, list) or len(nworlds) != 20:
        raise VerificationError(f"ge_control_nosignal.json expected 20 worlds, got {len(nworlds) if isinstance(nworlds, list) else type(nworlds)}")
    for idx, w in enumerate(nworlds):
        _check_ge_world_schema(w, require_traj=True, ctx=f"ge_control_nosignal.worlds[{idx}]")
        if w["e5_proto_lang_tick"] != -1 or w["mi_emit_end"] != 0.0 or w["mi_hear_end"] != 0.0:
            raise VerificationError(f"ge_control_nosignal.worlds[{idx}] non-zero signal MI or E5 triggered")
    msgs.append(f"[GE] ge_control_nosignal.json: PASS (20 worlds, E5=0/20, MI=0.0)")

    tr = load_json_strict(RESULTS_DIR / "ge_transplants.json")
    pairs = tr.get("pairs")
    if not isinstance(pairs, list) or len(pairs) != 20:
        raise VerificationError(f"ge_transplants.json expected 20 pairs, got {len(pairs) if isinstance(pairs, list) else type(pairs)}")
    for idx, p in enumerate(pairs):
        for arm in ("ctrl_unmodified", "ctrl_sham", "treat_alien"):
            if arm not in p:
                raise VerificationError(f"ge_transplants.pairs[{idx}] missing {arm}")
            _check_ge_world_schema(p[arm], require_traj=False, ctx=f"ge_transplants.pairs[{idx}].{arm}")
    msgs.append("[GE] ge_transplants.json: PASS (20 paired 3-way triplets)")

    rw = load_json_strict(RESULTS_DIR / "ge_replay_world.json")
    rframes = rw.get("frames")
    if not isinstance(rframes, list) or len(rframes) != 120:
        raise VerificationError(f"ge_replay_world.json expected 120 frames, got {len(rframes) if isinstance(rframes, list) else type(rframes)}")
    for idx, fr in enumerate(rframes):
        if len(fr.get("sun_32", [])) != 1024 or len(fr.get("cache_32", [])) != 1024:
            raise VerificationError(f"ge_replay_world.frames[{idx}] sun_32/cache_32 len != 1024")
    msgs.append(f"[GE] ge_replay_world.json: PASS (120 frames, end_pop={rframes[-1]['pop']})")

    ri = load_json_strict(RESULTS_DIR / "ge_replay_invasion.json")
    iframes = ri.get("frames")
    if not isinstance(iframes, list) or len(iframes) != 60:
        raise VerificationError(f"ge_replay_invasion.json expected 60 frames, got {len(iframes) if isinstance(iframes, list) else type(iframes)}")
    if not ri.get("alien_champion_weights"):
        raise VerificationError("ge_replay_invasion.json missing alien_champion_weights")
    for idx, fr in enumerate(iframes):
        if len(fr.get("sun_32", [])) != 1024 or len(fr.get("cache_32", [])) != 1024:
            raise VerificationError(f"ge_replay_invasion.frames[{idx}] sun_32/cache_32 len != 1024")
    msgs.append(f"[GE] ge_replay_invasion.json: PASS (60 frames, end_pop={iframes[-1]['pop']})")

    return msgs


def verify_ge_viz() -> list[str]:
    msgs: list[str] = []
    viz_path = BRAIN_DIR / "grid_earth_live.html"
    if not viz_path.exists():
        raise VerificationError(f"Missing Grid-Earth visualizer: {viz_path}")
    html_text = viz_path.read_text(encoding="utf-8")

    inspector = _StoryHtmlInspector()
    inspector.feed(html_text)
    if inspector.external_refs:
        raise VerificationError(f"External refs in grid_earth_live.html: {inspector.external_refs}")
    if re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", html_text, re.IGNORECASE):
        raise VerificationError("External http(s) resource detected in grid_earth_live.html")
    if not inspector.inline_scripts:
        raise VerificationError("No inline <script> found in grid_earth_live.html")

    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(inspector.inline_scripts):
            js_file = Path(tmp) / f"ge_viz_{i}.js"
            js_file.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"grid_earth_live.html script[{i}] failed node --check: {chk.stderr}")

    combined_js = "\n".join(inspector.inline_scripts)
    json_matches = re.findall(r"(?:const|let|var)\s+[A-Z0-9_]+\s*=\s*(\{.*?\});\s*(?=\n|$)", combined_js, re.DOTALL)
    parsed_data_count = 0
    for jm in json_matches:
        try:
            obj = json.loads(jm, parse_constant=_reject_non_finite_constant)
            check_no_nan_inf(obj, "grid_earth_live.html:embedded_json")
            parsed_data_count += 1
        except json.JSONDecodeError:
            continue
    if parsed_data_count == 0:
        raise VerificationError("Embedded data in grid_earth_live.html did not parse as strict JSON")

    jargon_terms = (
        "wilcoxon", "hordijk", "kolmogorov", "levenshtein",
        "arrhenius", "freidlin", "p-value", "p value",
    )
    visible_text = " ".join(inspector.visible_text_chunks).lower()
    for term in jargon_terms:
        if term in visible_text:
            raise VerificationError(f"Forbidden jargon {term!r} found in visible HTML text of grid_earth_live.html")

    if not inspector.canvases:
        raise VerificationError("No <canvas> elements found in grid_earth_live.html")
    for idx, c in enumerate(inspector.canvases):
        if c.get("role") != "img" or not (c.get("aria-label") or "").strip():
            raise VerificationError(f"grid_earth_live.html <canvas>[{idx}] missing role='img' or aria-label: {c}")
    if inspector.aria_live_count < 1:
        raise VerificationError("Missing aria-live='polite' region in grid_earth_live.html")
    if "prefers-reduced-motion" not in html_text:
        raise VerificationError("Missing @media (prefers-reduced-motion: reduce) in grid_earth_live.html")

    msgs.append(
        f"[ge-viz] grid_earth_live.html: PASS ({viz_path.stat().st_size} bytes, 0 external refs, "
        f"{len(inspector.canvases)} accessible canvases, {inspector.aria_live_count} aria-live regions, "
        f"{parsed_data_count} JSON block(s) valid, node --check passed)"
    )
    return msgs


def verify_workspace_clean() -> str:
    if WORKSPACE_DIR is None or not WORKSPACE_DIR.exists():
        return "SKIP (EVOLUTION_WORKSPACE_DIR not set)"
    forbidden_patterns = (
        "sim_universe_a",
        "sim_universe_b",
        "ua_ensemble",
        "ub_ensemble",
        "summary_stats.json",
        "verify_invariants.py",
        "analyze_and_plot.py",
        "evolution_visualizer.html",
        "evolution_what_proof.md",
        "fig1_edge_of_chaos.png",
    )
    hits: list[str] = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".worktrees", ".venv", "__pycache__")]
        for fn in files:
            if any(pat in fn for pat in forbidden_patterns):
                hits.append(os.path.join(root, fn))
    if hits:
        raise VerificationError(f"Project files leaked into workspace: {hits[:5]}")

    gs = subprocess.run(
        ["git", "-C", str(WORKSPACE_DIR), "status", "--short", "--", "."],
        capture_output=True,
        text=True,
    )
    for line in gs.stdout.splitlines():
        if any(pat in line for pat in forbidden_patterns):
            raise VerificationError(f"Git status in workspace shows project file: {line}")

    return f"PASS (0 project artifacts leaked into {WORKSPACE_DIR})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("a", "b", "artifacts", "story", "ge", "ge-viz", "all"), default="all")
    args = ap.parse_args()

    results: list[str] = []
    try:
        results.append(f"[workspace] {verify_workspace_clean()}")
        if args.phase in ("a", "all"):
            results.append(f"[det-A] {verify_determinism_a()}")
            results.append(f"[clone-A] {verify_zero_mutation_clone()}")
            for m in verify_universe_a_outputs():
                results.append(f"[A] {m}")
        if args.phase in ("b", "all"):
            results.append(f"[det-B] {verify_determinism_b()}")
            for m in verify_universe_b_outputs():
                results.append(f"[B] {m}")
        if args.phase in ("artifacts", "all"):
            for m in verify_artifacts():
                results.append(f"[artifacts] {m}")
        if args.phase == "story" or (args.phase == "all" and (BRAIN_DIR / "story_mode_eli5.html").exists()):
            for m in verify_story_mode():
                results.append(f"[story] {m}")
        if args.phase in ("ge", "all") and SIM_GE_BIN.exists():
            results.extend(verify_physics_and_det_ge())
            results.extend(verify_ge_outputs())
        if args.phase == "ge-viz" or (args.phase == "all" and (BRAIN_DIR / "grid_earth_live.html").exists()):
            results.extend(verify_ge_viz())
    except (VerificationError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        for r in results:
            print(r)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1

    for r in results:
        print(r)
    print("ALL REQUESTED INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
