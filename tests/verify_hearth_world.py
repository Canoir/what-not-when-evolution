#!/usr/bin/env python3
"""Independent verification suite for Hearth-World (sim_hearth_world, hw_*.json,
hw_summary_stats.json, fig_fire_emergence.png, hearth_world_live.html, fire_emergence_proof.md).
"""

from __future__ import annotations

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

SIM_HW_CPP = SCRATCH_DIR / "sim_hearth_world.cpp"
SIM_HW_BIN = SCRATCH_DIR / "sim_hearth_world"
HW_HTML = BRAIN_DIR / "hearth_world_live.html"
HW_FIG = BRAIN_DIR / "fig_fire_emergence.png"
HW_PROOF = BRAIN_DIR / "fire_emergence_proof.md"


class VerificationError(AssertionError):
    """Raised when a Hearth-World invariant or schema check fails."""


def _reject_non_finite(val: str) -> Any:
    raise VerificationError(f"Non-finite JSON constant: {val!r}")


def check_no_nan_inf(obj: Any, ctx: str = "root") -> None:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            raise VerificationError(f"Non-finite float {obj!r} at {ctx}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            check_no_nan_inf(v, f"{ctx}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            check_no_nan_inf(v, f"{ctx}[{i}]")


def load_json_strict(path: Path) -> Any:
    if not path.exists():
        raise VerificationError(f"Missing JSON file: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_non_finite)
    check_no_nan_inf(data, path.name)
    return data


def verify_physics_and_determinism() -> list[str]:
    msgs: list[str] = []
    if not SIM_HW_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_HW_BIN}")
    res = subprocess.run([str(SIM_HW_BIN), "--mode", "verify_physics"], capture_output=True, text=True)
    if res.returncode != 0:
        raise VerificationError(f"verify_physics exited {res.returncode}: {res.stdout} {res.stderr}")
    out = res.stdout.strip()
    for token in ("det=YES", "empty_ign=0", "strokes_ok=YES", "finite=YES", "pass=YES"):
        if token not in out:
            raise VerificationError(f"verify_physics missing {token!r}: {out!r}")
    msgs.append(f"[1a. verify_physics] PASS ({out})")

    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "h1.json", Path(tmp) / "h2.json"
        cmd = [str(SIM_HW_BIN), "--mode", "ensemble", "--worlds", "1", "--steps", "400", "--seed", "99999", "--threads", "1"]
        subprocess.run(cmd + ["--out", str(p1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd + ["--out", str(p2)], check=True, capture_output=True, text=True)
        b1, b2 = p1.read_bytes(), p2.read_bytes()
        if b1 != b2:
            raise VerificationError("Hearth-World repeated-run determinism failed (byte mismatch)")
        h = hashlib.sha256(b1).hexdigest()[:16]
        load_json_strict(p1)
        msgs.append(f"[1b. determinism] PASS (byte-identical sha256={h}..., {len(b1)} bytes)")
    return msgs


def verify_zero_hardcoded_fire_in_run_tick() -> str:
    if not SIM_HW_CPP.exists():
        raise VerificationError(f"Missing C++ source: {SIM_HW_CPP}")
    src = SIM_HW_CPP.read_text(encoding="utf-8")
    idx = src.find("void run_tick()")
    if idx < 0:
        raise VerificationError("Could not find `void run_tick()` in sim_hearth_world.cpp")
    brace_start = src.find("{", idx)
    depth = 0
    end_idx = -1
    for i in range(brace_start, len(src)):
        if src[i] == "{":
            depth += 1
        elif src[i] == "}":
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break
    if end_idx < 0:
        raise VerificationError("Could not parse end of `run_tick()`")
    body = src[idx:end_idx]
    body_no_comments = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    body_no_comments = re.sub(r"//.*", "", body_no_comments)
    forbidden = ("fire", "flame", "campfire", "cook", "tend", "ignite_cmd")
    hits = [w for w in forbidden if re.search(rf"\b{w}\b", body_no_comments, re.IGNORECASE)]
    if hits:
        raise VerificationError(f"Forbidden hardcoded fire symbol(s) in run_tick(): {hits}")
    return "[2. pure-thermodynamics audit] PASS (0 occurrences of fire/flame/campfire/cook/tend/ignite_cmd in run_tick())"


def _check_hw_world(w: dict[str, Any], ctx: str) -> None:
    req = (
        "seed", "pop_end", "mean_energy_end", "total_u_eaten", "total_f_eaten",
        "winter_halo_occ", "halo_enrichment", "burn_death_frac",
        "hot_drops", "cold_drops", "fueling_enrichment",
        "mean_hotspot_dur", "env_ignitions_total",
        "zero_lightning_ignitions_all", "zero_lightning_ignitions_sustained",
        "stages", "stage_ticks", "traj_ticks",
    )
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    for sk in ("stage1_pyrophilia", "stage2_tending", "stage3_firemaking"):
        if sk not in w["stages"]:
            raise VerificationError(f"Missing {sk!r} in {ctx}.stages")


def verify_datasets() -> tuple[list[str], dict[str, Any]]:
    msgs: list[str] = []

    ens = load_json_strict(RESULTS_DIR / "hw_ensemble.json")
    worlds = ens.get("worlds", [])
    if len(worlds) != 40:
        raise VerificationError(f"hw_ensemble.json expected 40 worlds, got {len(worlds)}")
    for i, w in enumerate(worlds):
        _check_hw_world(w, f"hw_ensemble.worlds[{i}]")
    s1 = sum(1 for w in worlds if w["stages"]["stage1_pyrophilia"])
    s2 = sum(1 for w in worlds if w["stages"]["stage2_tending"])
    s3 = sum(1 for w in worlds if w["stages"]["stage3_firemaking"])
    zl_sum = sum(w["zero_lightning_ignitions_sustained"] for w in worlds)
    msgs.append(f"[3a. hw_ensemble.json] PASS (40 worlds, S1={s1}/40, S2={s2}/40, S3={s3}/40, ZL_sustained_sum={zl_sum})")

    for fname, label, expect_flag in (
        ("hw_control_empty.json", "3b", "empty_world"),
        ("hw_control_clueless.json", "3c", "clueless_control"),
        ("hw_control_no_exothermic.json", "3d", "no_exothermic"),
    ):
        d = load_json_strict(RESULTS_DIR / fname)
        if d.get("config", {}).get(expect_flag) is not True:
            raise VerificationError(f"{fname} config.{expect_flag} must be true")
        cworlds = d.get("worlds", [])
        if len(cworlds) != 20:
            raise VerificationError(f"{fname} expected 20 worlds, got {len(cworlds)}")
        for i, w in enumerate(cworlds):
            _check_hw_world(w, f"{fname}.worlds[{i}]")
        cs3 = sum(1 for w in cworlds if w["stages"]["stage3_firemaking"])
        czl = sum(w["zero_lightning_ignitions_sustained"] for w in cworlds)
        msgs.append(f"[{label}. {fname}] PASS (20 worlds, S3={cs3}/20, ZL_sustained_sum={czl})")

    rep = load_json_strict(RESULTS_DIR / "hw_replay_fire.json")
    rframes = rep.get("frames", [])
    if len(rframes) != 140 or not rep.get("champion_weights"):
        raise VerificationError(f"hw_replay_fire.json invalid frames ({len(rframes)}) or missing champion_weights")
    for i, f in enumerate(rframes):
        for gk in ("t_24", "f_24", "u_24"):
            if len(f.get(gk, [])) != 576:
                raise VerificationError(f"hw_replay_fire.frames[{i}].{gk} len != 576")
    msgs.append(f"[3e. hw_replay_fire.json] PASS (140 frames, {len(rep.get('ignitions', []))} ignitions)")

    ss = load_json_strict(RESULTS_DIR / "hw_summary_stats.json")
    for grp in ("evolved", "empty", "clueless", "no_exothermic"):
        if grp not in ss.get("groups", {}):
            raise VerificationError(f"hw_summary_stats.json missing group {grp!r}")
    for cmp_key in ("evolved_vs_empty", "evolved_vs_clueless", "evolved_vs_no_exothermic"):
        if cmp_key not in ss.get("tests", {}):
            raise VerificationError(f"hw_summary_stats.json missing tests.{cmp_key}")
    msgs.append("[3f. hw_summary_stats.json] PASS (all 4 groups + 3 test suites, zero NaN/Inf)")
    return msgs, {"ens": ens, "rep": rep, "ss": ss}


class _HtmlInspector(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.external_refs: list[str] = []
        self.inline_scripts: list[str] = []
        self.canvases: list[dict[str, str | None]] = []
        self.aria_live_count = 0
        self.visible_chunks: list[str] = []
        self._in_script = False
        self._in_style = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        ad = dict(attrs)
        if t == "script":
            if ad.get("src"):
                self.external_refs.append(ad["src"] or "")
            else:
                self._in_script = True
                self._buf = []
        elif t == "style":
            self._in_style = True
        elif t == "link":
            href = ad.get("href") or ""
            if href.startswith("http://") or href.startswith("https://"):
                self.external_refs.append(href)
        elif t == "canvas":
            self.canvases.append(ad)
        if ad.get("aria-live") == "polite":
            self.aria_live_count += 1

    def handle_data(self, data: str) -> None:
        if self._in_script:
            self._buf.append(data)
        elif not self._in_style:
            self.visible_chunks.append(data)

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "script" and self._in_script:
            self.inline_scripts.append("".join(self._buf))
            self._in_script = False
            self._buf = []
        elif t == "style":
            self._in_style = False


def verify_artifacts_and_html(raw: dict[str, Any]) -> list[str]:
    msgs: list[str] = []
    if not HW_FIG.exists() or not HW_FIG.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") or HW_FIG.stat().st_size < 5000:
        raise VerificationError(f"Invalid or missing PNG: {HW_FIG}")
    msgs.append(f"[4a. fig_fire_emergence.png] PASS ({HW_FIG.stat().st_size} bytes)")

    if not HW_HTML.exists():
        raise VerificationError(f"Missing HTML: {HW_HTML}")
    txt = HW_HTML.read_text(encoding="utf-8")
    ins = _HtmlInspector()
    ins.feed(txt)
    if ins.external_refs or re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", txt, re.IGNORECASE):
        raise VerificationError(f"External URLs in hearth_world_live.html: {ins.external_refs}")
    if not ins.inline_scripts:
        raise VerificationError("No inline <script> in hearth_world_live.html")

    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(ins.inline_scripts):
            f = Path(tmp) / f"hw_{i}.js"
            f.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"node --check failed on script[{i}]: {chk.stderr}")

    combined_js = "\n".join(ins.inline_scripts)
    m = re.search(r"const\s+HW_DATA\s*=\s*(\{.*?\});\s*\n", combined_js, re.DOTALL)
    if not m:
        raise VerificationError("Could not locate `const HW_DATA = {...};` in hearth_world_live.html")
    hw_data = json.loads(m.group(1), parse_constant=_reject_non_finite)
    check_no_nan_inf(hw_data, "hearth_world_live.html:HW_DATA")
    if len(hw_data["replay"]["frames"]) != len(raw["rep"]["frames"]):
        raise VerificationError("HW_DATA replay frame count mismatch")

    visible_text = " ".join(ins.visible_chunks).lower()
    for term in ("wilcoxon", "hordijk", "kolmogorov", "levenshtein", "arrhenius", "freidlin", "p-value", "p value"):
        if term in visible_text:
            raise VerificationError(f"Forbidden jargon {term!r} found in visible text of hearth_world_live.html")

    if not ins.canvases:
        raise VerificationError("No <canvas> elements in hearth_world_live.html")
    for i, c in enumerate(ins.canvases):
        if c.get("role") != "img" or not (c.get("aria-label") or "").strip():
            raise VerificationError(f"canvas[{i}] missing role='img' or aria-label")
    if ins.aria_live_count < 1:
        raise VerificationError("Missing aria-live='polite'")
    if "prefers-reduced-motion" not in txt:
        raise VerificationError("Missing @media (prefers-reduced-motion: reduce)")
    msgs.append(
        f"[4b. hearth_world_live.html] PASS ({HW_HTML.stat().st_size} bytes, 0 external refs, HW_DATA valid, "
        f"{len(ins.canvases)} accessible canvases, {ins.aria_live_count} aria-live regions, node --check exit 0, 0 jargon)"
    )

    if not HW_PROOF.exists() or HW_PROOF.stat().st_size < 1500:
        raise VerificationError(f"Missing or incomplete proof doc: {HW_PROOF}")
    msgs.append(f"[4c. fire_emergence_proof.md] PASS ({HW_PROOF.stat().st_size} bytes)")
    return msgs


def verify_workspace_clean() -> str:
    if WORKSPACE_DIR is None or not WORKSPACE_DIR.exists():
        return "SKIP (EVOLUTION_WORKSPACE_DIR not set)"
    pats = ("sim_hearth_world", "hw_ensemble", "hw_control_", "hw_replay_fire", "hw_summary_stats", "fig_fire_emergence", "hearth_world_live", "fire_emergence_proof", "verify_hearth_world")
    hits = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".worktrees", ".venv", "__pycache__")]
        for fn in files:
            if any(p in fn for p in pats):
                hits.append(os.path.join(root, fn))
    if hits:
        raise VerificationError(f"Hearth-World files leaked into workspace: {hits[:5]}")
    return f"[5. workspace boundary] PASS (0 Hearth-World files leaked into {WORKSPACE_DIR})"


def main() -> int:
    msgs: list[str] = []
    try:
        msgs.extend(verify_physics_and_determinism())
        msgs.append(verify_zero_hardcoded_fire_in_run_tick())
        ds_msgs, raw = verify_datasets()
        msgs.extend(ds_msgs)
        msgs.extend(verify_artifacts_and_html(raw))
        msgs.append(verify_workspace_clean())
    except (VerificationError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        for m in msgs:
            print(m)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for m in msgs:
        print(m)
    print("ALL HEARTH-WORLD INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
