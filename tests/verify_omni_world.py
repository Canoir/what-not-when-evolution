#!/usr/bin/env python3
"""Independent verification suite for OMNI-WORLD (sim_omni_world, ow_*.json,
ow_summary_stats.json, fig_full_evolution_ladder.png, omni_world_live.html, full_evolution_what_proof.md).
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

SIM_OW_CPP = SCRATCH_DIR / "sim_omni_world.cpp"
SIM_OW_BIN = SCRATCH_DIR / "sim_omni_world"
OW_HTML = BRAIN_DIR / "omni_world_live.html"
OW_FIG = BRAIN_DIR / "fig_full_evolution_ladder.png"
OW_PROOF = BRAIN_DIR / "full_evolution_what_proof.md"


class VerificationError(AssertionError):
    """Raised when an OMNI-WORLD invariant or schema check fails."""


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
    if not SIM_OW_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_OW_BIN}")
    res = subprocess.run([str(SIM_OW_BIN), "--mode", "verify_physics"], capture_output=True, text=True)
    if res.returncode != 0:
        raise VerificationError(f"verify_physics exited {res.returncode}: {res.stdout} {res.stderr}")
    out = res.stdout.strip()
    for token in ("det=YES", "nocat_zero=YES", "empty_ign=0", "wild_turf_friction_zero=YES", "strokes_ok=YES", "pass=YES"):
        if token not in out:
            raise VerificationError(f"verify_physics missing {token!r}: {out!r}")
    msgs.append(f"[1a. verify_physics] PASS ({out})")

    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "o1.json", Path(tmp) / "o2.json"
        cmd = [str(SIM_OW_BIN), "--mode", "ensemble", "--worlds", "1", "--steps", "600", "--seed", "99999", "--threads", "1"]
        subprocess.run(cmd + ["--out", str(p1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd + ["--out", str(p2)], check=True, capture_output=True, text=True)
        b1, b2 = p1.read_bytes(), p2.read_bytes()
        if b1 != b2:
            raise VerificationError("OMNI-WORLD repeated-run determinism failed (byte mismatch)")
        h = hashlib.sha256(b1).hexdigest()[:16]
        load_json_strict(p1)
        msgs.append(f"[1b. determinism] PASS (byte-identical sha256={h}..., {len(b1)} bytes)")
    return msgs


def verify_zero_hardcoded_identifiers_in_run_tick() -> str:
    if not SIM_OW_CPP.exists():
        raise VerificationError(f"Missing C++ source: {SIM_OW_CPP}")
    src = SIM_OW_CPP.read_text(encoding="utf-8")
    idx = src.find("void run_tick()")
    if idx < 0:
        raise VerificationError("Could not find `void run_tick()` in sim_omni_world.cpp")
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
    forbidden = (
        "plant", "predator", "prey", "fire", "flame", "campfire",
        "cook", "tend", "ignite_cmd", "language", "shelter", "writing", "ai", "math",
    )
    hits = [w for w in forbidden if re.search(rf"\b{w}\b", body_no_comments, re.IGNORECASE)]
    if hits:
        raise VerificationError(f"Forbidden hardcoded symbol(s) in run_tick(): {hits}")
    return f"[2. pure-physics audit] PASS (0 occurrences of all {len(forbidden)} forbidden identifiers in run_tick())"


def _check_ow_world(w: dict[str, Any], ctx: str) -> None:
    req = (
        "seed", "extinct", "pop_end", "role_counts_end",
        "w1_tick", "w2_tick", "w3_tick", "w4_tick", "w5_tick", "w6_tick", "w7_tick",
        "zl_ignitions_all", "zl_ignitions_sustained", "total_U_eaten",
        "winter_halo_enrich", "winter_shelter_enrich",
        "mi_emit_end", "mi_hear_end", "mi_mark_end",
        "dialect_pitch", "w7_synergy_bits", "w7_world_model_gain", "trajectory",
    )
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    if len(w["role_counts_end"]) != 4 or len(w["dialect_pitch"]) != 4:
        raise VerificationError(f"{ctx} invalid role_counts_end or dialect_pitch length")


def verify_datasets() -> tuple[list[str], dict[str, Any]]:
    msgs: list[str] = []
    rung_keys = ("w1_tick", "w2_tick", "w3_tick", "w4_tick", "w5_tick", "w6_tick", "w7_tick")

    ens = load_json_strict(RESULTS_DIR / "ow_ensemble.json")
    worlds = ens.get("worlds", [])
    if len(worlds) != 40:
        raise VerificationError(f"ow_ensemble.json expected 40 worlds, got {len(worlds)}")
    for i, w in enumerate(worlds):
        _check_ow_world(w, f"ow_ensemble.worlds[{i}]")
    r_cnts = {rk[:2].upper(): sum(1 for w in worlds if w[rk] >= 0) for rk in rung_keys}
    msgs.append(f"[3a. ow_ensemble.json] PASS (40 worlds, rungs={r_cnts})")

    ctrls = (
        ("ow_ctrl_no_catalysis.json", "3b", "no_catalysis"),
        ("ow_ctrl_clueless.json", "3c", "clueless"),
        ("ow_ctrl_no_exothermic.json", "3d", "no_exothermic"),
        ("ow_ctrl_no_signals.json", "3e", "no_signals"),
        ("ow_ctrl_no_marks.json", "3f", "no_marks"),
    )
    for fname, label, flag in ctrls:
        d = load_json_strict(RESULTS_DIR / fname)
        if d.get("config", {}).get(flag) is not True:
            raise VerificationError(f"{fname} config.{flag} must be true")
        cw = d.get("worlds", [])
        if len(cw) != 16:
            raise VerificationError(f"{fname} expected 16 worlds, got {len(cw)}")
        for i, w in enumerate(cw):
            _check_ow_world(w, f"{fname}.worlds[{i}]")
        if flag == "no_catalysis":
            if any(w["pop_end"] != 0 or any(w[rk] >= 0 for rk in rung_keys) for w in cw):
                raise VerificationError("ow_ctrl_no_catalysis.json must have 0 life and 0 rungs")
        elif flag == "no_signals":
            if any(w["w5_tick"] >= 0 for w in cw):
                raise VerificationError("ow_ctrl_no_signals.json must have W5=0/16")
        elif flag == "no_marks":
            if any(w["w6_tick"] >= 0 for w in cw):
                raise VerificationError("ow_ctrl_no_marks.json must have W6=0/16")
        cr = {rk[:2].upper(): sum(1 for w in cw if w[rk] >= 0) for rk in ("w1_tick", "w4_tick", "w5_tick", "w6_tick", "w7_tick")}
        msgs.append(f"[{label}. {fname}] PASS (16 worlds, subset={cr})")

    rep = load_json_strict(RESULTS_DIR / "ow_replay_full.json")
    rframes = rep.get("frames", [])
    if len(rframes) != 160 or not rep.get("champion_weights"):
        raise VerificationError(f"ow_replay_full.json invalid frames ({len(rframes)}) or missing champion_weights")
    if rframes[0].get("tick") != 0 or rframes[0].get("pop") != 0:
        raise VerificationError(f"ow_replay_full.json must start at tick=0, pop=0 (got tick={rframes[0].get('tick')}, pop={rframes[0].get('pop')})")
    for i, f in enumerate(rframes):
        for gk in ("T24", "F24", "U24", "C24"):
            if len(f.get(gk, [])) != 576:
                raise VerificationError(f"ow_replay_full.frames[{i}].{gk} len != 576")
    msgs.append(f"[3g. ow_replay_full.json] PASS (160 frames, tick0_pop={rframes[0]['pop']}, end_pop={rframes[-1]['pop']})")

    ss = load_json_strict(RESULTS_DIR / "ow_summary_stats.json")
    for grp in ("evolved", "no_catalysis", "clueless", "no_exothermic", "no_signals", "no_marks"):
        if grp not in ss.get("groups", {}):
            raise VerificationError(f"ow_summary_stats.json missing group {grp!r}")
    if "tests" not in ss or "dialect_divergence" not in ss:
        raise VerificationError("ow_summary_stats.json missing tests or dialect_divergence")
    msgs.append("[3h. ow_summary_stats.json] PASS (all 6 groups + tests + dialect_divergence, zero NaN/Inf)")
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
    if not OW_FIG.exists() or not OW_FIG.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") or OW_FIG.stat().st_size < 5000:
        raise VerificationError(f"Invalid or missing PNG: {OW_FIG}")
    msgs.append(f"[4a. fig_full_evolution_ladder.png] PASS ({OW_FIG.stat().st_size} bytes)")

    if not OW_HTML.exists():
        raise VerificationError(f"Missing HTML: {OW_HTML}")
    txt = OW_HTML.read_text(encoding="utf-8")
    ins = _HtmlInspector()
    ins.feed(txt)
    if ins.external_refs or re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", txt, re.IGNORECASE):
        raise VerificationError(f"External URLs in omni_world_live.html: {ins.external_refs}")
    if not ins.inline_scripts:
        raise VerificationError("No inline <script> in omni_world_live.html")

    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(ins.inline_scripts):
            f = Path(tmp) / f"ow_{i}.js"
            f.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"node --check failed on script[{i}]: {chk.stderr}")

    combined_js = "\n".join(ins.inline_scripts)
    m = re.search(r"const\s+OW_DATA\s*=\s*(\{.*?\});\s*\n", combined_js, re.DOTALL)
    if not m:
        raise VerificationError("Could not locate `const OW_DATA = {...};` in omni_world_live.html")
    ow_data = json.loads(m.group(1), parse_constant=_reject_non_finite)
    check_no_nan_inf(ow_data, "omni_world_live.html:OW_DATA")
    if len(ow_data["replay"]["frames"]) != len(raw["rep"]["frames"]):
        raise VerificationError("OW_DATA replay frame count mismatch")
    # Regression checks for Tab 1 fixes
    for scaled_expr in ("10.0 / 255.0", "20.0 / 255.0", "4.0 / 255.0"):
        if scaled_expr not in combined_js:
            raise VerificationError(f"Missing uint8 decoding scale {scaled_expr!r} in drawTab1")
    for rk in ("W1", "W2", "W3", "W4", "W5", "W6", "W7"):
        if f'"{rk}"' not in combined_js or rk not in ow_data["replay"]["milestones"]:
            raise VerificationError(f"Missing uppercase rung key {rk!r} in RUNG_META or replay.milestones")
    if "liveRoles" not in combined_js:
        raise VerificationError("Missing liveRoles creature tally in drawTab1")

    visible_text = " ".join(ins.visible_chunks).lower()
    for term in ("wilcoxon", "hordijk", "kolmogorov", "levenshtein", "arrhenius", "freidlin", "p-value", "p value"):
        if term in visible_text:
            raise VerificationError(f"Forbidden jargon {term!r} found in visible text of omni_world_live.html")

    if not ins.canvases:
        raise VerificationError("No <canvas> elements in omni_world_live.html")
    for i, c in enumerate(ins.canvases):
        if c.get("role") != "img" or not (c.get("aria-label") or "").strip():
            raise VerificationError(f"canvas[{i}] missing role='img' or aria-label")
    if ins.aria_live_count < 1:
        raise VerificationError("Missing aria-live='polite'")
    if "prefers-reduced-motion" not in txt:
        raise VerificationError("Missing @media (prefers-reduced-motion: reduce)")
    msgs.append(
        f"[4b. omni_world_live.html] PASS ({OW_HTML.stat().st_size} bytes, 0 external refs, OW_DATA valid, "
        f"{len(ins.canvases)} accessible canvases, {ins.aria_live_count} aria-live regions, node --check exit 0, 0 jargon)"
    )

    if not OW_PROOF.exists() or OW_PROOF.stat().st_size < 2000:
        raise VerificationError(f"Missing or incomplete proof doc: {OW_PROOF}")
    msgs.append(f"[4c. full_evolution_what_proof.md] PASS ({OW_PROOF.stat().st_size} bytes)")
    return msgs


def verify_workspace_clean() -> str:
    if WORKSPACE_DIR is None or not WORKSPACE_DIR.exists():
        return "SKIP (EVOLUTION_WORKSPACE_DIR not set)"
    pats = ("sim_omni_world", "ow_ensemble", "ow_ctrl_", "ow_replay_full", "ow_summary_stats", "fig_full_evolution_ladder", "omni_world_live", "full_evolution_what_proof", "verify_omni_world")
    hits = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".worktrees", ".venv", "__pycache__")]
        for fn in files:
            if any(p in fn for p in pats):
                hits.append(os.path.join(root, fn))
    if hits:
        raise VerificationError(f"OMNI-WORLD files leaked into workspace: {hits[:5]}")
    return f"[5. workspace boundary] PASS (0 OMNI-WORLD files leaked into {WORKSPACE_DIR})"


def main() -> int:
    msgs: list[str] = []
    try:
        msgs.extend(verify_physics_and_determinism())
        msgs.append(verify_zero_hardcoded_identifiers_in_run_tick())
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
    print("ALL OMNI-WORLD INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
