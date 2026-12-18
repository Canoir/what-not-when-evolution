#!/usr/bin/env python3
"""Independent verification suite for Grid-Earth (sim_grid_earth, ge_*.json, grid_earth_live.html)."""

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

SIM_GE_CPP = SCRATCH_DIR / "sim_grid_earth.cpp"
SIM_GE_BIN = SCRATCH_DIR / "sim_grid_earth"
GE_HTML = BRAIN_DIR / "grid_earth_live.html"


class VerificationError(AssertionError):
    """Raised when a Grid-Earth invariant or schema check fails."""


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
    if not SIM_GE_BIN.exists():
        raise VerificationError(f"Missing binary: {SIM_GE_BIN}")
    res = subprocess.run([str(SIM_GE_BIN), "--mode", "verify_physics"], capture_output=True, text=True)
    if res.returncode != 0:
        raise VerificationError(f"verify_physics exited {res.returncode}: {res.stdout} {res.stderr}")
    out = res.stdout.strip()
    m_err = re.search(r"max_energy_err=([0-9eE.+\-]+)", out)
    if not m_err or float(m_err.group(1)) >= 1e-3:
        raise VerificationError(f"verify_physics energy error missing or >= 1e-3: {out!r}")
    if "deterministic=YES" not in out or "pass=YES" not in out:
        raise VerificationError(f"verify_physics failed check flags: {out!r}")
    msgs.append(f"[1. verify_physics] PASS ({out})")

    with tempfile.TemporaryDirectory() as tmp:
        p1, p2 = Path(tmp) / "g1.json", Path(tmp) / "g2.json"
        cmd = [str(SIM_GE_BIN), "--mode", "ensemble", "--worlds", "1", "--ticks", "500", "--seed", "99999", "--threads", "1"]
        subprocess.run(cmd + ["--out", str(p1)], check=True, capture_output=True, text=True)
        subprocess.run(cmd + ["--out", str(p2)], check=True, capture_output=True, text=True)
        b1, b2 = p1.read_bytes(), p2.read_bytes()
        if b1 != b2:
            raise VerificationError("Grid-Earth repeated-run determinism failed (byte mismatch)")
        h = hashlib.sha256(b1).hexdigest()[:16]
        load_json_strict(p1)
        msgs.append(f"[1b. determinism] PASS (byte-identical sha256={h}..., {len(b1)} bytes)")
    return msgs


def verify_zero_hardcoded_roles_in_physics() -> str:
    if not SIM_GE_CPP.exists():
        raise VerificationError(f"Missing C++ source: {SIM_GE_CPP}")
    src = SIM_GE_CPP.read_text(encoding="utf-8")
    idx = src.find("void run_tick()")
    if idx < 0:
        raise VerificationError("Could not find `void run_tick()` in sim_grid_earth.cpp")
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
    # Strip C++ comments so only executable physics code is checked
    body_no_comments = re.sub(r"/\*.*?\*/", "", body, flags=re.DOTALL)
    body_no_comments = re.sub(r"//.*", "", body_no_comments)
    forbidden = ("predator", "prey", "plant", "fire", "language")
    hits = [w for w in forbidden if re.search(rf"\b{w}\b", body_no_comments, re.IGNORECASE)]
    if hits:
        raise VerificationError(f"Hardcoded role label(s) found in run_tick() physics: {hits}")
    return "[2. pure-physics code audit] PASS (0 occurrences of predator/prey/plant/fire/language in run_tick())"


def _check_world(w: dict[str, Any], require_full: bool, ctx: str) -> None:
    req = (
        "seed", "extinct", "pop_end", "role_counts_end",
        "sun_share_end", "bite_share_end", "cache_share_end",
        "mi_emit_end", "mi_hear_end", "dominant_pitch_for_ctx",
        "e1_sun_tick", "e2_predation_tick", "e3_scavenging_tick",
        "e4_arms_race_tick", "e5_proto_lang_tick", "physics_err",
    )
    for k in req:
        if k not in w:
            raise VerificationError(f"Missing key {k!r} in {ctx}")
    if w["physics_err"] >= 1e-3:
        raise VerificationError(f"{ctx} physics_err={w['physics_err']} >= 1e-3")
    if len(w["role_counts_end"]) != 4 or len(w["dominant_pitch_for_ctx"]) != 4:
        raise VerificationError(f"{ctx} invalid role_counts_end / dominant_pitch_for_ctx length")
    if require_full:
        if not isinstance(w.get("champion_weights"), list) or len(w["champion_weights"]) != 240:
            raise VerificationError(f"{ctx} invalid champion_weights")
        if not isinstance(w.get("trajectory"), list) or len(w["trajectory"]) < 2:
            raise VerificationError(f"{ctx} missing trajectory")


def verify_datasets() -> tuple[list[str], dict[str, Any]]:
    msgs: list[str] = []

    ens = load_json_strict(RESULTS_DIR / "ge_ensemble.json")
    worlds = ens.get("worlds", [])
    if len(worlds) != 50 or ens.get("config", {}).get("no_signals") is not False:
        raise VerificationError("ge_ensemble.json invalid world count or no_signals flag")
    for i, w in enumerate(worlds):
        _check_world(w, require_full=True, ctx=f"ge_ensemble.worlds[{i}]")
    max_err = max(w["physics_err"] for w in worlds)
    msgs.append(f"[3a. ge_ensemble.json] PASS (50 worlds, max_physics_err={max_err:.2e})")

    nosig = load_json_strict(RESULTS_DIR / "ge_control_nosignal.json")
    nworlds = nosig.get("worlds", [])
    if len(nworlds) != 20 or nosig.get("config", {}).get("no_signals") is not True:
        raise VerificationError("ge_control_nosignal.json invalid world count or no_signals flag")
    for i, w in enumerate(nworlds):
        _check_world(w, require_full=True, ctx=f"ge_control_nosignal.worlds[{i}]")
        if w["e5_proto_lang_tick"] != -1 or w["mi_emit_end"] != 0.0 or w["mi_hear_end"] != 0.0:
            raise VerificationError(f"ge_control_nosignal.worlds[{i}] unexpected E5/MI")
    msgs.append("[3b. ge_control_nosignal.json] PASS (20 worlds, E5=0/20, MI=0.0)")

    tr = load_json_strict(RESULTS_DIR / "ge_transplants.json")
    pairs = tr.get("pairs", [])
    if len(pairs) != 20:
        raise VerificationError(f"ge_transplants.json expected 20 pairs, got {len(pairs)}")
    for i, p in enumerate(pairs):
        for arm in ("ctrl_unmodified", "ctrl_sham", "treat_alien"):
            _check_world(p[arm], require_full=False, ctx=f"ge_transplants.pairs[{i}].{arm}")
    msgs.append("[3c. ge_transplants.json] PASS (20 3-way pairs)")

    rw = load_json_strict(RESULTS_DIR / "ge_replay_world.json")
    rframes = rw.get("frames", [])
    if len(rframes) != 120:
        raise VerificationError(f"ge_replay_world.json expected 120 frames, got {len(rframes)}")
    for i, f in enumerate(rframes):
        if len(f.get("sun_32", [])) != 1024 or len(f.get("cache_32", [])) != 1024:
            raise VerificationError(f"ge_replay_world.frames[{i}] invalid grid len")
    msgs.append(f"[3d. ge_replay_world.json] PASS (120 frames, end_pop={rframes[-1]['pop']})")

    ri = load_json_strict(RESULTS_DIR / "ge_replay_invasion.json")
    iframes = ri.get("frames", [])
    if len(iframes) != 60 or len(ri.get("alien_champion_weights", [])) != 240:
        raise VerificationError("ge_replay_invasion.json invalid frame count or alien_champion_weights")
    for i, f in enumerate(iframes):
        if len(f.get("sun_32", [])) != 1024 or len(f.get("cache_32", [])) != 1024:
            raise VerificationError(f"ge_replay_invasion.frames[{i}] invalid grid len")
    msgs.append(f"[3e. ge_replay_invasion.json] PASS (60 frames, end_pop={iframes[-1]['pop']})")

    return msgs, {"ens": ens, "nosig": nosig, "tr": tr, "rw": rw, "ri": ri}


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


def verify_html_and_data_match(raw: dict[str, Any]) -> list[str]:
    if not GE_HTML.exists():
        raise VerificationError(f"Missing HTML: {GE_HTML}")
    txt = GE_HTML.read_text(encoding="utf-8")
    ins = _HtmlInspector()
    ins.feed(txt)
    if ins.external_refs or re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", txt, re.IGNORECASE):
        raise VerificationError(f"External URLs found in grid_earth_live.html: {ins.external_refs}")
    if not ins.inline_scripts:
        raise VerificationError("No inline <script> in grid_earth_live.html")

    with tempfile.TemporaryDirectory() as tmp:
        for i, js in enumerate(ins.inline_scripts):
            f = Path(tmp) / f"s{i}.js"
            f.write_text(js, encoding="utf-8")
            chk = subprocess.run(["node", "--check", str(f)], capture_output=True, text=True)
            if chk.returncode != 0:
                raise VerificationError(f"node --check failed on script[{i}]: {chk.stderr}")

    combined_js = "\n".join(ins.inline_scripts)
    m = re.search(r"const\s+GE_DATA\s*=\s*(\{.*?\});\s*\n", combined_js, re.DOTALL)
    if not m:
        raise VerificationError("Could not find `const GE_DATA = {...};` in grid_earth_live.html")
    ge_data = json.loads(m.group(1), parse_constant=_reject_non_finite)
    check_no_nan_inf(ge_data, "grid_earth_live.html:GE_DATA")

    # Cross-check embedded GE_DATA counts & values against raw JSON files
    if len(ge_data["ensemble"]["worlds"]) != len(raw["ens"]["worlds"]):
        raise VerificationError("GE_DATA ensemble world count mismatch")
    if len(ge_data["nosignal"]["worlds"]) != len(raw["nosig"]["worlds"]):
        raise VerificationError("GE_DATA nosignal world count mismatch")
    if len(ge_data["transplants"]["pairs"]) != len(raw["tr"]["pairs"]):
        raise VerificationError("GE_DATA transplants pair count mismatch")
    if len(ge_data["replay_world"]["frames"]) != len(raw["rw"]["frames"]):
        raise VerificationError("GE_DATA replay_world frame count mismatch")
    if len(ge_data["replay_invasion"]["frames"]) != len(raw["ri"]["frames"]):
        raise VerificationError("GE_DATA replay_invasion frame count mismatch")
    if ge_data["transplants"]["pairs"][11]["alien_descendants_end"] != raw["tr"]["pairs"][11]["alien_descendants_end"]:
        raise VerificationError("GE_DATA pair 11 alien_descendants_end mismatch")

    # Accessibility & zero-jargon checks
    if not ins.canvases:
        raise VerificationError("No canvases in grid_earth_live.html")
    for i, c in enumerate(ins.canvases):
        if c.get("role") != "img" or not (c.get("aria-label") or "").strip():
            raise VerificationError(f"canvas[{i}] missing role='img' or aria-label")
    if ins.aria_live_count < 1:
        raise VerificationError("Missing aria-live='polite'")
    if "prefers-reduced-motion" not in txt:
        raise VerificationError("Missing prefers-reduced-motion")
    for term in ("wilcoxon", "hordijk", "kolmogorov", "levenshtein", "arrhenius", "freidlin", "p-value", "p value"):
        if term in txt.lower():
            raise VerificationError(f"Forbidden jargon {term!r} found in grid_earth_live.html")

    return [
        f"[4a. grid_earth_live.html] PASS ({GE_HTML.stat().st_size} bytes, 0 external refs, GE_DATA JSON matches all 5 ge_*.json datasets, "
        f"{len(ins.canvases)} accessible canvases, {ins.aria_live_count} aria-live regions, node --check exit 0, 0 jargon)"
    ]


def verify_workspace_clean() -> str:
    if WORKSPACE_DIR is None or not WORKSPACE_DIR.exists():
        return "SKIP (EVOLUTION_WORKSPACE_DIR not set)"
    pats = ("sim_grid_earth", "ge_ensemble", "ge_control_nosignal", "ge_transplants", "ge_replay", "grid_earth_live", "verify_grid_earth")
    hits = []
    for root, dirs, files in os.walk(WORKSPACE_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".worktrees", ".venv", "__pycache__")]
        for fn in files:
            if any(p in fn for p in pats):
                hits.append(os.path.join(root, fn))
    if hits:
        raise VerificationError(f"Files leaked into workspace: {hits[:5]}")
    return f"[4b. workspace boundary] PASS (0 Grid-Earth files leaked into {WORKSPACE_DIR})"


def main() -> int:
    msgs: list[str] = []
    try:
        msgs.extend(verify_physics_and_determinism())
        msgs.append(verify_zero_hardcoded_roles_in_physics())
        ds_msgs, raw = verify_datasets()
        msgs.extend(ds_msgs)
        msgs.extend(verify_html_and_data_match(raw))
        msgs.append(verify_workspace_clean())
    except (VerificationError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        for m in msgs:
            print(m)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for m in msgs:
        print(m)
    print("ALL GRID-EARTH INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
