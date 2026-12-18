#!/usr/bin/env python3
"""Independent verification suite for the Academic Paper Package under paper_submission/."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ART_DIR = Path(__file__).resolve().parent.parent
SCRATCH_DIR = ART_DIR / "scratch"
RESULTS_DIR = SCRATCH_DIR / "results"
PKG_DIR = ART_DIR / "paper_submission"
WORKSPACE_DIR = Path(os.environ["EVOLUTION_WORKSPACE_DIR"]) if os.environ.get("EVOLUTION_WORKSPACE_DIR") else None

EXPECTED_BIBKEYS = {
    "turing1936", "shannon1948", "landauer1961", "conant1970", "eigen1971",
    "kauffman1986", "szathmary1987", "bennett1988", "langton1990", "maynardsmith1995",
    "west1997", "geritz1998", "weitzman1998", "bedau2000", "lloyd2002",
    "lenski2003", "cook2004", "hordijk2004", "wrangham2009", "england2013",
    "aguerayarcas2024",
}


class VerificationError(AssertionError):
    """Raised when any paper package check fails."""


def _assert_token(haystack: str, needle: str, ctx: str) -> None:
    if needle not in haystack:
        raise VerificationError(f"Missing expected metric {needle!r} in {ctx}")


def verify_latex_and_bib() -> tuple[str, str, list[str]]:
    bib_path = PKG_DIR / "references.bib"
    tex_path = PKG_DIR / "paper.tex"
    guide_path = PKG_DIR / "SUBMISSION_GUIDE.md"
    for p in (bib_path, tex_path, guide_path):
        if not p.exists():
            raise VerificationError(f"Missing required file: {p}")

    bib_txt = bib_path.read_text(encoding="utf-8")
    tex_txt = tex_path.read_text(encoding="utf-8")
    guide_txt = guide_path.read_text(encoding="utf-8")

    bib_keys = set(re.findall(r"@\w+\{([^,\s]+),", bib_txt))
    if bib_keys != EXPECTED_BIBKEYS:
        raise VerificationError(f"BibTeX keys mismatch: missing={EXPECTED_BIBKEYS - bib_keys}, extra={bib_keys - EXPECTED_BIBKEYS}")

    cite_groups = re.findall(r"\\cite[tp]?\*?\{([^}]+)\}", tex_txt)
    cited_keys = {k.strip() for grp in cite_groups for k in grp.split(",") if k.strip()}
    if cited_keys != bib_keys:
        raise VerificationError(f"Cite vs BibTeX mismatch: missing={cited_keys - bib_keys}, orphans={bib_keys - cited_keys}")

    if tex_txt.count("{") != tex_txt.count("}"):
        raise VerificationError(f"Unbalanced braces in paper.tex ({tex_txt.count('{')} vs {tex_txt.count('}')})")
    if bib_txt.count("{") != bib_txt.count("}"):
        raise VerificationError(f"Unbalanced braces in references.bib ({bib_txt.count('{')} vs {bib_txt.count('}')})")

    begins = re.findall(r"\\begin\{([^}]+)\}", tex_txt)
    ends = re.findall(r"\\end\{([^}]+)\}", tex_txt)
    if len(begins) != len(ends):
        raise VerificationError(f"Unbalanced \\begin/\\end count in paper.tex: {len(begins)} vs {len(ends)}")

    if re.search(r"\b(TODO|FIXME|TBD|XXX)\b", tex_txt + "\n" + guide_txt):
        raise VerificationError("Found TODO/FIXME/TBD/XXX placeholder in paper.tex or SUBMISSION_GUIDE.md")

    figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex_txt)
    if len(figs) != 7:
        raise VerificationError(f"Expected 7 figure includes in paper.tex, found {len(figs)}: {figs}")

    # Strict pdflatex source hygiene checks
    if "**" in tex_txt:
        raise VerificationError("Leaked Markdown '**' bold syntax in paper.tex")
    if "`" in tex_txt.replace("``", ""):
        raise VerificationError("Leaked Markdown single backtick in paper.tex")
    if "\u2014" in tex_txt:
        raise VerificationError("Raw UTF-8 em-dash (U+2014) found in paper.tex; use '---'")

    outside_tab = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", tex_txt, flags=re.S)
    outside_tab = re.sub(r"\\usepackage\[[^\]]*\]\{[^}]*\}", "", outside_tab)
    if re.search(r"(?<!\\)&", outside_tab):
        raise VerificationError("Unescaped '&' found outside tabular environment in paper.tex")

    scrubbed = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", tex_txt, flags=re.S)
    scrubbed = re.sub(r"\$[^$]+\$", " ", scrubbed)
    scrubbed = re.sub(r"\\(?:label|ref|includegraphics|url|href|cite[tp]?\*?)(?:\[[^\]]*\])?\{[^}]*\}", " ", scrubbed)
    scrubbed = scrubbed.replace(r"\_", " ")
    if "_" in scrubbed:
        raise VerificationError("Unescaped '_' outside math/commands in paper.tex")

    # Balanced-brace tabular column-count check
    def _read_braced(s: str, start: int) -> tuple[str, int]:
        d = 1
        j = start + 1
        while j < len(s) and d > 0:
            if s[j] == "{":
                d += 1
            elif s[j] == "}":
                d -= 1
            j += 1
        return s[start + 1:j - 1], j

    pos = 0
    tab_count = 0
    while True:
        idx = tex_txt.find(r"\begin{tabular}", pos)
        if idx < 0:
            break
        bstart = tex_txt.find("{", idx + len(r"\begin{tabular}"))
        spec, body_start = _read_braced(tex_txt, bstart)
        bend = tex_txt.find(r"\end{tabular}", body_start)
        if bend < 0:
            raise VerificationError("Unclosed \\begin{tabular} in paper.tex")
        tab_count += 1
        spec_clean = re.sub(r"@\{[^}]*\}", "", spec)
        ncols = sum(1 for c in spec_clean if c in "lcrpX")
        tbody = re.sub(r"\\(toprule|midrule|bottomrule)", "", tex_txt[body_start:bend])
        rows = [r.strip() for r in tbody.split(r"\\") if r.strip()]
        for ri, row in enumerate(rows):
            row_cols = len(re.findall(r"(?<!\\)&", row)) + 1
            if row_cols != ncols:
                raise VerificationError(f"Table {tab_count} row {ri} has {row_cols} cols, spec {spec!r} expects {ncols}")
        pos = bend + len(r"\end{tabular}")

    return (
        tex_txt,
        f"[1. LaTeX + BibTeX] PASS (21/21 bibkeys matched, brace_depth=0, {len(begins)} balanced \\begin/\\end pairs, {tab_count} clean tables, 0 pdflatex/TODO issues)",
        figs,
    )


def verify_figures(figs: list[str]) -> str:
    for rel in figs:
        pkg_fig = PKG_DIR / rel
        src_fig = ART_DIR / Path(rel).name
        if not pkg_fig.exists() or not src_fig.exists():
            raise VerificationError(f"Missing figure file: pkg={pkg_fig.exists()} src={src_fig.exists()} ({rel})")
        h_pkg = hashlib.sha256(pkg_fig.read_bytes()).hexdigest()
        h_src = hashlib.sha256(src_fig.read_bytes()).hexdigest()
        if h_pkg != h_src:
            raise VerificationError(f"Figure SHA-256 mismatch for {rel}: {h_pkg} != {h_src}")
    return f"[2. Figures SHA-256] PASS ({len(figs)}/7 figures in paper_submission/figures/ byte-identical to $ART/*.png)"


def verify_html_and_pdf(figs: list[str]) -> tuple[str, list[str]]:
    html_path = PKG_DIR / "paper_print.html"
    pdf_path = PKG_DIR / "paper.pdf"
    if not html_path.exists():
        raise VerificationError(f"Missing {html_path}")
    if not pdf_path.exists():
        raise VerificationError(f"Missing {pdf_path}")

    html_txt = html_path.read_text(encoding="utf-8")
    if re.search(r"<(script|link|img)[^>]+(src|href)\s*=\s*['\"]?https?://", html_txt, re.IGNORECASE):
        raise VerificationError("External http/https link found in paper_print.html")
    for rel in figs:
        if rel not in html_txt:
            raise VerificationError(f"Missing figure reference {rel!r} in paper_print.html")

    info = subprocess.check_output(["pdfinfo", str(pdf_path)], text=True)
    m_pages = re.search(r"Pages:\s+(\d+)", info)
    if not m_pages or int(m_pages.group(1)) < 2:
        raise VerificationError(f"Invalid PDF page count from pdfinfo: {info!r}")
    pages = int(m_pages.group(1))

    pdf_txt = subprocess.check_output(["pdftotext", str(pdf_path), "-"], text=True)
    leaks = re.findall(r"(\\[A-Za-z_]{2,}|\\%|\*\*|\[\?\]|leftrightarrow|\bTODO\b|\bNaN\b|\$)", pdf_txt)
    if leaks:
        raise VerificationError(f"Leaked raw LaTeX/placeholder tokens in paper.pdf text: {leaks[:10]}")
    if "piℏ" in pdf_txt or "πℏ" not in pdf_txt:
        raise VerificationError("Expected rendered Unicode 'πℏ' (and zero 'piℏ') in paper.pdf text")

    return pdf_txt, [
        f"[4a. paper_print.html] PASS ({html_path.stat().st_size} bytes, 0 external http/https links, all 7 local figures referenced)",
        f"[4b. paper.pdf] PASS ({pdf_path.stat().st_size} bytes, {pages} pages, {len(pdf_txt)} chars extracted, 0 raw LaTeX/$ /TODO/NaN leaks, πℏ verified)",
    ]


def verify_author_and_sections(tex_txt: str, pdf_txt: str) -> str:
    norm_pdf = re.sub(r"\s+", " ", pdf_txt)
    required = [
        "Amir Hossein Vahedi",
        "work.vahedi@gmail.com",
        "0009-0006-4036-7052",
        "github.com/canoir",
        "Keywords",
        "Code and Data Availability",
        "Competing Interests",
        "AI-Assisted",
    ]
    for tok in required:
        _assert_token(tex_txt, tok, "paper.tex")
        _assert_token(norm_pdf, tok, "paper.pdf")
    return f"[4c. Metadata & declarations] PASS ({len(required)}/{len(required)} required tokens verified in paper.tex and paper.pdf)"


def verify_metric_parity(tex_txt: str, pdf_txt: str) -> str:
    ss = json.loads((RESULTS_DIR / "summary_stats.json").read_text(encoding="utf-8"))
    ge_ens = json.loads((RESULTS_DIR / "ge_ensemble.json").read_text(encoding="utf-8"))
    ge_tr = json.loads((RESULTS_DIR / "ge_transplants.json").read_text(encoding="utf-8"))
    hw = json.loads((RESULTS_DIR / "hw_summary_stats.json").read_text(encoding="utf-8"))
    ow = json.loads((RESULTS_DIR / "ow_summary_stats.json").read_text(encoding="utf-8"))

    # Compute exact summary facts directly from JSONs
    ua_lev = f"{ss['universe_a']['convergence']['levenshtein_all_t34']['median']:.4f}"
    ua_jac = f"{ss['universe_a']['convergence']['functional_jaccard_t34']['median']:.4f}"
    ua_abl_p = f"{ss['universe_a']['ablation_no_stepping']['fisher_t3plus_p']:.4f}"

    ub_raf_jac = f"{ss['universe_b']['convergence']['raf_mol_jaccard']['median']:.4f}"
    ub_ms_jac = f"{ss['universe_b']['convergence']['milestone_jaccard']['median']:.4f}"
    ub_speedup = f"{ss['universe_b']['acceleration']['speedup_ratio']['median']:.4f}"

    ge_e4 = sum(1 for w in ge_ens["worlds"] if w["e4_arms_race_tick"] >= 0)
    ge_e5 = sum(1 for w in ge_ens["worlds"] if w["e5_proto_lang_tick"] >= 0)
    ge_inv = sum(1 for p in ge_tr["pairs"] if p["alien_descendants_end"] > 0)
    pitches = [w["dominant_pitch_for_ctx"] for w in ge_ens["worlds"]]
    agree = sum(a == b for p1, p2 in itertools.combinations(pitches, 2) for a, b in zip(p1, p2))
    total_slots = 4 * (len(pitches) * (len(pitches) - 1) // 2)
    ge_div_pct = f"{100.0 * (1.0 - agree / total_slots):.2f}%"

    hw_s3_sum = str(int(hw["groups"]["evolved"]["metrics"]["zero_lightning_ignitions_sustained"]["sum"]))
    hw_s3_med = f"{hw['groups']['evolved']['metrics']['zero_lightning_ignitions_sustained']['median']:.1f}"
    hw_halo_p = f"{hw['tests']['evolved_vs_clueless']['halo_enrichment_mwu']['p']:.4f}"

    ow_zl_sum = str(int(ow["groups"]["evolved"]["metrics"]["zl_ignitions_sustained"]["sum"]))
    ow_div_pct = f"{100.0 * ow['dialect_divergence']['divergence_rate']:.1f}%"
    ow_w7_gain = f"{ow['groups']['evolved']['metrics']['w7_world_model_gain']['median']:.4f}"
    ow_w7_p = f"{ow['tests']['evolved_vs_clueless']['w7_world_model_gain_mwu']['p']:.4f}"
    ow_w7_syn = f"{ow['groups']['evolved']['metrics']['w7_synergy_bits']['median']:.4f}"

    expected_tokens = [
        ua_lev, ua_jac, ua_abl_p,
        ub_raf_jac, ub_ms_jac, ub_speedup,
        f"{ge_e4}/50", f"{ge_e5}/50", f"{ge_inv}/20", ge_div_pct,
        hw_s3_sum, hw_s3_med, hw_halo_p,
        ow_zl_sum, ow_div_pct, ow_w7_gain, ow_w7_p, ow_w7_syn,
    ]
    for tok in expected_tokens:
        _assert_token(tex_txt, tok.replace("%", "\\%"), "paper.tex")
        _assert_token(pdf_txt, tok, "paper.pdf")

    return f"[3. Metric parity] PASS ({len(expected_tokens)}/{len(expected_tokens)} exact JSON metrics verified in both paper.tex and paper.pdf)"


def verify_reproducibility_zip() -> str:
    zpath = PKG_DIR / "reproducibility_bundle.zip"
    if not zpath.exists():
        raise VerificationError(f"Missing {zpath}")
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise VerificationError(f"Corrupt member in reproducibility_bundle.zip: {bad}")
        names = set(zf.namelist())
    required = {
        "README.md",
        "simulators/sim_universe_a.cpp",
        "simulators/sim_universe_b.cpp",
        "simulators/sim_grid_earth.cpp",
        "simulators/sim_hearth_world.cpp",
        "simulators/sim_omni_world.cpp",
        "tests/verify_invariants.py",
        "tests/verify_grid_earth.py",
        "tests/verify_hearth_world.py",
        "tests/verify_omni_world.py",
        "tests/verify_paper_package.py",
        "analysis/analyze_and_plot.py",
        "analysis/build_story_mode.py",
        "analysis/build_grid_earth_viz.py",
        "analysis/build_hearth_viz.py",
        "analysis/build_omni_viz.py",
        "analysis/build_paper_pdf.py",
    }
    missing = required - names
    if missing:
        raise VerificationError(f"reproducibility_bundle.zip missing expected files: {sorted(missing)}")
    return f"[5a. Reproducibility zip] PASS (testzip=None, {len(names)} files verified including README.md, 5 .cpp, 5 verify_*.py, 6 analysis scripts)"


def verify_overleaf_zip(figs: list[str]) -> str:
    zpath = PKG_DIR / "overleaf_upload.zip"
    if not zpath.exists():
        raise VerificationError(f"Missing {zpath}")
    with zipfile.ZipFile(zpath) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise VerificationError(f"Corrupt member in overleaf_upload.zip: {bad}")
        names = set(zf.namelist())
    required = {"paper.tex", "references.bib"} | {f"figures/{Path(rel).stem}.jpg" for rel in figs}
    if names != required:
        raise VerificationError(f"overleaf_upload.zip mismatch: missing={sorted(required - names)}, extra={sorted(names - required)}")
    return f"[5b. Overleaf zip] PASS (testzip=None, {len(names)} files verified: paper.tex, references.bib, 7 figures/*.jpg)"


def verify_workspace_clean() -> str:
    if WORKSPACE_DIR is None or not WORKSPACE_DIR.exists():
        return "SKIP (EVOLUTION_WORKSPACE_DIR not set)"
    pats = ("paper_submission", "paper.tex", "paper_print.html", "paper.pdf", "reproducibility_bundle.zip", "SUBMISSION_GUIDE.md", "build_paper_pdf", "verify_paper_package")
    hits = []
    for r, dirs, files in os.walk(WORKSPACE_DIR):
        dirs[:] = [d for d in dirs if d not in (".git", "node_modules", ".worktrees", ".venv", "__pycache__")]
        for fn in files:
            if any(p in fn for p in pats):
                hits.append(os.path.join(r, fn))
    if hits:
        raise VerificationError(f"Paper package files leaked into workspace: {hits[:5]}")
    return f"[6. Workspace boundary] PASS (0 paper-submission files leaked into {WORKSPACE_DIR})"


def main() -> int:
    msgs: list[str] = []
    try:
        tex_txt, msg1, figs = verify_latex_and_bib()
        msgs.append(msg1)
        msgs.append(verify_figures(figs))
        pdf_txt, hp_msgs = verify_html_and_pdf(figs)
        msgs.append(verify_metric_parity(tex_txt, pdf_txt))
        msgs.extend(hp_msgs)
        msgs.append(verify_author_and_sections(tex_txt, pdf_txt))
        msgs.append(verify_reproducibility_zip())
        msgs.append(verify_overleaf_zip(figs))
        msgs.append(verify_workspace_clean())
    except (VerificationError, subprocess.CalledProcessError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        for m in msgs:
            print(m)
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    for m in msgs:
        print(m)
    print("ALL ACADEMIC PAPER PACKAGE INVARIANTS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
