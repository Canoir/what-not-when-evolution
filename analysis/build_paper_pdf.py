#!/usr/bin/env python3
"""
Build publication-grade paper_print.html, compile paper.pdf via headless Chrome,
and package reproducibility_bundle.zip under paper_submission/.
"""

from __future__ import annotations

import html
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any

BRAIN_DIR = Path(__file__).resolve().parent.parent
SCRATCH_DIR = BRAIN_DIR / "scratch"
PKG_DIR = BRAIN_DIR / "paper_submission"
TEX_PATH = PKG_DIR / "paper.tex"
BIB_PATH = PKG_DIR / "references.bib"
HTML_PATH = PKG_DIR / "paper_print.html"
PDF_PATH = PKG_DIR / "paper.pdf"
ZIP_PATH = PKG_DIR / "reproducibility_bundle.zip"
PAGES_DIR = SCRATCH_DIR / "paper_pages"

# ---------------------------------------------------------------------------
# BibTeX parser
# ---------------------------------------------------------------------------

LATEX_ACCENTS = {
    r"{\"a}": "ä", r"{\"o}": "ö", r"{\"u}": "ü", r"{\'a}": "á", r"{\'e}": "é",
    r"{\'E}": "É", r"{\'i}": "í", r"{\'o}": "ó", r"{\'u}": "ú",
    r"\'a": "á", r"\'e": "é", r"\'E": "É", r"\'i": "í", r"\'o": "ó", r"\'u": "ú",
    r"\"a": "ä", r"\"o": "ö", r"\"u": "ü",
}


def clean_bib_text(s: str) -> str:
    for k, v in LATEX_ACCENTS.items():
        s = s.replace(k, v)
    s = s.replace("{", "").replace("}", "").replace("--", "–").replace("~", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_bib(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    entries: dict[str, dict[str, str]] = {}
    i = 0
    n = len(text)
    while i < n:
        at = text.find("@", i)
        if at < 0:
            break
        lb = text.find("{", at)
        if lb < 0:
            break
        etype = text[at + 1:lb].strip().lower()
        # Find matching brace
        depth = 1
        j = lb + 1
        while j < n and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        body = text[lb + 1:j - 1]
        i = j
        comma = body.find(",")
        if comma < 0:
            continue
        key = body[:comma].strip()
        rest = body[comma + 1:]
        fields: dict[str, str] = {"_type": etype, "_key": key}
        for m in re.finditer(r"(\w+)\s*=\s*\{", rest):
            fk = m.group(1).lower()
            pos = m.end()
            d = 1
            k = pos
            while k < len(rest) and d > 0:
                if rest[k] == "{":
                    d += 1
                elif rest[k] == "}":
                    d -= 1
                k += 1
            fields[fk] = clean_bib_text(rest[pos:k - 1])
        entries[key] = fields
    return entries


def format_bib_entry(e: dict[str, str]) -> str:
    author = html.escape(e.get("author", ""))
    year = html.escape(e.get("year", ""))
    title = html.escape(e.get("title", ""))
    parts = [f"{author} ({year}). {title}."]
    if e.get("journal"):
        vol = e.get("volume", "")
        num = f"({e['number']})" if e.get("number") else ""
        pages = f": {e['pages']}" if e.get("pages") else ""
        parts.append(f"<em>{html.escape(e['journal'])}</em>, {html.escape(vol)}{html.escape(num)}{html.escape(pages)}.")
    elif e.get("booktitle"):
        pages = f", pp. {html.escape(e['pages'])}" if e.get("pages") else ""
        pub = f"{html.escape(e.get('publisher', ''))}"
        parts.append(f"In <em>{html.escape(e['booktitle'])}</em>, {pub}{pages}.")
    elif e.get("publisher"):
        parts.append(f"{html.escape(e['publisher'])}.")
    if e.get("eprint"):
        parts.append(f"arXiv:{html.escape(e['eprint'])} [{html.escape(e.get('primaryclass', ''))}].")
    if e.get("doi"):
        parts.append(f"doi:<code>{html.escape(e['doi'])}</code>.")
    elif e.get("isbn"):
        parts.append(f"ISBN: {html.escape(e['isbn'])}.")
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Balanced-brace helpers + Math & Inline TeX converter
# ---------------------------------------------------------------------------

MATH_SYMS = {
    r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
    r"\theta": "θ", r"\kappa": "κ", r"\lambda": "λ", r"\mu": "μ", r"\sigma": "σ",
    r"\tau": "τ", r"\omega": "ω", r"\Omega": "Ω", r"\Delta": "Δ", r"\Phi": "Φ",
    r"\Sigma": "Σ", r"\eta": "η", r"\hbar": "ℏ", r"\pi": "π",
    r"\le": "≤", r"\ge": "≥", r"\ll": "≪", r"\gg": "≫", r"\neq": "≠",
    r"\cong": "≅", r"\asymp": "≍", r"\approx": "≈", r"\sim": "~",
    r"\to": "→", r"\leftrightarrow": "↔", r"\leadsto": "⇝", r"\uparrow": "↑",
    r"\cap": "∩", r"\subseteq": "⊆", r"\in": "∈", r"\times": "×", r"\cdot": "·",
    r"\propto": "∝", r"\infty": "∞", r"\emptyset": "∅",
    r"\lfloor": "⌊", r"\rfloor": "⌋", r"\langle": "⟨", r"\rangle": "⟩",
    r"\supset": "⊃", r"\dots": "…", r"\mid": " | ",
    r"\ln": "ln", r"\log": "log", r"\exp": "exp", r"\min": "min", r"\max": "max", r"\inf": "inf",
    r"\;": " ", r"\,": " ", r"\:": " ", r"\ ": " ", r"\%": "%",
}

CAL_MAP = {
    "U": "𝒰", "R": "ℛ", "T": "𝒯", "F": "ℱ", "G": "𝒢",
}
BB_MAP = {
    "P": "ℙ", "E": "𝔼", "N": "ℕ", "R": "ℝ",
}


def read_arg(s: str, pos: int) -> tuple[str, int]:
    while pos < len(s) and s[pos].isspace():
        pos += 1
    if pos >= len(s):
        return "", pos
    if s[pos] == "{":
        d = 1
        k = pos + 1
        while k < len(s) and d > 0:
            if s[k] == "{":
                d += 1
            elif s[k] == "}":
                d -= 1
            k += 1
        return s[pos + 1:k - 1], k
    if s[pos] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[pos:])
        if m:
            return m.group(0), pos + len(m.group(0))
    return s[pos], pos + 1


def render_math(expr: str) -> str:
    expr = expr.strip()
    expr = expr.replace(r"\left\lfloor", "⌊").replace(r"\right\rfloor", "⌋")
    expr = expr.replace(r"\left\{", "{").replace(r"\right\}", "}")
    expr = expr.replace(r"\left(", "(").replace(r"\right)", ")")
    expr = expr.replace(r"\left[", "[").replace(r"\right]", "]")
    expr = expr.replace(r"\{", "&#123;").replace(r"\}", "&#125;")
    expr = expr.replace(r"\#", "#").replace(r"\&", "&amp;").replace(r"\_", "_")

    out = []
    i = 0
    n = len(expr)
    while i < n:
        ch = expr[i]
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+|[,:; %])", expr[i:])
            if not m:
                out.append(html.escape(ch))
                i += 1
                continue
            cmd = "\\" + m.group(1)
            i += len(cmd)
            if cmd == r"\frac":
                num, i = read_arg(expr, i)
                den, i = read_arg(expr, i)
                out.append(f'<span class="frac"><span class="num">{render_math(num)}</span><span class="den">{render_math(den)}</span></span>')
            elif cmd == r"\sqrt":
                arg, i = read_arg(expr, i)
                out.append(f"√({render_math(arg)})")
            elif cmd == r"\sum":
                out.append("∑")
            elif cmd in (r"\mathcal", r"\mathbb", r"\operatorname", r"\mathrm", r"\text", r"\texttt"):
                arg, i = read_arg(expr, i)
                if cmd == r"\mathcal":
                    out.append("".join(CAL_MAP.get(c, c) for c in arg))
                elif cmd == r"\mathbb":
                    out.append("".join(BB_MAP.get(c, c) for c in arg))
                elif cmd == r"\text":
                    txt = arg.replace("--", "–")
                    out.append(f'<span class="mtext">{html.escape(txt)}</span>')
                elif cmd == r"\texttt":
                    out.append(f"<code>{html.escape(arg)}</code>")
                else:
                    out.append(f'<span class="mop">{html.escape(arg)}</span>')
            elif cmd == r"\bar":
                arg, i = read_arg(expr, i)
                out.append(f"{render_math(arg)}&#772;")
            elif cmd in MATH_SYMS:
                out.append(MATH_SYMS[cmd])
            else:
                # Fallback clean name
                out.append(html.escape(m.group(1)))
        elif ch == "_":
            arg, i = read_arg(expr, i + 1)
            out.append(f"<sub>{render_math(arg)}</sub>")
        elif ch == "^":
            arg, i = read_arg(expr, i + 1)
            out.append(f"<sup>{render_math(arg)}</sup>")
        elif ch in ("{", "}"):
            i += 1
        elif ch == "<":
            out.append("&lt;")
            i += 1
        elif ch == ">":
            out.append("&gt;")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def render_inline(text: str, labels: dict[str, str], cite_nums: dict[str, int], bib: dict[str, dict[str, str]]) -> str:
    # Convert LaTeX quotes before backtick code spans so ``...'' is never mistaken for `...`
    text = text.replace("``", "“").replace("''", "”")

    # Protect hyperlinks (\href{url}{label} and \url{url}) before -- / ~ transforms
    link_slots: list[str] = []

    def _replace_hrefs(s: str) -> str:
        out = []
        pos = 0
        while pos < len(s):
            idx_h = s.find(r"\href{", pos)
            idx_u = s.find(r"\url{", pos)
            candidates = [x for x in (idx_h, idx_u) if x >= 0]
            if not candidates:
                out.append(s[pos:])
                break
            nxt = min(candidates)
            out.append(s[pos:nxt])
            if nxt == idx_h:
                url_raw, p2 = read_arg(s, nxt + len(r"\href"))
                lbl_raw, p3 = read_arg(s, p2)
                lbl_html = render_inline(lbl_raw, labels, cite_nums, bib)
                link_slots.append(f'<a href="{html.escape(url_raw, quote=True)}">{lbl_html}</a>')
                out.append(f"@@LINK{len(link_slots) - 1}@@")
                pos = p3
            else:
                url_raw, p2 = read_arg(s, nxt + len(r"\url"))
                link_slots.append(f'<a href="{html.escape(url_raw, quote=True)}"><code>{html.escape(url_raw)}</code></a>')
                out.append(f"@@LINK{len(link_slots) - 1}@@")
                pos = p2
        return "".join(out)

    text = _replace_hrefs(text)

    # Protect inline backticks (`...`) and \texttt{...} before en-dash/em-dash conversion
    code_slots: list[str] = []

    def _hold_code(m: re.Match[str]) -> str:
        code_slots.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"@@CODE{len(code_slots) - 1}@@"

    def _hold_texttt(m: re.Match[str]) -> str:
        raw = m.group(1).replace(r"\_", "_")
        code_slots.append(f"<code>{html.escape(raw)}</code>")
        return f"@@CODE{len(code_slots) - 1}@@"

    text = re.sub(r"`([^`]+)`", _hold_code, text)
    text = re.sub(r"\\texttt\{([^{}]*)\}", _hold_texttt, text)

    # Hold math spans $...$
    math_slots: list[str] = []

    def _hold_math(m: re.Match[str]) -> str:
        math_slots.append(f'<span class="math">{render_math(m.group(1))}</span>')
        return f"@@MATH{len(math_slots) - 1}@@"

    text = re.sub(r"\$([^$]+)\$", _hold_math, text)

    # Text formatting macros (iterate for nested)
    text = text.replace("---", "—").replace("--", "–")
    text = text.replace(r"\qquad", "&emsp;&emsp;").replace(r"\quad", "&emsp;")
    text = text.replace(r"\~", "~").replace("~", " ").replace(r"\%", "%").replace(r"\&", "&amp;").replace(r"\#", "#")
    text = text.replace(r"\ ", " ")
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)

    def _sub_cite(m: re.Match[str]) -> str:
        kind = m.group(1)
        keys = [k.strip() for k in m.group(2).split(",")]
        nums = [str(cite_nums[k]) for k in keys if k in cite_nums]
        if kind == "citet" and keys and keys[0] in bib:
            auth = bib[keys[0]].get("author", "").split(",")[0].strip()
            return f"{html.escape(auth)} [{', '.join(nums)}]"
        return f"[{', '.join(nums)}]"

    text = re.sub(r"\\(citep|citet|cite)\{([^}]+)\}", _sub_cite, text)
    text = re.sub(r"\\ref\{([^}]+)\}", lambda m: html.escape(labels.get(m.group(1), "?")), text)

    for _ in range(3):
        text = re.sub(r"\\textbf\{([^{}]*)\}", r"<strong>\1</strong>", text)
        text = re.sub(r"\\emph\{([^{}]*)\}", r"<em>\1</em>", text)
        text = re.sub(r"\\texttt\{([^{}]*)\}", lambda m: f"<code>{m.group(1).replace(chr(92)+'_', '_')}</code>", text)

    text = text.replace(r"\_", "_")

    for idx, val in enumerate(math_slots):
        text = text.replace(f"@@MATH{idx}@@", val)
    for idx, val in enumerate(code_slots):
        text = text.replace(f"@@CODE{idx}@@", val)
    for idx, val in enumerate(link_slots):
        text = text.replace(f"@@LINK{idx}@@", val)
    return text


# ---------------------------------------------------------------------------
# Document parser
# ---------------------------------------------------------------------------

def assign_labels_and_cites(tex: str, bib: dict[str, dict[str, str]]) -> tuple[dict[str, str], dict[str, int], list[str]]:
    # Order citations alphabetically by bib key's first author surname (plainnat style)
    sorted_keys = sorted(bib.keys(), key=lambda k: (bib[k].get("author", k).lower(), bib[k].get("year", "")))
    cite_nums = {k: i + 1 for i, k in enumerate(sorted_keys)}

    labels: dict[str, str] = {}
    sec_n = 0
    sub_n = 0
    def_n = 0
    lem_n = 0
    thm_n = 0
    tab_n = 0
    fig_n = 0
    eq_n = 0

    for m in re.finditer(r"\\(section|subsection|begin)\{([^}]+)\}|\\label\{([^}]+)\}", tex):
        cmd, arg, lbl = m.group(1), m.group(2), m.group(3)
        if cmd == "section":
            sec_n += 1
            sub_n = 0
            last_ctx = str(sec_n)
        elif cmd == "subsection":
            sub_n += 1
            last_ctx = f"{sec_n}.{sub_n}"
        elif cmd == "begin":
            if arg == "definition":
                def_n += 1; last_ctx = str(def_n)
            elif arg == "lemma":
                lem_n += 1; last_ctx = str(lem_n)
            elif arg == "theorem":
                thm_n += 1; last_ctx = str(thm_n)
            elif arg == "table":
                tab_n += 1; last_ctx = str(tab_n)
            elif arg == "figure":
                fig_n += 1; last_ctx = str(fig_n)
            elif arg == "equation":
                eq_n += 1; last_ctx = str(eq_n)
        elif lbl:
            labels[lbl] = last_ctx
    return labels, cite_nums, sorted_keys


def find_cmd_arg(block: str, cmd: str) -> str:
    m = re.search(re.escape(cmd) + r"\s*\{", block)
    if not m:
        return ""
    arg, _ = read_arg(block, m.end() - 1)
    return arg


def render_table_block(block: str, labels: dict[str, str], cite_nums: dict[str, int], bib: dict[str, dict[str, str]]) -> str:
    cap_raw = find_cmd_arg(block, r"\caption")
    caption = render_inline(cap_raw.strip(), labels, cite_nums, bib) if cap_raw else ""
    lbl_m = re.search(r"\\label\{([^}]+)\}", block)
    tnum = labels.get(lbl_m.group(1), "") if lbl_m else ""
    tab_start = re.search(r"\\begin\{tabular\}\s*", block)
    rows_html = []
    if tab_start:
        _, body_pos = read_arg(block, tab_start.end())
        end_pos = block.find(r"\end{tabular}", body_pos)
        tbody = block[body_pos:end_pos] if end_pos >= 0 else block[body_pos:]
        tbody = re.sub(r"\\(toprule|midrule|bottomrule)", "", tbody)
        raw_rows = [r.strip() for r in tbody.split(r"\\") if r.strip()]
        for ri, row in enumerate(raw_rows):
            cells = [render_inline(c.strip(), labels, cite_nums, bib) for c in row.split("&")]
            tag = "th" if ri == 0 else "td"
            rows_html.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
    return (
        '<div class="table-wrap avoid-break">'
        f'<div class="cap"><strong>Table {html.escape(tnum)}.</strong> {caption}</div>'
        f'<table><thead>{rows_html[0] if rows_html else ""}</thead>'
        f'<tbody>{"".join(rows_html[1:])}</tbody></table>'
        "</div>"
    )


def render_figure_block(block: str, labels: dict[str, str], cite_nums: dict[str, int], bib: dict[str, dict[str, str]]) -> str:
    img_m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", block)
    cap_raw = find_cmd_arg(block, r"\caption")
    lbl_m = re.search(r"\\label\{([^}]+)\}", block)
    fnum = labels.get(lbl_m.group(1), "") if lbl_m else ""
    src = img_m.group(1).strip() if img_m else ""
    cap = render_inline(cap_raw.strip(), labels, cite_nums, bib) if cap_raw else ""
    return (
        '<figure class="avoid-break">'
        f'<img src="{html.escape(src)}" alt="Figure {html.escape(fnum)}">'
        f'<figcaption><strong>Figure {html.escape(fnum)}.</strong> {cap}</figcaption>'
        "</figure>"
    )


def convert_tex_to_html(tex: str, bib: dict[str, dict[str, str]]) -> str:
    labels, cite_nums, sorted_keys = assign_labels_and_cites(tex, bib)

    title_m = re.search(r"\\title\{(.*?)\}\n", tex, re.S)
    title_html = render_inline(title_m.group(1).strip(), labels, cite_nums, bib) if title_m else "Paper"

    body_m = re.search(r"\\begin\{document\}(.*)\\end\{document\}", tex, re.S)
    body = body_m.group(1) if body_m else tex
    body = body.replace(r"\maketitle", "")
    body = re.sub(r"\\bibliographystyle\{[^}]*\}", "", body)
    body = re.sub(r"\\bibliography\{[^}]*\}", "", body)

    # Counters for rendered environments
    counters = {"sec": 0, "sub": 0, "definition": 0, "lemma": 0, "theorem": 0, "equation": 0}
    parts: list[str] = []

    def emit_paragraphs(chunk: str) -> None:
        chunk = re.sub(r"\\label\{[^}]+\}", "", chunk)
        chunk = re.sub(r"\\paragraph\{", "\n\n\\\\paragraph{", chunk)
        for p in re.split(r"\n\s*\n", chunk.strip()):
            p = p.strip()
            if not p:
                continue
            if p.startswith(r"\paragraph{"):
                lead, tail_pos = read_arg(p, len(r"\paragraph"))
                rest = p[tail_pos:].strip()
                parts.append(
                    f'<p class="para-lead"><strong>{render_inline(lead, labels, cite_nums, bib)}</strong> '
                    f"{render_inline(rest, labels, cite_nums, bib)}</p>"
                )
            else:
                parts.append(f"<p>{render_inline(p, labels, cite_nums, bib)}</p>")

    pos = 0
    token_re = re.compile(
        r"\\(section\*?|subsection\*?)\{|"
        r"\\begin\{(abstract|definition|lemma|theorem|proof|equation|enumerate|itemize|table|figure)\}"
    )

    while pos < len(body):
        m = token_re.search(body, pos)
        if not m:
            emit_paragraphs(body[pos:])
            break
        if m.start() > pos:
            emit_paragraphs(body[pos:m.start()])

        if m.group(1):  # section / section* / subsection / subsection*
            sec_cmd = m.group(1)
            heading_raw, pos = read_arg(body, m.end() - 1)
            if sec_cmd == "section":
                counters["sec"] += 1
                counters["sub"] = 0
                parts.append(f'<h2>{counters["sec"]}. {render_inline(heading_raw, labels, cite_nums, bib)}</h2>')
            elif sec_cmd == "section*":
                parts.append(f"<h2>{render_inline(heading_raw, labels, cite_nums, bib)}</h2>")
            elif sec_cmd == "subsection":
                counters["sub"] += 1
                parts.append(f'<h3>{counters["sec"]}.{counters["sub"]} {render_inline(heading_raw, labels, cite_nums, bib)}</h3>')
            else:
                parts.append(f"<h3>{render_inline(heading_raw, labels, cite_nums, bib)}</h3>")
        else:
            env = m.group(2)
            end_tag = f"\\end{{{env}}}"
            end_i = body.find(end_tag, m.end())
            if end_i < 0:
                pos = m.end()
                continue
            raw_inner = body[m.end():end_i].strip()
            pos = end_i + len(end_tag)

            if env == "table":
                parts.append(render_table_block(raw_inner, labels, cite_nums, bib))
                continue
            elif env == "figure":
                parts.append(render_figure_block(raw_inner, labels, cite_nums, bib))
                continue

            inner = raw_inner
            # Optional title [Title]
            opt_title = ""
            if env in ("definition", "lemma", "theorem") and inner.startswith("["):
                rb = inner.find("]")
                if rb >= 0:
                    opt_title = inner[1:rb].strip()
                    inner = inner[rb + 1:].strip()
            inner = re.sub(r"\\label\{[^}]+\}", "", inner).strip()

            if env == "abstract":
                parts.append(f'<div class="abstract"><strong>Abstract.</strong> {render_inline(inner, labels, cite_nums, bib)}</div>')
            elif env in ("definition", "lemma", "theorem"):
                counters[env] += 1
                lbl = f"{env.capitalize()} {counters[env]}"
                if opt_title:
                    lbl += f" ({render_inline(opt_title, labels, cite_nums, bib)})"
                inner_html = render_env_inner(inner, labels, cite_nums, bib, counters)
                parts.append(f'<div class="env-box {env} avoid-break"><div class="env-head">{lbl}.</div>{inner_html}</div>')
            elif env == "proof":
                inner_html = render_env_inner(inner, labels, cite_nums, bib, counters)
                parts.append(f'<div class="proof-box"><em>Proof.</em> {inner_html} <span class="qed">□</span></div>')
            elif env == "equation":
                counters["equation"] += 1
                parts.append(f'<div class="eq-row"><span class="math">{render_math(inner)}</span><span class="eq-num">({counters["equation"]})</span></div>')
            elif env in ("enumerate", "itemize"):
                tag = "ol" if env == "enumerate" else "ul"
                items = [x.strip() for x in re.split(r"\\item\s+", inner) if x.strip()]
                lis = "".join(f"<li>{render_inline(it, labels, cite_nums, bib)}</li>" for it in items)
                parts.append(f"<{tag}>{lis}</{tag}>")

    # References section
    refs_html = "".join(
        f'<li id="ref-{html.escape(k)}">{format_bib_entry(bib[k])}</li>'
        for k in sorted_keys
    )
    parts.append(f'<h2 id="references">References</h2><ol class="refs">{refs_html}</ol>')

    return HTML_SHELL.format(title=title_html, body="\n".join(parts))


def render_env_inner(inner: str, labels: dict[str, str], cite_nums: dict[str, int], bib: dict[str, dict[str, str]], counters: dict[str, int]) -> str:
    # Handle nested equation inside definition/theorem
    out = []
    pos = 0
    for m in re.finditer(r"\\begin\{equation\}(.*?)\\end\{equation\}", inner, re.S):
        pre = inner[pos:m.start()].strip()
        if pre:
            out.append(render_inline(pre, labels, cite_nums, bib))
        counters["equation"] += 1
        out.append(f'<div class="eq-row"><span class="math">{render_math(m.group(1))}</span><span class="eq-num">({counters["equation"]})</span></div>')
        pos = m.end()
    tail = inner[pos:].strip()
    if tail:
        out.append(render_inline(tail, labels, cite_nums, bib))
    return " ".join(out)


HTML_SHELL = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>{title}</title>
<style>
  @page {{
    size: letter;
    margin: 0.78in 0.8in 0.85in 0.8in;
    @bottom-center {{
      content: counter(page);
      font-family: Georgia, "Times New Roman", serif;
      font-size: 9.5pt;
      color: #444;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Georgia, "Liberation Serif", "Times New Roman", serif;
    font-size: 10.5pt;
    line-height: 1.48;
    color: #111827;
    max-width: 7.1in;
    margin: 0 auto;
    background: #ffffff;
  }}
  header.paper-head {{
    text-align: center;
    margin-bottom: 18pt;
    border-bottom: 1.2pt solid #1f2937;
    padding-bottom: 12pt;
  }}
  header.paper-head h1 {{
    font-size: 15.5pt;
    line-height: 1.24;
    margin: 0 0 8pt 0;
    color: #0f172a;
  }}
  .author {{ font-size: 11pt; font-weight: bold; }}
  .affil {{ font-size: 9.2pt; color: #4b5563; margin-top: 3pt; }}
  header.paper-head a {{ color: #1e3a8a; text-decoration: none; }}
  .para-lead {{ margin: 0 0 7pt 0; text-align: justify; }}
  .abstract {{
    background: #f8fafc;
    border-left: 3pt solid #1e3a8a;
    padding: 10pt 12pt;
    margin: 12pt 0 16pt 0;
    font-size: 9.8pt;
    text-align: justify;
  }}
  h2 {{
    font-size: 12.5pt;
    margin: 16pt 0 6pt 0;
    color: #0f172a;
    border-bottom: 0.6pt solid #cbd5e1;
    padding-bottom: 2pt;
    break-after: avoid;
  }}
  h3 {{
    font-size: 11pt;
    margin: 12pt 0 5pt 0;
    color: #1e293b;
    break-after: avoid;
  }}
  p {{ margin: 0 0 7pt 0; text-align: justify; }}
  ul, ol {{ margin: 5pt 0 9pt 18pt; padding: 0; }}
  li {{ margin-bottom: 4pt; text-align: justify; }}
  .env-box {{
    border: 0.8pt solid #94a3b8;
    border-left: 3pt solid #1d4ed8;
    background: #f8fafc;
    padding: 8pt 10pt;
    margin: 9pt 0;
    border-radius: 3pt;
  }}
  .env-box.definition {{ border-left-color: #0f766e; }}
  .env-box.lemma {{ border-left-color: #4338ca; }}
  .env-box.theorem {{ border-left-color: #b45309; background: #fffbeb; }}
  .env-head {{ font-weight: bold; margin-bottom: 3pt; color: #0f172a; }}
  .proof-box {{
    margin: 4pt 0 10pt 6pt;
    padding-left: 8pt;
    border-left: 1pt solid #cbd5e1;
    font-size: 10pt;
    text-align: justify;
  }}
  .qed {{ float: right; font-weight: bold; }}
  .eq-row {{
    display: flex;
    justify-content: center;
    align-items: center;
    position: relative;
    margin: 8pt 0;
  }}
  .eq-num {{
    position: absolute;
    right: 0;
    font-size: 9.5pt;
    color: #475569;
  }}
  .math {{ font-style: italic; }}
  .mtext, .mop {{ font-style: normal; }}
  .frac {{
    display: inline-flex;
    flex-direction: column;
    vertical-align: middle;
    text-align: center;
    font-size: 0.86em;
    margin: 0 2pt;
  }}
  .frac .num {{ border-bottom: 0.7pt solid #111827; padding: 0 2pt 1pt 2pt; }}
  .frac .den {{ padding: 1pt 2pt 0 2pt; }}
  code {{
    font-family: "DejaVu Sans Mono", ui-monospace, monospace;
    font-size: 8.6pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
  }}
  .table-wrap {{
    margin: 12pt 0;
  }}
  .table-wrap .cap {{
    font-size: 9.3pt;
    margin-bottom: 5pt;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.2pt;
    line-height: 1.3;
  }}
  th, td {{
    border-bottom: 0.5pt solid #cbd5e1;
    padding: 4pt 4pt;
    text-align: left;
    vertical-align: top;
  }}
  thead th {{
    border-top: 1.2pt solid #0f172a;
    border-bottom: 1pt solid #0f172a;
    font-weight: bold;
    background: #f8fafc;
  }}
  tbody tr:last-child td {{ border-bottom: 1.2pt solid #0f172a; }}
  figure {{
    margin: 12pt 0;
    text-align: center;
  }}
  figure img {{
    max-width: 100%;
    max-height: 4.3in;
    height: auto;
    border: 0.5pt solid #e2e8f0;
  }}
  figcaption {{
    font-size: 9pt;
    color: #334155;
    margin-top: 5pt;
    text-align: justify;
  }}
  .avoid-break {{ break-inside: avoid; page-break-inside: avoid; }}
  ol.refs {{
    font-size: 8.8pt;
    line-height: 1.38;
    padding-left: 18pt;
  }}
  ol.refs li {{ margin-bottom: 4pt; }}
</style>
</head>
<body>
<header class="paper-head">
  <h1>{title}</h1>
  <div class="author">Amir Hossein Vahedi</div>
  <div class="affil">Independent Researcher &bull; <a href="mailto:work.vahedi@gmail.com">work.vahedi@gmail.com</a> &bull; ORCID: <a href="https://orcid.org/0009-0006-4036-7052">0009-0006-4036-7052</a> &bull; GitHub: <a href="https://github.com/canoir">github.com/canoir</a> &bull; Preprint (December 2026)</div>
</header>
{body}
</body>
</html>
"""


def build_reproducibility_zip() -> list[str]:
    files = [
        (SCRATCH_DIR / "sim_universe_a.cpp", "simulators/sim_universe_a.cpp"),
        (SCRATCH_DIR / "sim_universe_b.cpp", "simulators/sim_universe_b.cpp"),
        (SCRATCH_DIR / "sim_grid_earth.cpp", "simulators/sim_grid_earth.cpp"),
        (SCRATCH_DIR / "sim_hearth_world.cpp", "simulators/sim_hearth_world.cpp"),
        (SCRATCH_DIR / "sim_omni_world.cpp", "simulators/sim_omni_world.cpp"),
        (SCRATCH_DIR / "tests" / "verify_invariants.py", "tests/verify_invariants.py"),
        (SCRATCH_DIR / "tests" / "verify_grid_earth.py", "tests/verify_grid_earth.py"),
        (SCRATCH_DIR / "tests" / "verify_hearth_world.py", "tests/verify_hearth_world.py"),
        (SCRATCH_DIR / "tests" / "verify_omni_world.py", "tests/verify_omni_world.py"),
        (SCRATCH_DIR / "tests" / "verify_paper_package.py", "tests/verify_paper_package.py"),
        (SCRATCH_DIR / "analyze_and_plot.py", "analysis/analyze_and_plot.py"),
        (SCRATCH_DIR / "build_story_mode.py", "analysis/build_story_mode.py"),
        (SCRATCH_DIR / "build_grid_earth_viz.py", "analysis/build_grid_earth_viz.py"),
        (SCRATCH_DIR / "build_hearth_viz.py", "analysis/build_hearth_viz.py"),
        (SCRATCH_DIR / "build_omni_viz.py", "analysis/build_omni_viz.py"),
        (SCRATCH_DIR / "build_paper_pdf.py", "analysis/build_paper_pdf.py"),
    ]

    readme = """# Reproducibility Bundle — "What, Not When" Across Five Pure-Physics Universes

## 1. Compile C++20 Simulators
```bash
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_universe_a.cpp -o sim_universe_a
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_universe_b.cpp -o sim_universe_b
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_grid_earth.cpp -o sim_grid_earth
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_hearth_world.cpp -o sim_hearth_world
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_omni_world.cpp -o sim_omni_world
```

## 2. Physics & Determinism Self-Checks
```bash
./sim_universe_a --mode verify_clone
./sim_grid_earth --mode verify_physics
./sim_hearth_world --mode verify_physics
./sim_omni_world --mode verify_physics
```

## 3. Python Environment, Analysis & Verification
Install Python dependencies (`numpy`, `scipy`, `matplotlib`) into a local `.venv`:
```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib
```
Generate datasets into `results/`, then run analysis and verifiers:
```bash
.venv/bin/python analysis/analyze_and_plot.py
.venv/bin/python analysis/build_hearth_viz.py
.venv/bin/python analysis/build_omni_viz.py
.venv/bin/python tests/verify_invariants.py --phase all
.venv/bin/python tests/verify_grid_earth.py
.venv/bin/python tests/verify_hearth_world.py
.venv/bin/python tests/verify_omni_world.py
.venv/bin/python tests/verify_paper_package.py
```
"""

    included: list[str] = ["README.md"]
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("README.md", readme)
        for src, arcname in files:
            if not src.exists():
                raise FileNotFoundError(f"Missing bundle source: {src}")
            zf.write(src, arcname)
            included.append(arcname)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip entry: {bad}")
    return included


OVERLEAF_ZIP_PATH = PKG_DIR / "overleaf_upload.zip"


def build_overleaf_zip() -> list[str]:
    import io
    from PIL import Image

    tex_src = (PKG_DIR / "paper.tex").read_text(encoding="utf-8")
    tex_ol = re.sub(r"figures/([A-Za-z0-9_]+)\.png", r"figures/\1.jpg", tex_src)
    bib_path = PKG_DIR / "references.bib"
    if not bib_path.exists():
        raise FileNotFoundError(f"Missing Overleaf source: {bib_path}")

    included: list[str] = ["paper.tex", "references.bib"]
    with zipfile.ZipFile(OVERLEAF_ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("paper.tex", tex_ol.encode("utf-8"))
        zf.write(bib_path, "references.bib")
        for fig in sorted((PKG_DIR / "figures").glob("*.png")):
            with Image.open(fig) as im:
                rgba = im.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[-1])
                if bg.width > 1800:
                    new_h = int(round(bg.height * (1800 / bg.width)))
                    bg = bg.resize((1800, new_h), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                bg.save(buf, format="JPEG", quality=92, optimize=True)
                arcname = f"figures/{fig.stem}.jpg"
                zf.writestr(arcname, buf.getvalue())
                included.append(arcname)

    with zipfile.ZipFile(OVERLEAF_ZIP_PATH, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt Overleaf zip entry: {bad}")
    return included


def main() -> None:
    bib = parse_bib(BIB_PATH)
    tex = TEX_PATH.read_text(encoding="utf-8")
    out_html = convert_tex_to_html(tex, bib)

    # Check zero leaked raw LaTeX tokens in rendered HTML
    leaks = re.findall(r"\\(?:frac|sum|cite|ref|textbf|emph|begin|end|section|subsection|paragraph|label|caption|includegraphics|resizebox|href|url|quad)\b", out_html)
    if leaks:
        raise RuntimeError(f"Leaked raw LaTeX tokens in HTML: {leaks[:10]}")
    if "$" in out_html:
        raise RuntimeError("Leaked raw '$' in paper_print.html")

    HTML_PATH.write_text(out_html, encoding="utf-8")
    print(f"Wrote {HTML_PATH} ({len(out_html)/1024:.1f} KB)")

    cmd = [
        "/usr/bin/google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_PATH}",
        f"file://{HTML_PATH}",
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(f"Compiled {PDF_PATH} ({PDF_PATH.stat().st_size/1024:.1f} KB)")

    PAGES_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in PAGES_DIR.glob("page*.png"):
        old_png.unlink()
    subprocess.run(["pdftoppm", "-png", "-r", "130", str(PDF_PATH), str(PAGES_DIR / "page")], check=True)
    pages = sorted(PAGES_DIR.glob("page*.png"))
    print(f"Rendered {len(pages)} PDF page PNGs to {PAGES_DIR}")

    zip_files = build_reproducibility_zip()
    print(f"Built {ZIP_PATH} ({ZIP_PATH.stat().st_size/1024:.1f} KB) with {len(zip_files)} files")

    ol_files = build_overleaf_zip()
    print(f"Built {OVERLEAF_ZIP_PATH} ({OVERLEAF_ZIP_PATH.stat().st_size/1024:.1f} KB) with {len(ol_files)} files")


if __name__ == "__main__":
    main()
