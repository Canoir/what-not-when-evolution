# "What, Not When": Convergent Evolutionary Ladders, Path-Dependent Divergence, and Finite Nesting Bounds Across Five Pure-Physics Universes

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25362900.svg)](https://doi.org/10.5281/zenodo.25362900)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0006--4036--7052-A6CE39.svg)](https://orcid.org/0009-0006-4036-7052)
[![License: MIT / CC-BY-4.0](https://img.shields.io/badge/License-MIT%20(code)%20%2F%20CC--BY--4.0%20(paper)-blue.svg)](LICENSE)
[![Live Interactive Demo](https://img.shields.io/badge/Live%20Demo-5%20Interactive%20Worlds-C2410C.svg)](https://canoir.github.io/what-not-when-evolution/)

**Author:** **Amir Hossein Vahedi** — Independent Researcher ([work.vahedi@gmail.com](mailto:work.vahedi@gmail.com))  
**ORCID:** [0009-0006-4036-7052](https://orcid.org/0009-0006-4036-7052)  
**Preprint (Zenodo v1):** [https://zenodo.org/records/25362900](https://zenodo.org/records/25362900) (`10.5281/zenodo.25362900`)  
**Full-Text PDF:** [Zenodo PDF](https://zenodo.org/records/25362900/files/paper.pdf) · [Local Copy (`paper/paper.pdf`)](paper/paper.pdf)  
**Live Interactive Worlds:** [canoir.github.io/what-not-when-evolution](https://canoir.github.io/what-not-when-evolution/) (5 browser-runnable pure-physics simulations)  
**OpenAIRE Research Graph:** [Explore Record](https://explore.openaire.eu/search/result?pid=10.5281/zenodo.25362900)  

---

## Overview

When an adaptive universe starts from minimal local rules and **zero hardcoded biological, linguistic, or technological objectives**, what aspects of emergent complexity are inevitable and what aspects remain irreducibly contingent?

This repository contains the manuscript, LaTeX sources, publication figures, five independent **C++20** simulation engines (`>750` simulated worlds total), analysis/visualization builders, and verification suites accompanying the paper *"What, Not When"*:

- **Six Formal Theorems (with Seven Supporting Lemmas):**
  1. Unbounded Bennett logical depth inside an **Edge-of-Chaos** phase window (with collapse outside Eigen's error threshold / thermal melt).
  2. **Halting undecidability** and heavy-tailed arrival dispersion of transition times (*when*) alongside **prerequisite cut-set convergence** (*what*).
  3. **Cumulative memory ratchets** driving super-exponential ignition regularized into stacked logistic S-curves.
  4. Non-ergodic counterfactual discovery (*"what Earth missed"*) strictly bounded by **Axiom-Closure** $\operatorname{Cl}(\mathcal{R})$.
  5. A **finite thermodynamic and information-theoretic ceiling** $D_{\max} = \lfloor \log(B_0 / B_{\min}) / \log \gamma \rfloor < \infty$ on nested simulated worlds.
  6. Physical ladder equivalence across seven major evolutionary transitions ($W_1\text{--}W_7$).

- **Five Independent Zero-Hardcoded-Milestone C++20 Substrates:**
  - **Universe A ($N=100$):** 22-opcode minimal digital ISA initialized from a logic-free self-replicator.
  - **Universe B ($N=100$):** Dead `{A, B, C}` monomer artificial chemistry spontaneously forming Hordijk–Steel autocatalytic RAF sets.
  - **Grid-Earth ($W=50$):** Spatial recurrent-neural ecology and acoustic signaling with emergent dialect divergence.
  - **Hearth-World ($W=40$):** Pure-thermodynamics world yielding warmth-seeking, fuel-tending, and deliberate zero-lightning friction fire-making.
  - **OMNI-WORLD ($W=40$ vs. 5 causal ablations):** Unified planet initialized at $\text{pop}=0$ that traverses $W_1\text{--}W_7$ (`100%` autocatalysis/abiogenesis/signaling and `80.0%` zero-lightning fire-making), while microscopic realizations diverge (`0.216` genome Levenshtein similarity in Universe A; `0.000` median molecular Jaccard in Universe B; `80.8–82.3%` cross-world dialect divergence in Grid-Earth and OMNI-WORLD).

- **Transparent Negative & Marginal Findings:**
  - Saturated ecological immunity against alien transplants (`1/20` persistence in Grid-Earth vs. `93.3%` and `30/30` in open-niche Universes A/B).
  - Non-significant stepping-stone discovery shifts in Universe A ($p = 0.5960$).
  - Weak nonlinear cue synergy ($\text{median} = 0.0000\text{ bits}$) in small evolved neural controllers.

![Full Evolution Ladder in OMNI-WORLD](paper/figures/fig_full_evolution_ladder.png)
![What Not When Functional Convergence vs Path-Dependent Divergence](paper/figures/fig2_what_not_when_convergence.png)

---

## Live Interactive Worlds

Explore all five self-contained interactive visualizers directly in your browser (via GitHub Pages, no build or server required):

| # | Interactive World | Focus | Live Link |
| :--- | :--- | :--- | :--- |
| **Hub** | **5-World Showcase Index** | Paper overview, metrics & direct launcher | [canoir.github.io/what-not-when-evolution/](https://canoir.github.io/what-not-when-evolution/) |
| **01** | **5-Year-Old Story Mode** | Picture-book interactive tour, zero math jargon | [story_mode_eli5.html](https://canoir.github.io/what-not-when-evolution/story_mode_eli5.html) |
| **02** | **OMNI-WORLD Live** | Unified `pop = 0` planet (`W1–W7`) vs. 5 causal ablations | [omni_world_live.html](https://canoir.github.io/what-not-when-evolution/omni_world_live.html) |
| **03** | **Hearth-World Live** | Pure-thermodynamics warmth-seeking, fuel-tending & friction fire | [hearth_world_live.html](https://canoir.github.io/what-not-when-evolution/hearth_world_live.html) |
| **04** | **Grid-Earth & Play-God Sandbox** | `64×64` spatial RNN ecology, dialects & interactive sliders | [grid_earth_live.html](https://canoir.github.io/what-not-when-evolution/grid_earth_live.html) |
| **05** | **Dual-Universe Lab Dashboard** | Universe A (ISA), Universe B (`{A,B,C}` RAF), Edge of Chaos & bounds | [evolution_visualizer.html](https://canoir.github.io/what-not-when-evolution/evolution_visualizer.html) |

---

## Repository Layout

```text
.
├── paper/
│   ├── paper.pdf            # Compiled 16-page manuscript (identical to Zenodo v1 PDF)
│   ├── paper.tex            # LaTeX source
│   ├── references.bib       # BibTeX bibliography (21 verified entries)
│   └── figures/             # 7 publication figures (300-DPI PNG)
├── simulators/
│   ├── sim_universe_a.cpp   # Universe A (22-opcode digital ISA)
│   ├── sim_universe_b.cpp   # Universe B ({A,B,C} monomer RAF chemistry)
│   ├── sim_grid_earth.cpp   # Grid-Earth (spatial RNN ecology + signaling)
│   ├── sim_hearth_world.cpp # Hearth-World (pure-thermodynamics combustion)
│   └── sim_omni_world.cpp   # OMNI-WORLD (pop=0 unified W1-W7 planet + ablations)
├── analysis/
│   ├── analyze_and_plot.py  # Cross-universe analysis & main figures
│   ├── build_story_mode.py  # Interactive 5-year-old story visualizer generator
│   ├── build_grid_earth_viz.py
│   ├── build_hearth_viz.py
│   ├── build_omni_viz.py
│   └── build_paper_pdf.py
├── tests/
│   ├── verify_invariants.py
│   ├── verify_grid_earth.py
│   ├── verify_hearth_world.py
│   ├── verify_omni_world.py
│   └── verify_paper_package.py
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Build & Verify Locally

### 1. Compile the C++20 Simulators

Requires `g++` (GCC 11+ or Clang with C++20 support):

```bash
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_universe_a.cpp -o sim_universe_a
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_universe_b.cpp -o sim_universe_b
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_grid_earth.cpp -o sim_grid_earth
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_hearth_world.cpp -o sim_hearth_world
g++ -std=c++20 -O3 -Wall -Wextra -pthread simulators/sim_omni_world.cpp -o sim_omni_world
```

### 2. Physics & Determinism Self-Checks

```bash
./sim_universe_a --mode verify_clone
./sim_grid_earth --mode verify_physics
./sim_hearth_world --mode verify_physics
./sim_omni_world --mode verify_physics
```

### 3. Python Environment, Analysis & Verification Suites

Install Python dependencies (`numpy`, `scipy`, `matplotlib`) into a local virtual environment:

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy matplotlib
```

Run analysis, figure/visualizer builders, and verification suites:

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

---

## Citation

If you use this paper, formal proofs, or simulator suite, please cite the Zenodo archive:

```bibtex
@misc{vahedi2026whatnotwhen,
  author       = {Vahedi, Amir Hossein},
  title        = {{"What, Not When": Convergent Evolutionary Ladders, Path-Dependent Divergence, and Finite Nesting Bounds Across Five Pure-Physics Universes}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  version      = {v1},
  doi          = {10.5281/zenodo.25362900},
  url          = {https://doi.org/10.5281/zenodo.25362900}
}
```
