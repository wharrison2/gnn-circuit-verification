#!/usr/bin/env bash
# The report's figures and Table 1 from the two studies' outputs (CPU). Figure 7 needs Google Chrome (headless).
# Usage (from the repo root): bash scripts/make_figures.sh   [ARITHMETIC=outputs/arithmetic HINTS=outputs/hints FIGS=figures/output]
set -euo pipefail
ARITHMETIC=${ARITHMETIC:-outputs/arithmetic}
HINTS=${HINTS:-outputs/hints}
FIGS=${FIGS:-figures/output}

python -m gnn_interp.figures --arithmetic "$ARITHMETIC" --hints "$HINTS/results" --out "$FIGS"
python3 figures/contexts.py --examples "$HINTS/results/examples.json" --out "$FIGS" 0
# Figures 1 and 5 (example prompts) are hand-made: figures/static/*.html
